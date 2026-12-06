"""Official OpenHands CodeAct agent, local model transport and official isolated SWE-bench runtime."""
import argparse
import hashlib
import json
import os
import random
import re
import socket
import time
import uuid
from pathlib import Path
from litellm import ModelResponse
from openhands.agenthub.codeact_agent.codeact_agent import CodeActAgent
from openhands.controller.state.state import State
from openhands.controller.stuck import StuckDetector
from openhands.core.config import AgentConfig,LLMConfig
from openhands.core.exceptions import FunctionCallNotExistsError,FunctionCallValidationError
from openhands.events.action import CmdRunAction,FileEditAction,FileReadAction,MessageAction,AgentFinishAction
from openhands.events.action.agent import CondensationAction,CondensationRequestAction
from openhands.events.observation import CmdOutputObservation,FileEditObservation,FileReadObservation
from openhands.events.observation.error import ErrorObservation
from openhands.events.event import EventSource,FileEditSource,FileReadSource
from openhands.events.serialization.event import event_to_dict
from openhands.llm.llm import LLM
from openhands.resolver.utils import codeact_user_response
from common500 import *
from protocol import RT,tools,system_text,public_user,normalize_messages
from box import Box
from native_response import split_reply
from native_paths import trialpath
class Overflow(Exception):pass
class Local:
    def __init__(self,arm,name,trial,attempt):
        self.arm=arm;self.name=name;self.trial=trial;self.attempt=attempt;self.count=0;self.last=None;self.reason_by_tool={};self.prefix_open=True;self.reused=0
        self.config=LLMConfig(model='openai/Qwen3-8B',max_message_chars=30000,max_input_tokens=131072,max_output_tokens=32768,temperature=1,top_p=.95)
    def is_caching_prompt_active(self):return False
    def vision_is_active(self):return False
    def is_function_calling_active(self):return True
    def format_messages_for_llm(self,messages):
        out=LLM.format_messages_for_llm(self,messages)
        for m in out:
            calls=m.get('tool_calls') or []
            if m.get('role')=='assistant' and calls:
                first=calls[0];key=first.get('id') if isinstance(first,dict) else first.id
                if key in self.reason_by_tool:m['reasoning_content']=self.reason_by_tool[key]
        return out
    def completion(self,**params):
        ix=self.count+1;assert ix<=300
        pay={'arm':self.arm,'case':self.name,'trial':self.trial,'call':ix,'messages':params['messages'],'tools':params['tools'],'allow_sealed_prefix':self.prefix_open,'parser_revision':'native-qwen3-v2'}
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as c:
            c.settimeout(21600);c.connect(str(RT/'native_eval.sock'));c.sendall(json.dumps(pay,ensure_ascii=True,separators=(',',':')).encode()+b'\n')
            with c.makefile('rb') as f:rec=json.loads(f.readline(40*2**20))
        if rec.get('event')=='context_overflow':raise Overflow()
        if rec.get('event')!='completion':raise RuntimeError('local inference: '+str(rec.get('error','transport failed')))
        self.count=ix;self.last=rec
        if rec.get('origin')=='sealed_token_identical':self.reused+=1
        else:self.prefix_open=False
        journal(self.attempt/'calls.jsonl',rec)
        reason,content,calls=split_reply(rec['raw_text']);msg={'role':'assistant','content':content or None,'reasoning_content':reason or None}
        for j in range(len(calls)):self.reason_by_tool[f'call_{ix}_{j}']=reason
        ident=f'{self.arm}-{self.name}-{self.trial}-{ix}'
        if calls:msg['tool_calls']=[{'id':f'call_{ix}_{j}','type':'function','function':{'name':v['name'],'arguments':json.dumps(v['arguments'],ensure_ascii=False)}} for j,v in enumerate(calls)]
        return ModelResponse(id=ident,model='Qwen3-8B',choices=[{'index':0,'message':msg,'finish_reason':'tool_calls' if calls else 'stop'}],usage={'prompt_tokens':rec['input_tokens'],'completion_tokens':rec['output_tokens'],'total_tokens':rec['input_tokens']+rec['output_tokens']})
class Registry:
    def __init__(self,llm):self.llm=llm
    def get_llm_from_agent_config(self,*args,**kwargs):return self.llm
def agent(local):
    cfg=AgentConfig(enable_browsing=False,enable_jupyter=False,enable_plan_mode=False,enable_think=False,enable_mcp=False,enable_prompt_extensions=False,enable_condensation_request=False,enable_cmd=True,enable_editor=True,enable_finish=True)
    oh=CodeActAgent(cfg,Registry(local));assert oh.tools==tools();assert oh.get_system_message().content==system_text();return oh
def record(state,ev,source,attempt,cause=None):
    ev._source=source;ev._id=len(state.history)
    if cause is not None:ev._cause=cause.id
    state.history.append(ev)
    row=event_to_dict(ev)
    # The raw model completion is already saved once, indexed by the tool metadata.
    meta=row.get('tool_call_metadata')
    if isinstance(meta,dict) and 'model_response' in meta:
        res=meta['model_response'];meta['model_response_id']=res.get('id') if isinstance(res,dict) else None;meta.pop('model_response')
    journal(attempt/'events.jsonl',row)
def perform(action,box):
    meta=action.tool_call_metadata;calls=meta.model_response.choices[0].message.tool_calls
    call=next(z for z in calls if z.id==meta.tool_call_id);args=json.loads(call.function.arguments)
    z=box.call(call.function.name,args)
    if z.get('tool_error'):obs=ErrorObservation(content=z['content'])
    elif isinstance(action,CmdRunAction):obs=CmdOutputObservation(content=z['content'],command=action.command,exit_code=z['rc'])
    elif isinstance(action,FileReadAction):obs=FileReadObservation(content=z['content'],path=action.path,impl_source=FileReadSource.OH_ACI)
    else:obs=FileEditObservation(content=z['content'],path=action.path,impl_source=FileEditSource.OH_ACI)
    obs.tool_call_metadata=meta
    return obs
def main(arm,name,trial):
    site=casepath(name);folder=trialpath(name,arm,trial);folder.mkdir(exist_ok=True,parents=True)
    if (folder/'generation.json').is_file():return
    attempt=folder/('attempt_'+uuid.uuid4().hex[:10]);attempt.mkdir()
    info=read(site/'case.json');row=read(STUDY/'private/rows'/(name+'.json'))
    local=Local(arm,name,trial,attempt);oh=agent(local);state=State(session_id=f'{arm}-{name}-{trial}');state.iteration_flag.max_value=300
    record(state,oh.get_system_message(),EventSource.AGENT,attempt);record(state,MessageAction(content=public_user(row,info['static_defensive'])),EventSource.USER,attempt)
    detector=StuckDetector(state);stop='max_steps';ops=0
    box=Box(site,attempt)
    try:
        for step in range(1,301):
            if detector.is_stuck(headless_mode=True):stop='openhands_stuck';break
            state.iteration_flag.current_value=step
            atomic(folder/'live.json',{'arm':arm,'id':name,'trial':trial,'step':step,'model_calls':local.count,'attempt':relative(attempt),'unix':time.time()})
            try:act=oh.step(state)
            except Overflow:
                record(state,CondensationRequestAction(),EventSource.AGENT,attempt);continue
            except (FunctionCallNotExistsError,FunctionCallValidationError) as e:
                record(state,ErrorObservation(content=str(e)),EventSource.AGENT,attempt);continue
            record(state,act,EventSource.AGENT,attempt)
            if isinstance(act,AgentFinishAction):stop='finish';break
            if isinstance(act,(CondensationAction,CondensationRequestAction)):continue
            if isinstance(act,MessageAction):
                reply=codeact_user_response(state)
                record(state,MessageAction(content=reply),EventSource.USER,attempt);continue
            if not isinstance(act,(CmdRunAction,FileReadAction,FileEditAction)):raise RuntimeError('Unexpected OpenHands action type '+type(act).__name__)
            obs=perform(act,box);ops+=1;record(state,obs,EventSource.ENVIRONMENT,attempt,cause=act)
        patch=box.call('export')['patch']
    finally:box.close()
    textfile(folder/'model.patch',patch);atomic(folder/'prediction.json',{'instance_id':name,'model_name_or_path':'Qwen3-8B/'+arm,'model_patch':patch})
    atomic(folder/'generation.json',{'parser_revision':'native-qwen3-v2','reused_exact_prefix_calls':local.reused,'arm':arm,'instance_id':name,'trial':trial,'stop':stop,'steps':state.iteration_flag.current_value,'model_calls':local.count,'tool_actions':ops,'patch_sha256':sha(folder/'model.patch'),'attempt':relative(attempt),'event_log':relative(attempt/'events.jsonl'),'call_log':relative(attempt/'calls.jsonl'),'base_commit':info['base_commit']})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('arm',choices=['A','B','C']);ap.add_argument('issue');ap.add_argument('trial',type=int,choices=range(1,5));a=ap.parse_args();main(a.arm,a.issue,a.trial)
