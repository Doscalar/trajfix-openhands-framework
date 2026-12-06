import collections
import hashlib
import json
import os
import re
import numpy as np
from transformers import AutoTokenizer
from common500 import *
from protocol import MODEL,CAP,bootstrap_schema,system_text,public_user,normalize_messages,assistant_call,tool_message,observation
OLD=ROOT/'results/verified500_deepseek_flash_20261202'
ACT=re.compile(r'<bash_code>(.*?)</bash_code>',re.S)
def convert(name,source):
    p=ROOT/source['verified_trajectory'];assert sha(p)==source['trajectory_sha256'];tr=read(p);ms=tr['messages']
    row=read(OLD/'private/rows'/(name+'.json'));site=OLD/'cases'/name
    result=[{'role':'system','content':system_text()},{'role':'user','content':public_user(row,read(site/'case.json')['static_defensive'])}]
    actions=0;legacy_errors=0
    for ix,m in enumerate(ms[2:],2):
        if m['role']!='assistant':
            if m['role']=='user' and m['content'].lstrip().startswith('Please always provide EXACTLY ONE action'):legacy_errors+=1
            continue
        hits=list(ACT.finditer(m['content']));aa=m.get('extra',{}).get('actions',[]);assert len(aa)==len(hits)==1
        cmd=aa[0]['command'];assert hits[0][1].strip()==cmd.strip()
        thought=re.sub(r'^\s*(?:THOUGHT|Thought)\s*:\s*','',m['content'][:hits[0].start()]).strip()
        actions+=1;response=ms[ix+1]
        if response['role']=='exit':
            assert response['extra']['exit_status']=='Submitted'
            assert cmd.strip()=='submit' or re.fullmatch(r'(?:cd /testbed && )?echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT(?: && (?:cd /testbed && )?git add -A && git diff --cached)?',cmd.strip())
            result.append(assistant_call('finish',{'message':thought or 'Task completed.'},'',actions))
        else:
            assert response['role']=='user' and 'returncode' in response.get('extra',{})
            result.append(assistant_call('execute_bash',{'command':cmd},thought,actions))
            result.append(tool_message(observation(response['content'],response['extra']['returncode']),actions))
    assert actions>0 and (result[-1]['role']=='assistant')==(tr['info']['exit_status']=='Submitted')
    return normalize_messages(result),actions,legacy_errors,tr['info']['exit_status']
def main():
    sel=read(STUDY/'data/selection.json');schemas=bootstrap_schema();atomic(STUDY/'data/tools.json',schemas)
    tk=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    mid=tk.convert_tokens_to_ids('<|im_start|>');eos=tk.convert_tokens_to_ids('<|im_end|>');header=tk.encode('<|im_start|>assistant\n',add_special_tokens=False)
    rows={};audit={};fold=STUDY/'data/tokens';fold.mkdir(exist_ok=True);messages=STUDY/'data/conversations';messages.mkdir(exist_ok=True)
    for n,ref in sel['source_data'].items():
        m,steps,bad,exitstatus=convert(n,ref)
        text=tk.apply_chat_template(m,tools=schemas,tokenize=False,add_generation_prompt=False,enable_thinking=True)
        if m[-1]['role']=='tool':
            # A genuine budget stop ends at the last observation; it has no assistant end target.
            assert not text.rstrip().endswith('<|im_start|>assistant')
        a=tk.encode(text,add_special_tokens=False);assert len(a)<=CAP
        active=[];turns=0
        for j,i in enumerate(a):
            if i!=mid or a[j:j+len(header)]!=header:continue
            start=j+len(header);end=a.index(eos,start);active.extend(range(start,end+1));turns+=1
        assert turns==steps and active and len(active)<len(a)
        dest=fold/(n+'.npz');tmp=dest.with_suffix('.new.npz');np.savez_compressed(tmp,ids=np.array(a,dtype=np.int32),pos=np.array(active,dtype=np.int32));tmp.replace(dest)
        atomic(messages/(n+'.json'),{'messages':m,'source_trajectory':ref['verified_trajectory'],'source_sha256':ref['trajectory_sha256']})
        rows[n]={'chunks':[{'path':relative(dest),'tokens':len(a),'targets':len(active),'sha256':sha(dest)}],'source_sha256':ref['trajectory_sha256']}
        audit[n]={'actions':steps,'discarded_legacy_format_feedback':bad,'exit':exitstatus,'tokens':len(a),'targets':len(active)}
    stats={a:{'issues':len(ns),'assistant_targets':sum(audit[n]['targets'] for n in ns),'full_tokens':sum(audit[n]['tokens'] for n in ns),'longest':max(audit[n]['tokens'] for n in ns),'explicit_finish':sum(audit[n]['exit']=='Submitted' for n in ns)} for a,ns in sel['groups'].items()}
    assert set(sel['groups']['B'])<set(sel['groups']['C'])
    atomic(STUDY/'data/conversion_audit.json',audit)
    atomic(STUDY/'data/train.json',{'groups':sel['groups'],'rows':rows,'stats':stats,'context':CAP,'untruncated':True,'tools_sha256':sha(STUDY/'data/tools.json'),'partition_sha256':sel['original_partition_sha256'],'format':'native Qwen3 tool template, upstream OpenHands CodeAct schemas, teacher visible thought as reasoning, real submit mapped to finish'})
    print(stats,flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--export',help='Directory containing Solved, Recovered, Unrepaired and Resampled JSONL')
    ap.add_argument('--output-root',help='Project-local parent for versioned prepared datasets')
    args=ap.parse_args()
    if args.export:
        from teacher_jsonl import DEST, prepare
        print(prepare(args.export,args.output_root or DEST))
    elif args.output_root:
        ap.error('--output-root requires --export')
    else:
        main()
