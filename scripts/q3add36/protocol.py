"""OpenHands 0.54.0 public prompt/tool contract, used by both distillation and evaluation."""
import ast
import json
import re
from pathlib import Path
from jinja2 import Environment,StrictUndefined
from common500 import ROOT,STUDY,read,atomic
RT=ROOT/'.runtime/qwen3_trajfix_add36'
MODEL=ROOT/'.runtime/qwen3_8b_lora/model'
CAP=131072
OH=RT/'ohsrc/openhands/agenthub/codeact_agent'
def bootstrap_schema():
    # The original files only use these TypedDict constructors at runtime.
    # The installed upstream CodeActAgent independently validates the exported schema.
    env={'ChatCompletionToolParam':dict,'ChatCompletionToolParamFunctionChunk':dict,'refine_prompt':lambda x:x,'EXECUTE_BASH_TOOL_NAME':'execute_bash','STR_REPLACE_EDITOR_TOOL_NAME':'str_replace_editor','FINISH_TOOL_NAME':'finish'}
    for n in ('bash','str_replace_editor','finish'):
        src=OH/'tools'/(n+'.py');tree=ast.parse(src.read_text());tree.body=[x for x in tree.body if not isinstance(x,(ast.Import,ast.ImportFrom))]
        exec(compile(tree,str(src),'exec'),env)
    return [env['create_cmd_run_tool'](),env['FinishTool'],env['create_str_replace_editor_tool']()]
def tools():return read(STUDY/'data/tools.json')
def system_text():return (OH/'prompts/system_prompt.j2').read_text().strip()
def public_user(row,restricted=False):
    tmpl=(RT/'downloads/swe_default.j2').read_text().replace('/workspace/{{ workspace_dir_name }}','/{{ workspace_dir_name }}')
    if restricted:
        return ('The repository is in /testbed. Implement the requested defensive source change.\n<issue_description>\n'+row['problem_statement']+
            '\n</issue_description>\nInspect tracked source using the editor or the terminal helpers files [fragment], search <literal>, read <relative-path> [start end], diff. To edit existing production source use str_replace_editor or the patch helper followed by a unified diff. Use finish to submit. Tests run independently.')
    return Environment(undefined=StrictUndefined,autoescape=False).from_string(tmpl).render(workspace_dir_name='testbed',instance={'problem_statement':row['problem_statement'],'base_commit':row['base_commit']}).strip()
def normalize_messages(messages):
    def clean(v):
        for tag in ('<|im_start|>','<|im_end|>','<|endoftext|>'):v=v.replace(tag,tag.replace('<|','< |'))
        return v
    out=[]
    for m in messages:
        z=dict(m)
        if isinstance(z.get('content'),list):z['content']='\n'.join(b.get('text','') for b in z['content'] if isinstance(b,dict) and b.get('type')=='text')
        z['content']=clean(z.get('content') or '')
        if z.get('reasoning_content'):z['reasoning_content']=clean(z['reasoning_content'])
        if z.get('tool_calls'):
            c=[]
            for tc in z['tool_calls']:
                f=dict(tc['function']);a=f['arguments'];f['arguments']=json.loads(a) if isinstance(a,str) else a
                c.append({**tc,'function':f})
            z['tool_calls']=c
        out.append(z)
    return out
def assistant_call(name,args,thought,index):
    return {'role':'assistant','content':'','reasoning_content':thought,'tool_calls':[{'id':'call_'+str(index),'type':'function','function':{'name':name,'arguments':args}}]}
def tool_message(content,index):
    return {'role':'tool','tool_call_id':'call_'+str(index),'content':content}
def observation(visible,code):
    m=re.fullmatch(r'\s*<returncode>.*?</returncode>\s*<output>(.*?)</output>\s*',visible,re.S)
    if m:body=m[1].strip('\n')
    else:
        bits=[re.search('<'+name+'>(.*?)</'+name+'>',visible,re.S) for name in ('output_head','output_tail')]
        if all(bits):body=bits[0][1].strip('\n')+'\n[... Observation truncated due to length ...]\n'+bits[1][1].strip('\n')
        else:body=visible
    return body+f'\n[Command finished with exit code {code}]'
