"""Host-only inference broker. Each issue/trial/turn has a deterministic independent sampling seed."""
import collections
import json
import math
import os
import socket
import socketserver
import threading
import time
import traceback
import requests
from transformers import AutoTokenizer
from common500 import *
from native_paths import trialpath
from protocol import MODEL,RT,CAP,tools,normalize_messages
SOCK=RT/'native_eval_core.sock'
class Pool:
    def __init__(self):
        self.signal=threading.Condition();self.busy={};self.last={};self.hold={};self.kept={};self.seen={};self.cached=[];self.next_refresh=0;self.priority={};self.waits=collections.Counter()
    def refresh(self):
        now=time.monotonic()
        if now<self.next_refresh:return
        endpoints=[]
        for p in (STUDY/'runtime').glob('endpoint_*.json'):
            try:
                z=read(p);os.kill(z['pid'],0);base='http://127.0.0.1:'+str(z['port'])
                ok=self.seen.get(z['pid'],0)>now or requests.get(base+'/health',timeout=.6).status_code==200
                if ok:self.seen[z['pid']]=now+20;endpoints.append((z,base))
            except (OSError,ValueError,requests.RequestException):pass
        self.cached=endpoints;self.next_refresh=now+2
    def protected(self,k,now):
        if k in self.busy:return True
        run=self.hold.get(k)
        if not run:return False
        if self.waits[run]:return True
        a,n,i=run
        return now-self.last.get(k,0)<65 and not (trialpath(n,a,i)/'generation.json').exists()
    def fit_cache(self,pid,z,base,key,nt):
        # Compute concurrency and cache retention are different budgets. Only clear an inactive
        # prefix if the *physical* KV buffer needs the space for this request.
        left=sum(v for k,v in self.kept.items() if k[0]==pid and k!=key)
        threshold=CAP-4096
        if left+nt+min(8192,CAP-nt)<=threshold:return
        keys=[k for k in self.kept if k[0]==pid and k!=key and k not in self.busy]
        for k in sorted(keys,key=lambda k:self.last.get(k,0)):
            try:
                auth={'Authorization':'Bearer '+(ROOT/z['key']).read_text().strip()}
                res=requests.post(base+'/slots/'+str(k[1])+'?action=erase',headers=auth,timeout=7)
                if res.status_code==501:
                    res=requests.post(base+'/completion',headers=auth,json={'prompt':[42],'n_predict':0,'cache_prompt':False,'id_slot':k[1],'temperature':0},timeout=12)
                if res.ok:left-=self.kept[k];self.kept[k]=1
            except requests.RequestException:pass
            if left+nt+min(8192,CAP-nt)<=threshold:break
    def acquire(self,arm,run,nt,exclusive=False):
        READY.wait();strict=exclusive or nt>=40000;ticket=threading.get_ident()
        with self.signal:
            self.waits[run]+=1
            try:
                while True:
                    now=time.monotonic();self.refresh()
                    endpoints=[(z,u) for z,u in self.cached if z['arm']==arm]
                    live={z['pid'] for z,u in self.cached}
                    for p in list(self.priority):
                        if p not in live:self.priority.pop(p,None)
                    binding=next((k for k,owner in self.hold.items() if owner==run and k[0] in live),None)
                    if strict and not any(self.priority.get(z['pid'])==ticket for z,u in endpoints):
                        opts=[z for z,u in endpoints if z['pid'] not in self.priority and (z['pid']==binding[0] if binding is not None else any(not self.protected((z['pid'],j),now) for j in range(min(4,z['slots']))))]
                        if opts:
                            pick=min(opts,key=lambda z:sum(k[0]==z['pid'] for k in self.busy));self.priority[pick['pid']]=ticket
                    items=[]
                    for z,base in endpoints:
                        pid=z['pid'];owner=self.priority.get(pid)
                        if binding is not None and pid!=binding[0]:continue
                        if owner is not None and owner!=ticket or strict and owner!=ticket:continue
                        active=[size for (p,j),size in self.busy.items() if p==pid]
                        longest=max([nt,*active]);limit=4 if longest<11000 else (3 if longest<21000 else 2)
                        if active and (strict or len(active)>=limit or sum(active)+nt>44000):continue
                        width=min(4,z['slots']);reservations=sum(self.protected((pid,i),now) for i in range(width))
                        for i in range(width):
                            key=pid,i
                            if key in self.busy or binding is not None and key!=binding:continue
                            mine=self.hold.get(key)==run
                            if not mine and self.protected(key,now):continue
                            score=(not mine,reservations/min(2,width),len(active),self.last.get(key,0),z['card'],i)
                            items.append((score,key,z,base))
                    if items:
                        _,key,z,base=min(items,key=lambda x:x[0]);self.busy[key]=CAP if strict else nt
                        self.hold[key]=run;self.last[key]=now;self.fit_cache(key[0],z,base,key,nt);self.kept[key]=nt
                        return key,z,base
                    if (STUDY/'runtime/stop').exists():raise RuntimeError('stopped')
                    self.signal.wait(.35)
            finally:self.waits[run]-=1
    def release(self,key,output=0):
        with self.signal:
            self.busy.pop(key,None);self.kept[key]=self.kept.get(key,0)+output;self.last[key]=time.monotonic()
            if self.priority.get(key[0])==threading.get_ident():self.priority.pop(key[0],None)
            self.signal.notify_all()
POOL=Pool();TK=None;SCHEMAS=None
SEALED={}
SOURCES={}
def previous_sample(q,n,prompt_hash,seed):
    if not q.get('allow_sealed_prefix'):return None
    run=f"{q['arm']}/{q['case']}/{q['trial']}"
    src=SOURCES.get(run)
    if src is None or q['call']>src['calls']:return None
    if run not in SEALED:
        path=(ROOT/src['path']).resolve()
        assert path.is_relative_to((casepath(q['case'])/q['arm']/f"r{q['trial']:02d}").resolve()) and sha(path)==src['sha256']
        ls=[]
        for ln in path.open():
            if len(ls)>=src['calls']:break
            ls.append(json.loads(ln))
        SEALED[run]=ls
    z=SEALED[run][q['call']-1]
    assert z['arm']==q['arm'] and z['case']==q['case'] and z['trial']==q['trial'] and z['call']==q['call'] and z['seed']==seed
    if z['input_tokens']!=n or z['input_sha256']!=prompt_hash:return None
    out=dict(z);out['source_unix']=out.pop('unix',None);out['origin']='sealed_token_identical';out['parser_revision']='native-qwen3-v2'
    out['source_call_log']=src['path'];out['source_call_log_sha256']=src['sha256']
    journal(STUDY/'runtime/native_prefix_reuse.jsonl',{'run':run,'call':q['call'],'seed':seed,'input_sha256':prompt_hash,'source_sha256':src['sha256']})
    return out

def run(q):
    arm=q['arm'];idx=q['trial'];turn=q['call'];case=q['case'];assert arm in 'ABC' and 1<=idx<=4 and 1<=turn<=300
    assert [s['function']['name'] for s in q['tools']]==[s['function']['name'] for s in SCHEMAS]
    m=normalize_messages(q['messages']);tokens=TK.apply_chat_template(m,tools=SCHEMAS,tokenize=True,add_generation_prompt=True,enable_thinking=True)
    n=len(tokens)
    if n>CAP-4096:return {'event':'context_overflow','input_tokens':n}
    seed=int(digest(['trajfix-paper-seed-v1',case,idx,turn])[:8],16)&0x7fffffff
    prompt_hash=digest(tokens);assert q.get('parser_revision')=='native-qwen3-v2'
    prior=previous_sample(q,n,prompt_hash,seed)
    if prior is not None:return prior
    owner=(arm,case,idx);failure=None
    for attempt in range(5):
        key,z,base=POOL.acquire(arm,owner,n,exclusive=attempt>=1)
        emitted=0
        try:
            payload={'prompt':tokens,'n_predict':min(32768,CAP-n),'temperature':1.0,'top_p':0.95,'top_k':0,'min_p':0.0,'repeat_penalty':1.0,'samplers':['top_p','temperature'],'seed':seed,'cache_prompt':True,'return_tokens':True,'id_slot':key[1],'ignore_eos':False}
            h={'Authorization':'Bearer '+(ROOT/z['key']).read_text().strip()}
            t=time.monotonic();r=requests.post(base+'/completion',headers=h,json=payload,timeout=(10,1800));r.raise_for_status();reply=r.json()
            out=reply.get('tokens');assert isinstance(out,list) and not reply.get('truncated')
            emitted=len(out)
            text=TK.decode(out,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            if text.endswith('<|im_end|>'):text=text[:-len('<|im_end|>')]
            if text.endswith('<|endoftext|>'):text=text[:-len('<|endoftext|>')]
            rec={'event':'completion','arm':arm,'case':case,'trial':idx,'call':turn,'seed':seed,'raw_text':text,'input_tokens':n,'output_tokens':len(out),'origin':'fresh','parser_revision':'native-qwen3-v2','input_sha256':prompt_hash,'card':z['card'],'slot':key[1],'finish':reply.get('stop_type'),'seconds':round(time.monotonic()-t,3),'timings':reply.get('timings',{}),'infrastructure_retries':attempt}
            journal(STUDY/'runtime/inference_native.jsonl',{k:v for k,v in rec.items() if k not in ('raw_text','timings','event')})
            return rec
        except (OSError,requests.RequestException,ValueError,AssertionError) as e:
            failure=type(e).__name__+' '+str(e)[:220];journal(STUDY/'runtime/transport_errors.jsonl',{'arm':arm,'case':case,'trial':idx,'call':turn,'attempt':attempt+1,'reason':failure})
        finally:POOL.release(key,emitted)
        time.sleep(min(8,2**attempt))
    raise RuntimeError('backend unavailable after five same-seed attempts: '+str(failure))
class Handle(socketserver.StreamRequestHandler):
    def handle(self):
        try:q=json.loads(self.rfile.readline(160*2**20));ans=run(q)
        except Exception as e:ans={'event':'infra_failure','error':str(e)[-900:]};traceback.print_exc()
        try:self.wfile.write(json.dumps(ans,ensure_ascii=True,separators=(',',':')).encode()+b'\n')
        except BrokenPipeError:pass
class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads=True;request_queue_size=128
READY=threading.Event()
def previous_connections(pid):
    try:
        proc=Path('/proc',str(pid))
        args=(proc/'cmdline').read_bytes().split(b'\0')
        if b'scripts/q3add36/broker_resident.py' not in args:return 0
        sockets=set()
        for v in (proc/'fd').iterdir():
            try:q=os.readlink(v)
            except OSError:continue
            if q.startswith('socket:['):sockets.add(q[8:-1])
        return sum(1 for ln in Path('/proc/net/unix').read_text().splitlines()[1:] if len(w:=ln.split())>=8 and w[6] in sockets and w[5]=='03' and w[7].startswith(str(RT/'inference')))
    except OSError:return 0
def drain(pid):
    import signal
    while previous_connections(pid):time.sleep(2)
    try:
        proc=Path('/proc',str(pid));args=(proc/'cmdline').read_bytes().split(b'\0')
        if b'scripts/q3add36/broker_resident.py' in args and Path(os.readlink(proc/'cwd')).resolve()==ROOT:os.kill(pid,signal.SIGTERM)
    except (OSError,ProcessLookupError):pass
    for f in (STUDY/'runtime').glob('endpoint_*.json'):
        z=read(f);base='http://127.0.0.1:'+str(z['port']);h={'Authorization':'Bearer '+(ROOT/z['key']).read_text().strip()}
        for i in range(z['slots']):
            try:requests.post(base+'/slots/'+str(i)+'?action=erase',headers=h,timeout=3)
            except requests.RequestException:pass
    READY.set();print('previous calls drained; resident-slot scheduler ready',flush=True)
def main():
    global TK,SCHEMAS,SOURCES
    SOURCES=read(STUDY/'data/sealed_prior_calls.json')
    SCHEMAS=tools();TK=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    pid=int(os.environ.get('Q3_DRAIN_PID','0'));tmp=RT/('native_core_tmp_'+str(os.getpid())+'.sock')
    if not pid and SOCK.exists():
        try:
            with socket.socket(socket.AF_UNIX) as c:c.connect(str(SOCK));return
        except ConnectionRefusedError:SOCK.unlink()
    with Server(str(tmp),Handle) as srv:
        tmp.chmod(0o600);os.replace(tmp,SOCK);srv.timeout=2
        if pid:threading.Thread(target=drain,args=(pid,),daemon=True).start()
        else:READY.set()
        print('socket ready',flush=True)
        while not any((STUDY/'runtime'/k).exists() for k in ('complete.json','stop')):srv.handle_request()
    SOCK.unlink(missing_ok=True)
if __name__=='__main__':main()
