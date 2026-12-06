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
from protocol import MODEL,RT,CAP,tools,normalize_messages
SOCK=RT/'inference.sock'
class Pool:
    def __init__(self):
        self.signal=threading.Condition();self.busy={};self.last={};self.hold={};self.kept={};self.seen={};self.cached=[];self.next_refresh=0;self.priority={}
    def refresh(self):
        now=time.monotonic()
        if now<self.next_refresh:return
        endpoints=[]
        for p in (STUDY/'runtime').glob('endpoint_*.json'):
            try:
                z=read(p);os.kill(z['pid'],0);base='http://127.0.0.1:'+str(z['port'])
                good=self.seen.get(z['pid'],0)>now
                if not good:good=requests.get(base+'/health',timeout=.6).status_code==200
                if good:self.seen[z['pid']]=now+20;endpoints.append((z,base))
            except (OSError,ValueError,requests.RequestException):continue
        self.cached=endpoints;self.next_refresh=now+2
    def clear_unused(self,pid,z,base,key,all_idle):
        keys=[k for k in self.kept if k[0]==pid and k!=key and k not in self.busy and self.kept[k]>0]
        if not all_idle and sum(v for k,v in self.kept.items() if k[0]==pid)<44000:return
        for k in sorted(keys,key=lambda k:self.last.get(k,0)):
            try:
                h={'Authorization':'Bearer '+(ROOT/z['key']).read_text().strip()}
                result=requests.post(base+'/slots/'+str(k[1])+'?action=erase',headers=h,timeout=3)
                if result.ok:self.kept[k]=0;self.hold.pop(k,None)
            except requests.RequestException:pass
    def acquire(self,arm,run,nt,exclusive=False):
        READY.wait()
        strong=exclusive or nt>=40000;ticket=threading.get_ident()
        with self.signal:
            while True:
                self.refresh();best=None;rank=None
                pool=[(z,base) for z,base in self.cached if z['arm']==arm]
                valid={z['pid'] for z,_ in self.cached}
                for p in list(self.priority):
                    if p not in valid:self.priority.pop(p,None)
                if strong and not any(self.priority.get(z['pid'])==ticket for z,_ in pool):
                    free=[z for z,_ in pool if z['pid'] not in self.priority]
                    if free:
                        target=min(free,key=lambda z:sum(1 for k in self.busy if k[0]==z['pid']))
                        self.priority[target['pid']]=ticket
                for z,base in pool:
                    pid=z['pid'];owner=self.priority.get(pid)
                    if owner is not None and owner!=ticket:continue
                    if strong and owner!=ticket:continue
                    active=[size for (p,i),size in self.busy.items() if p==pid]
                    longest=max([nt,*active]);limit=4 if longest<11000 else 3 if longest<21000 else 2
                    if active and (strong or len(active)>=limit or sum(active)+nt>44000):continue
                    for i in range(min(4,z['slots'])):
                        key=(pid,i)
                        if key in self.busy:continue
                        score=(self.hold.get(key)!=run,len(active),self.last.get(key,0),z['card'],i)
                        if best is None or score<rank:best=(key,z,base);rank=score
                if best is not None:
                    key,z,base=best;self.busy[key]=CAP if strong else nt;self.hold[key]=run;self.last[key]=time.monotonic()
                    self.clear_unused(key[0],z,base,key,strong);self.kept[key]=nt
                    return key,z,base
                if (STUDY/'runtime/stop').exists():raise RuntimeError('stopped')
                self.signal.wait(.4)
    def release(self,key,output=0):
        with self.signal:
            size=self.busy.pop(key,None);self.kept[key]=self.kept.get(key,0)+output
            if self.priority.get(key[0])==threading.get_ident():self.priority.pop(key[0],None)
            self.signal.notify_all()
POOL=Pool();TK=None;SCHEMAS=None
def run(q):
    arm=q['arm'];idx=q['trial'];turn=q['call'];case=q['case'];assert arm in 'ABC' and 1<=idx<=4 and 1<=turn<=300
    assert [s['function']['name'] for s in q['tools']]==[s['function']['name'] for s in SCHEMAS]
    m=normalize_messages(q['messages']);tokens=TK.apply_chat_template(m,tools=SCHEMAS,tokenize=True,add_generation_prompt=True,enable_thinking=True)
    n=len(tokens)
    if n>CAP-4096:return {'event':'context_overflow','input_tokens':n}
    seed=int(digest(['trajfix-paper-seed-v1',case,idx,turn])[:8],16)&0x7fffffff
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
            rec={'event':'completion','arm':arm,'case':case,'trial':idx,'call':turn,'seed':seed,'raw_text':text,'input_tokens':n,'output_tokens':len(out),'input_sha256':digest(tokens),'card':z['card'],'finish':reply.get('stop_type'),'seconds':round(time.monotonic()-t,3),'timings':reply.get('timings',{}),'infrastructure_retries':attempt}
            journal(STUDY/'runtime/inference.jsonl',{k:v for k,v in rec.items() if k not in ('raw_text','timings','event')})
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
        if b'scripts/q3add36/broker.py' not in args:return 0
        sockets=set()
        for v in (proc/'fd').iterdir():
            try:q=os.readlink(v)
            except OSError:continue
            if q.startswith('socket:['):sockets.add(q[8:-1])
        return sum(1 for ln in Path('/proc/net/unix').read_text().splitlines()[1:] if len(w:=ln.split())>=8 and w[6] in sockets and w[5]=='03' and w[7]==str(SOCK))
    except OSError:return 0
def drain(pid):
    import signal
    while previous_connections(pid):time.sleep(2)
    try:
        proc=Path('/proc',str(pid));args=(proc/'cmdline').read_bytes().split(b'\0')
        if b'scripts/q3add36/broker.py' in args and Path(os.readlink(proc/'cwd')).resolve()==ROOT:os.kill(pid,signal.SIGTERM)
    except (OSError,ProcessLookupError):pass
    for f in (STUDY/'runtime').glob('endpoint_*.json'):
        z=read(f);base='http://127.0.0.1:'+str(z['port']);h={'Authorization':'Bearer '+(ROOT/z['key']).read_text().strip()}
        for i in range(z['slots']):
            try:requests.post(base+'/slots/'+str(i)+'?action=erase',headers=h,timeout=3)
            except requests.RequestException:pass
    READY.set();print('previous requests drained; adaptive context-aware batching ready',flush=True)
def main():
    global TK,SCHEMAS
    SCHEMAS=tools();TK=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    pid=int(os.environ.get('Q3_DRAIN_PID','0'));tmp=RT/('inference_transition_'+str(os.getpid())+'.sock')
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
