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
        self.signal=threading.Condition();self.busy={};self.last={};self.hold={};self.seen={};self.cached=[];self.next_refresh=0
    def refresh(self):
        now=time.monotonic()
        if now<self.next_refresh:return
        endpoints=[]
        for p in (STUDY/'runtime').glob('endpoint_*.json'):
            try:
                z=read(p);os.kill(z['pid'],0);base='http://127.0.0.1:'+str(z['port'])
                good=self.seen.get(z['pid'],0)>now
                if not good:
                    h=requests.get(base+'/health',timeout=.6);good=h.status_code==200
                if good:
                    self.seen[z['pid']]=now+20;endpoints.append((z,base))
            except (OSError,ValueError,requests.RequestException):continue
        self.cached=endpoints;self.next_refresh=now+2
    def acquire(self,arm,run,nt,exclusive=False):
        with self.signal:
            while True:
                self.refresh();best=None;rank=None
                for z,base in self.cached:
                    if z['arm']!=arm:continue
                    pid=z['pid'];active=[n for (p,i),n in self.busy.items() if p==pid]
                    charge=min(CAP,nt+8192)
                    if active and (exclusive or sum(active)+charge>CAP-2048):continue
                    for i in range(z['slots']):
                        key=(pid,i)
                        if key in self.busy:continue
                        score=(self.hold.get(key)!=run,len(active),self.last.get(key,0),z['card'],i)
                        if best is None or score<rank:best=(key,z,base);rank=score
                if best is not None:
                    key,z,base=best;self.busy[key]=CAP if exclusive else min(CAP,nt+8192);self.hold[key]=run;self.last[key]=time.monotonic();return key,z,base
                if (STUDY/'runtime/stop').exists():raise RuntimeError('stopped')
                self.signal.wait(.4)
    def release(self,key):
        with self.signal:self.busy.pop(key,None);self.signal.notify_all()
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
        key,z,base=POOL.acquire(arm,owner,n,exclusive=attempt>=2)
        try:
            payload={'prompt':tokens,'n_predict':min(32768,CAP-n),'temperature':1.0,'top_p':0.95,'top_k':0,'min_p':0.0,'repeat_penalty':1.0,'samplers':['top_p','temperature'],'seed':seed,'cache_prompt':True,'return_tokens':True,'id_slot':key[1],'ignore_eos':False}
            h={'Authorization':'Bearer '+(ROOT/z['key']).read_text().strip()}
            t=time.monotonic();r=requests.post(base+'/completion',headers=h,json=payload,timeout=(10,1800));r.raise_for_status();reply=r.json()
            out=reply.get('tokens');assert isinstance(out,list) and not reply.get('truncated')
            text=TK.decode(out,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            if text.endswith('<|im_end|>'):text=text[:-len('<|im_end|>')]
            if text.endswith('<|endoftext|>'):text=text[:-len('<|endoftext|>')]
            rec={'event':'completion','arm':arm,'case':case,'trial':idx,'call':turn,'seed':seed,'raw_text':text,'input_tokens':n,'output_tokens':len(out),'input_sha256':digest(tokens),'card':z['card'],'finish':reply.get('stop_type'),'seconds':round(time.monotonic()-t,3),'timings':reply.get('timings',{}),'infrastructure_retries':attempt}
            journal(STUDY/'runtime/inference.jsonl',{k:v for k,v in rec.items() if k not in ('raw_text','timings','event')})
            return rec
        except (OSError,requests.RequestException,ValueError,AssertionError) as e:
            failure=type(e).__name__+' '+str(e)[:220];journal(STUDY/'runtime/transport_errors.jsonl',{'arm':arm,'case':case,'trial':idx,'call':turn,'attempt':attempt+1,'reason':failure})
        finally:POOL.release(key)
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
def main():
    global TK,SCHEMAS
    SCHEMAS=tools();TK=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    if SOCK.exists():
        try:
            with socket.socket(socket.AF_UNIX) as c:c.connect(str(SOCK));return
        except ConnectionRefusedError:SOCK.unlink()
    with Server(str(SOCK),Handle) as srv:
        SOCK.chmod(0o600);srv.timeout=2;print('broker ready',flush=True)
        while not any((STUDY/'runtime'/k).exists() for k in ('complete.json','stop')):srv.handle_request()
    SOCK.unlink(missing_ok=True)
if __name__=='__main__':main()
