"""Limit active conversations per serving lane so multi-turn KV prefixes stay resident."""
import collections
import ctypes
import fcntl
import json
import os
import socket
import socketserver
import threading
import time
from pathlib import Path
from common500 import *
from native_paths import trialpath
RT=ROOT/'.runtime/qwen3_trajfix_add36';PUBLIC=RT/'native_eval.sock';CORE=RT/'native_eval_core.sock'
class Admission:
    def __init__(self):
        self.cv=threading.Condition();self.active={};self.waiting=collections.OrderedDict();self.caps={};self.refreshed=0
    def update(self):
        when=time.monotonic()
        if when-self.refreshed<2:return
        caps=collections.Counter()
        for f in (STUDY/'runtime').glob('endpoint_*.json'):
            try:
                z=read(f);os.kill(z['pid'],0);caps[z['arm']]+=min(2,z['slots'])
            except (OSError,ValueError):continue
        self.caps=caps;self.refreshed=when
        for k,v in list(self.active.items()):
            a,n,i=k
            if not v['inflight'] and ((trialpath(n,a,i)/'generation.json').is_file() or when-v['last']>100):
                self.active.pop(k,None)
    def acquire(self,key):
        arm,n,i=key;token=threading.get_ident()
        with self.cv:
            self.update();now=time.monotonic();v=self.active.get(key)
            # Finite turns in the admission queue prevent a long running issue starving other seeds.
            if v and not v['inflight'] and now-v['since']>=900 and any(k[0]==arm for k,_ in self.waiting.values()):
                self.active.pop(key);v=None
            self.waiting[token]=(key,now)
            try:
                while True:
                    self.update();now=time.monotonic();v=self.active.get(key)
                    if v and not v['inflight']:
                        v['inflight']=True;v['last']=now;return
                    capacity=self.caps.get(arm,0);taken=sum(x[0]==arm for x in self.active)
                    first=next((t for t,(k,at) in self.waiting.items() if k[0]==arm and k not in self.active),None)
                    if not v and taken<capacity and first==token:
                        self.active[key]={'since':now,'last':now,'inflight':True};return
                    if (STUDY/'runtime/stop').exists():raise RuntimeError('study stopped')
                    self.cv.wait(.6)
            finally:self.waiting.pop(token,None);self.cv.notify_all()
    def release(self,key):
        with self.cv:
            if key in self.active:self.active[key].update(last=time.monotonic(),inflight=False)
            self.cv.notify_all()
GATE=Admission()
class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            payload=self.rfile.readline(160*2**20)
            if not payload:return
            q=json.loads(payload);key=(q['arm'],q['case'],int(q['trial']));GATE.acquire(key)
            try:
                with socket.socket(socket.AF_UNIX) as c:
                    c.settimeout(12200);c.connect(str(CORE));c.sendall(payload)
                    with c.makefile('rb') as src:reply=src.readline(40*2**20)
                if not reply:raise RuntimeError('inference broker closed the transport')
            finally:GATE.release(key)
            self.wfile.write(reply)
        except Exception as e:
            try:self.wfile.write(json.dumps({'event':'infra_failure','error':'inference admission: '+str(e)[:400]}).encode()+b'\n')
            except OSError:pass
class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads=True;request_queue_size=128
def exchange(a,b):
    libc=ctypes.CDLL(None,use_errno=True)
    rc=libc.renameat2(-100,os.fsencode(a),-100,os.fsencode(b),2)
    if rc!=0:
        err=ctypes.get_errno();raise OSError(err,os.strerror(err))
def main():
    rt=STUDY/'runtime';lease=(rt/'affinity_native.lock').open('a')
    try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    if PUBLIC.exists():raise RuntimeError('an existing admission socket requires inspection')
    with Server(str(PUBLIC),Handler) as srv:
        PUBLIC.chmod(0o600);srv.timeout=1
        journal(rt/'operations.jsonl',{'event':'prefix-cache-affinity','policy':'underlying seeds, prompts, model and decoding unchanged; two resident rollouts per endpoint, FIFO admission, 15-minute service quantum, and temporary release on prolonged tool work'})
        print('rollout affinity active',flush=True);tick=0
        while not any((rt/k).exists() for k in ('stop','complete.json')):
            srv.handle_request()
            if time.time()-tick>15:
                with GATE.cv:
                    atomic(rt/'affinity_status.json',{'unix':time.time(),'admitted':dict(collections.Counter(k[0] for k in GATE.active)),'waiting':dict(collections.Counter(k[0] for k,_ in GATE.waiting.values())),'capacities':dict(GATE.caps)})
                tick=time.time()
if __name__=='__main__':main()
