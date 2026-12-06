"""Host-side private interface to one issue's official overlay."""
import json
import os
from pathlib import Path
import select
import subprocess
import time
from common500 import *
class Box:
    def __init__(self,site,attempt):
        image=read(site/'image.json');im=(ROOT/image['path']).resolve();assert im.is_relative_to(ROOT/'.runtime') and (im/'rootfs/.ready').exists()
        conf=im/'lowerdirs.json';low=[(ROOT/x).resolve() for x in read(conf)['lowerdirs']] if conf.is_file() else [(im/'rootfs').resolve()]
        if not all(x.is_relative_to(ROOT/'.runtime') and x.is_dir() and not any(z in str(x) for z in ':,') for x in low):raise RuntimeError('invalid immutable checkout')
        state=attempt/'sandbox';state.mkdir()
        for n in ('upper','work','merged'):(state/n).mkdir()
        info=read(site/'case.json');safe=info['static_defensive'];cpu=int(digest([info['id'],attempt.name])[:8],16)
        cmd='exec /run/oh-python/bin/python3.12 -u /run/q3inside.py '+('static' if safe else 'normal')+' '+str(cpu)
        env=dict(os.environ,Q3OH_ACTOR='1',DS500_INSTANCE=info['id']);env.pop('DS500_IS_OFFICIAL',None);env.pop('DS500_FIXED_WEB',None)
        self.log=(attempt/'sandbox.log').open('a')
        self.p=subprocess.Popen(['unshare','-Urnm','bash',str(ROOT/'scripts/q3add36/project_shell.sh'),':'.join(map(str,low)),str(state),'-c',cmd],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,cwd=ROOT)
        self.head=image['checkout_head']
        try:
            v=self._read(80);assert v.get('ready')
        except Exception:
            self.close();raise
    def _read(self,t):
        if not select.select([self.p.stdout],[],[],t)[0]:raise RuntimeError('sandbox transport timeout')
        line=self.p.stdout.readline()
        if not line:raise RuntimeError('isolated tool runtime exited, see sandbox.log')
        z=json.loads(line)
        if 'infrastructure_error' in z:raise RuntimeError(z['infrastructure_error'])
        return z
    def call(self,name,args=None):
        pay={'op':name,'args':args or {}}
        if name=='export':pay['head']=self.head
        self.p.stdin.write(json.dumps(pay,ensure_ascii=True).encode()+b'\n');self.p.stdin.flush()
        return self._read(1900)
    def close(self):
        try:
            if self.p.poll() is None:
                self.p.stdin.write(b'{"op":"close"}\n');self.p.stdin.flush();self.p.stdin.close();self.p.wait(timeout=8)
        except (OSError,subprocess.TimeoutExpired):
            if self.p.poll() is None:self.p.terminate()
            try:self.p.wait(timeout=4)
            except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
        self.log.close()
