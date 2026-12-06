"""Durable scheduler for all 100 fixed issues x four trials x three policies."""
import collections
import concurrent.futures as cf
import fcntl
import os
import subprocess
import sys
import time
from common500 import *
from native_paths import trialpath
RT=ROOT/'.runtime/qwen3_trajfix_add36'
def run(n,a,i,kind):
    loc=casepath(n);fold=trialpath(n,a,i);fold.mkdir(parents=True,exist_ok=True)
    py=RT/'ohvenv/bin/python' if kind=='generate' else ROOT/'.runtime/venv/bin/python'
    exe='actor_native.py' if kind=='generate' else 'score_one_native.py'
    env=dict(os.environ,HOME=str(RT/'home'),TMPDIR=str(RT/'tmp'),XDG_CACHE_HOME=str(RT/'cache'),MPLCONFIGDIR=str(RT/'cache/mpl'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',MSWEA_SILENT_STARTUP='1',LITELLM_LOCAL_MODEL_COST_MAP='True',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(ROOT/'scripts'),TRAJFIX_IMAGE_DIR=str(ROOT/read(loc/'image.json')['path']),DS500_INSTANCE=n)
    cmd=[str(py),'-u',str(ROOT/'scripts/q3add36'/exe),a,n,str(i)]
    with (fold/(kind+'.lock')).open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 0
        if (fold/('generation.json' if kind=='generate' else 'outcome.json')).exists():return 0
        with (fold/(kind+'.log')).open('a') as logs:
            return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,cwd=ROOT,stdout=logs,stderr=subprocess.STDOUT).returncode
def main():
    rt=STUDY/'runtime';lock=(rt/'supervisor.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    ids=read(STUDY/'data/eval100.json')['ids'];assert len(set(ids))==100
    keys=sorted([(n,i) for n in ids for i in range(1,5)],key=lambda p:digest(['paper-order-v1',*p]))
    running={};cool={};failed=collections.Counter();last=0
    with cf.ThreadPoolExecutor(115) as pool:
        while not (rt/'stop').exists():
            for f,key in list(running.items()):
                if not f.done():continue
                try:code=f.result()
                except Exception:code=96
                if code:
                    failed[key]+=1;cool[key]=time.time()+min(270,8*2**min(5,failed[key]))
                    journal(rt/'jobs_errors.jsonl',{'key':key,'retry':failed[key],'rc':code})
                del running[f]
            devices=collections.Counter()
            for p in rt.glob('endpoint_*.json'):
                try:
                    z=read(p);os.kill(z['pid'],0);devices[z['arm']]+=1
                except (OSError,KeyError,ValueError):pass
            active=set(running.values());counts=collections.Counter((a,t) for n,a,i,t in active);status={}
            for a in 'ABC':
                gen=scored=0
                for n,i in keys:
                    d=trialpath(n,a,i);g=(d/'generation.json').exists();o=(d/'outcome.json').exists()
                    gen+=int(g);scored+=int(o)
                    if o:continue
                    t='score' if g else 'generate';key=n,a,i,t
                    if key in active or cool.get(key,0)>time.time():continue
                    if t=='score':
                        if not (casepath(n)/'fresh_controls.json').exists() or sum(v for (arm,j),v in counts.items() if j=='score')>=10:continue
                    elif not devices[a] or counts[a,t]>=min(40,devices[a]*10):continue
                    running[pool.submit(run,*key)]=key;active.add(key);counts[a,t]+=1
                status[a]={'generated':gen,'graded':scored,'generating':counts[a,'generate'],'grading':counts[a,'score'],'serving_cards':devices[a]}
            if time.time()-last>=10 or all(v['graded']==400 for v in status.values()):
                atomic(rt/'rollouts.json',{'arms':status,'unix':time.time(),'expected_per_arm':400});last=time.time()
            if all(v['graded']==400 for v in status.values()):break
            time.sleep(2)
if __name__=='__main__':main()
