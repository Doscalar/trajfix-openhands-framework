"""Start a private FP16 llama.cpp inference service for one frozen arm on one visible GPU."""
import argparse,os,secrets,socket,subprocess,time
from pathlib import Path
from common500 import *
RT=ROOT/'.runtime/qwen3_trajfix_add36'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('arm');ap.add_argument('gpu',type=int);args=ap.parse_args();a=args.arm;g=args.gpu;rt=STUDY/'runtime';port=0
    with socket.socket() as test:test.bind(('127.0.0.1',0));port=test.getsockname()[1]
    key=STUDY/'private'/('serving_'+str(g)+'.key')
    token=secrets.token_urlsafe(32)
    fd=os.open(key,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600);os.write(fd,(token+'\n').encode());os.close(fd)
    model=RT/'models'/('base-f16.gguf' if a=='A' else a+'-f16.gguf')
    while not model.exists() or not (rt/('base_gguf.sha256' if a=='A' else a+'_gguf.sha256')).exists():
        if (rt/'stop').exists():return
        time.sleep(4)
    e=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(g),HOME=str(RT/'home'),TMPDIR=str(RT/'tmp'),XDG_CACHE_HOME=str(RT/'cache'),CUDA_CACHE_PATH=str(RT/'cache/cuda'))
    cmd=[str(RT/'build/bin/llama-server'),'-m',str(model),'--host','127.0.0.1','--port',str(port),'--api-key-file',str(key),'--no-webui','--threads-http','12','-t','4','-tb','4','-ngl','99','-np','8','--kv-unified','-c','131072','-b','512','-ub','128','-fa','on','-ctk','q8_0','-ctv','q8_0','--rope-scaling','yarn','--rope-scale','4','--yarn-orig-ctx','32768','--override-kv','qwen3.context_length=int:131072','--no-context-shift','--cache-ram','2048','--ctx-checkpoints','0','--no-warmup']
    slotdir=RT/'cache'/('slots_'+str(g));slotdir.mkdir(parents=True,exist_ok=True)
    cmd+=['--slot-save-path',str(slotdir)]
    with (STUDY/'logs'/('llama_'+str(g)+'.log')).open('a') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=e,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    rec=rt/('endpoint_'+str(g)+'.json');atomic(rec,{'arm':a,'card':g,'port':port,'pid':child.pid,'key':relative(key),'slots':8,'ctx':131072,'weights':relative(model),'unix':time.time()})
    try:
        while child.poll() is None and not any((rt/x).exists() for x in ('stop','complete.json','retire_'+str(g))):time.sleep(3)
        if child.poll() is not None and child.returncode:raise RuntimeError('server exit '+str(child.returncode))
    finally:
        if child.poll() is None:child.terminate()
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:child.kill();child.wait()
        if rec.exists() and read(rec).get('pid')==child.pid:rec.unlink()
if __name__=='__main__':main()
