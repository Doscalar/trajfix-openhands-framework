"""Connected-side image transport. Reads ranked demand; only pinned OCI bytes reach the server."""
import collections
import concurrent.futures as cf
import datetime
import hashlib
import io
import json
import threading
import time
import uuid

PROJECT="/data0/luyz/TRAJFIX"
WORK=PROJECT+"/.runtime/swe_rebench_v21/draw400_v1"
LOGS=PROJECT+"/results/swe_rebench_v21_draw400_v1"
local=threading.local()


def store(fs,path,val):
    data=(json.dumps(val,separators=(",",":"),ensure_ascii=True)+"\n").encode()
    temp=path+"."+uuid.uuid4().hex+".tmp"
    fs.putfo(io.BytesIO(data),temp,file_size=len(data));fs.posix_rename(temp,path)


def load(fs,path,default=None):
    try:
        with fs.open(path,"rb") as fp:return json.load(fp)
    except FileNotFoundError:return default


def run(control, connection, workers=10):
    fs=control.open_sftp()
    with fs.open(PROJECT+"/scripts/openhands_teacher/rebench_v21/relay_image.py","rb") as f:source=f.read().decode()
    module={"__name__":"pinned_relay"}
    exec(compile(source,"project-relay","exec"),module)
    module["mkdir"](fs,WORK+"/transfers")
    jobs={};cool={};done=0;blocked_until=0;last_stat=0
    def one(task):
        name=task["id"];image=task["image"];stamp=image.split("@sha256:")[1]
        if not hasattr(local,"ssh") or not local.ssh.get_transport() or not local.ssh.get_transport().is_active():
            local.ssh=connection()
        s=local.ssh.open_sftp();path=WORK+"/transfers/"+stamp+".json"
        before=load(s,path,{}) or {}
        tries=int(before.get("attempts",0))+1;start=time.time()
        state={"id":name,"image":image,"attempts":tries,"started":start,"state":"fetching"}
        try:
            store(s,path,state)
            result=module["stage"](local.ssh,image)
            state.update(state="ready",layout=result,completed=time.time())
        except Exception as e:
            response=getattr(e,"response",None)
            code=getattr(response,"status_code",None)
            # Signed CDN URLs may contain credentials; record only the exception class and HTTP status.
            if code==429:
                headers=response.headers
                try:delay=int(headers.get("Retry-After",""))
                except ValueError:delay=min(1800,60*(2**min(tries-1,5)))
                state.update(state="rate_limited",retry_after=time.time()+max(5,delay))
            else:
                state.update(state="transfer_retry",retry_after=time.time()+min(300,10*(2**min(tries-1,4))))
            state.update(error=type(e).__name__,http_status=code,ended=time.time())
        try:store(s,path,state)
        finally:s.close()
        return state
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            now=time.time()
            for f,key in list(jobs.items()):
                if not f.done():continue
                del jobs[f]
                try:state=f.result()
                except Exception as ex:
                    state={"state":"transport_retry","retry_after":now+15,"error":type(ex).__name__}
                if state["state"]=="ready":done+=1
                else:
                    cool[key]=state["retry_after"]
                    if state["state"]=="rate_limited":blocked_until=max(blocked_until,cool[key])
                    print("queue",state["state"],state.get("id"),state.get("http_status"),flush=True)
            queue=load(fs,WORK+"/transfer_queue.json",{}) or {}
            if queue.get("complete") and not jobs:break
            state=load(fs,LOGS+"/progress.json",{}) or {}
            if now>=blocked_until and state.get("free_gib",1000)>90:
                active=set(jobs.values())
                for task in queue.get("tasks",[]):
                    h=task["image"].split("@sha256:")[1]
                    if len(jobs)>=workers:break
                    if h in active or now<cool.get(h,0):continue
                    path=PROJECT+"/.runtime/swe_rebench_v21/incoming/"+h+"/index.json"
                    try:
                        fs.stat(path);continue
                    except FileNotFoundError:pass
                    prior=load(fs,WORK+"/transfers/"+h+".json",{}) or {}
                    if now<prior.get("retry_after",0):continue
                    jobs[pool.submit(one,task)]=h;active.add(h)
            if now-last_stat>=25:
                s={"updated":now,"workers":workers,"inflight":len(jobs),"completed_this_process":done,"blocked_until":blocked_until,
                   "requested_images":len(queue.get("tasks",[]))}
                store(fs,WORK+"/transfer_status.json",s);print(json.dumps(s),flush=True);last_stat=now
            time.sleep(3)
    fs.close()
