"""Additional cooperative transfer lanes for ranked OCI images; no duplicate task assessments."""
import concurrent.futures as cf
import json
import time
import uuid

def run(control, connection, count=5, frontier=22, report='extra_transfers.json'):
    if report not in ('extra_transfers.json','far_transfers.json') or frontier<20:
        raise ValueError('Invalid transfer lane configuration')
    fs=control.open_sftp()
    root="/data0/luyz/TRAJFIX";work=root+"/.runtime/swe_rebench_v21/draw400_v1"
    scope={"__name__":"image_client"}
    with fs.open(root+"/scripts/swe_draw400/network_client.py","rb") as f:exec(compile(f.read().decode(),"image_client","exec"),scope)
    relay={"__name__":"native_relay"}
    with fs.open(root+"/scripts/openhands_teacher/rebench_v21/relay_image.py","rb") as f:exec(compile(f.read().decode(),"native_relay","exec"),relay)
    owner=uuid.uuid4().hex;load,store=scope["load"],scope["store"]
    def one(task):
        # Reuse one authenticated SSH connection per extra lane.
        ns=scope["local"]
        if not hasattr(ns,"ssh") or not ns.ssh.get_transport() or not ns.ssh.get_transport().is_active():
            ns.ssh=connection()
        layout=relay["stage"](ns.ssh,task["image"])
        return layout
    jobs={};gate=0;done=0
    with cf.ThreadPoolExecutor(max_workers=count) as pool:
        while True:
            now=time.time();q=load(fs,work+"/transfer_queue.json",{}) or {}
            for future,(task,h,state) in list(jobs.items()):
                if not future.done():continue
                del jobs[future]
                try:
                    loc=future.result();state.update(state="ready",layout=loc,completed=now);state.pop("retry_after",None);done+=1
                except Exception as exc:
                    resp=getattr(exc,"response",None);code=getattr(resp,"status_code",None);delay=25
                    if code==429:
                        try:delay=int(resp.headers.get("Retry-After","120"))
                        except ValueError:delay=120
                        gate=max(gate,now+delay)
                    state.update(state="rate_limited" if code==429 else "transfer_retry",http_status=code,
                                 retry_after=now+delay,error=type(exc).__name__,ended=now)
                store(fs,work+"/transfers/"+h+".json",state)
            if q.get("complete") and not jobs:break
            primary=load(fs,work+"/transfer_status.json",{}) or {}
            progress=load(fs,root+"/results/swe_rebench_v21_draw400_v1/progress.json",{}) or {}
            todo=q.get("tasks",[])
            # Leave the primary dispatcher's frontier to it. Reservations use its retry-after convention.
            if now>=max(gate,primary.get("blocked_until",0)) and progress.get("free_gib",0)>90:
                for task in todo[frontier:]:
                    if len(jobs)>=count:break
                    h=task["image"].split("@sha256:")[1];p=work+"/transfers/"+h+".json"
                    state=load(fs,p,{}) or {}
                    if state.get("state")=="fetching" or state.get("state")=="ready" or now<state.get("retry_after",0):continue
                    try:
                        fs.stat(root+"/.runtime/swe_rebench_v21/incoming/"+h+"/index.json");continue
                    except FileNotFoundError:pass
                    state={"id":task["id"],"image":task["image"],"attempts":state.get("attempts",0)+1,"owner":owner,
                           "state":"fetching_extra","started":now,"retry_after":now+3600}
                    store(fs,p,state);jobs[pool.submit(one,task)]=(task,h,state);time.sleep(.25)
            store(fs,work+"/"+report,{"updated":now,"workers":count,"inflight":len(jobs),"completed":done,"blocked_until":gate})
            time.sleep(6)
    fs.close()
