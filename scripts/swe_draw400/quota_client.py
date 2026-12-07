"""Anonymous OCI relay using the registry's advertised allowance and a single shared cooldown."""
import concurrent.futures as cf
import email.utils
import json
import threading
import time
from urllib.parse import urlparse

import requests


class AllowanceWait(Exception):
    pass


def retry_time(headers, default):
    raw=headers.get("Retry-After")
    if raw:
        try:return time.time()+max(1,int(raw))
        except ValueError:
            try:return email.utils.parsedate_to_datetime(raw).timestamp()
            except (TypeError,ValueError):pass
    return time.time()+default


class Budget:
    def __init__(self, next_probe):
        self.lock=threading.Lock()
        self.remaining=0
        self.probe_at=next_probe
        self.last={"status":429,"origin":"existing_public_registry_receipt"}

    def reserve(self):
        with self.lock:
            if self.remaining<=0:
                raise AllowanceWait("Waiting for public manifest allowance")
            self.remaining-=1
            if self.remaining==0:
                self.probe_at=max(self.probe_at,time.time()+300)

    def record(self,kind,response):
        with self.lock:
            now=time.time();r=response
            header=r.headers.get("ratelimit-remaining")
            amount=None
            if header:
                try:amount=int(header.split(";")[0].strip())
                except ValueError:pass
            if kind=="HEAD":
                if r.status_code==200:
                    self.remaining=max(0,amount) if amount is not None else 1
                    self.probe_at=0 if self.remaining else retry_time(r.headers,480)
                else:
                    self.remaining=0;self.probe_at=retry_time(r.headers,480)
            elif kind=="manifests" and r.status_code==200 and amount is not None:
                self.remaining=min(self.remaining,max(0,amount))
                if self.remaining==0:self.probe_at=max(self.probe_at,now+300)
            if r.status_code==429:
                self.remaining=0;self.probe_at=max(self.probe_at,retry_time(r.headers,480))
            if kind=="HEAD" or r.status_code==429:
                self.last={"time":now,"method":kind,"status":r.status_code,"host":urlparse(r.url).hostname,
                           "remaining":header,"limit":r.headers.get("ratelimit-limit"),"retry_after":r.headers.get("Retry-After")}

    def state(self):
        with self.lock:return self.remaining,self.probe_at,dict(self.last)


def run(control,connection,workers=10):
    fs=control.open_sftp();root="/data0/luyz/TRAJFIX";work=root+"/.runtime/swe_rebench_v21/draw400_v1"
    def module(path):
        ns={"__name__":"approved_public_image_relay"}
        with fs.open(root+"/"+path,"rb") as f:exec(compile(f.read().decode(),path,"exec"),ns)
        return ns
    relay=module("scripts/openhands_teacher/rebench_v21/relay_image.py");net=module("scripts/swe_draw400/network_client.py")
    load,store=net["load"],net["store"]
    prior=load(fs,work+"/quota_state.json",{}) or {}
    initial=load(fs,work+"/quota_initial.json",{}) or {}
    budget=Budget(max(prior.get("probe_at",0),initial.get("first_head_utc",0)))
    ref=load(fs,root+"/results/swe_rebench_v21_draw400_v1/cases/wikimedia-gadgets__twinkle-1504/input/rank.json")["image"]
    repo=ref.split("@")[0].split("/",1)[1].split(":")[0];probe_digest=ref.split("@")[1]
    def allow_blob_request():
        available, until, observed = budget.state()
        if observed.get("status") == 429 and time.time() < until:
            raise AllowanceWait("Honouring the public registry's cooldown")
    parts=module("scripts/swe_draw400/blob_ranges_client.py")["RangeTransfer"](workers=16,gate=allow_blob_request)
    local=threading.local();done=0;jobs={};last_log=0
    def head():
        with requests.Session() as http:
            with http.get("https://auth.docker.io/token",params={"service":"registry.docker.io","scope":"repository:"+repo+":pull"},timeout=(10,25)) as token:
                if token.status_code==429:budget.record("HEAD",token);return
                token.raise_for_status();t=token.json()["token"]
            with http.head("https://registry-1.docker.io/v2/"+repo+"/manifests/"+probe_digest,
                           headers={"Authorization":"Bearer "+t,"Accept":relay["ACCEPT"]},timeout=(10,25)) as v:
                budget.record("HEAD",v)
    def one(row):
        if not hasattr(local,"ssh") or not local.ssh.get_transport() or not local.ssh.get_transport().is_active():
            local.ssh=connection()
        return relay["stage"](local.ssh,row["image"],before_manifest=budget.reserve,on_response=budget.record,range_transport=parts)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            now=time.time()
            for f,(row,h,ticket) in list(jobs.items()):
                if not f.done():continue
                del jobs[f]
                try:
                    layout=f.result();ticket.update(state="ready",layout=layout,completed=now);ticket.pop("retry_after",None);done+=1
                except Exception as exc:
                    resp=getattr(exc,"response",None);status=getattr(resp,"status_code",None)
                    if isinstance(exc,AllowanceWait) or status==429:
                        avail,until,last=budget.state()
                        ticket.update(state="rate_limited",http_status=status,ended=now,retry_after=max(now+6,until),error=type(exc).__name__)
                    else:
                        delay=min(300,20*2**min(ticket["attempts"]-1,4))
                        ticket.update(state="transfer_retry",http_status=status,retry_after=now+delay,ended=now,
                                      error=type(exc).__name__,detail=(str(exc).split("https://")[0] if not resp else "")[:160],http_origin=urlparse(getattr(resp,"url","") or "").hostname)
                store(fs,work+"/transfers/"+h+".json",ticket)
            q=load(fs,work+"/transfer_queue.json",{}) or {}
            if q.get("complete") and not jobs:break
            avail,until,last=budget.state()
            if not avail and now>=until:
                try:head()
                except requests.RequestException as exc:
                    with budget.lock:
                        budget.remaining=0;budget.probe_at=now+240;budget.last={"time":now,"method":"HEAD","error":type(exc).__name__}
                avail,until,last=budget.state()
                with fs.open(root+"/results/swe_rebench_v21_draw400_v1/registry_observations.jsonl","ab") as f:
                    f.write((json.dumps(last,separators=(",",":"))+"\n").encode())
                print("public registry check",json.dumps(last),flush=True)
            if avail>0:
                active={h for _,h,_ in jobs.values()}
                for row in q.get("tasks",[]):
                    if len(jobs)>=workers or budget.state()[0]<1:break
                    h=row["image"].split("@sha256:")[1]
                    if h in active:continue
                    try:fs.stat(root+"/.runtime/swe_rebench_v21/incoming/"+h+"/index.json");continue
                    except FileNotFoundError:pass
                    p=work+"/transfers/"+h+".json";old=load(fs,p,{}) or {}
                    if old.get("state")=="transfer_retry" and now<old.get("retry_after",0):continue
                    ticket={"id":row["id"],"image":row["image"],"attempts":old.get("attempts",0)+1,"state":"fetching","started":now}
                    store(fs,p,ticket);jobs[pool.submit(one,row)]=(row,h,ticket);active.add(h)
                    time.sleep(.16)
            avail,until,last=budget.state()
            if now-last_log>=14:
                state={"updated":now,"workers":workers,"inflight":len(jobs),"completed_this_process":done,
                       "blocked_until":0 if avail>0 else until,"remaining_observed_or_reserved":avail,
                       "requested_images":len(q.get("tasks",[])),"last_registry_observation":last}
                store(fs,work+"/transfer_status.json",state)
                store(fs,work+"/quota_state.json",{"probe_at":until,"remaining":avail,"last":last})
                if now-last_log>90:print("relay",done,avail,flush=True)
                last_log=now
            time.sleep(4)
    parts.close()
    fs.close()


if __name__=="__main__":
    import argparse
    import base64
    import hashlib
    import hmac
    import os
    import paramiko

    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server",required=True)
    ap.add_argument("--user",required=True)
    ap.add_argument("--workers",type=int,default=10)
    ap.add_argument("--host-key-sha256",help="a previously verified SSH server fingerprint")
    args=ap.parse_args()
    class VerifiedKey(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self,client,hostname,key):
            actual="SHA256:"+base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
            if not hmac.compare_digest(actual,args.host_key_sha256):
                raise paramiko.SSHException("Project SSH host fingerprint mismatch")
    def connect():
        client=paramiko.SSHClient();client.load_system_host_keys()
        if args.host_key_sha256:client.set_missing_host_key_policy(VerifiedKey())
        client.connect(args.server,username=args.user,password=os.environ.get("TRAJFIX_LOGIN_SECRET"),timeout=15)
        client.get_transport().set_keepalive(25)
        return client
    client=connect()
    try:run(client,connect,args.workers)
    finally:client.close()
