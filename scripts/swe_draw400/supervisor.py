"""Durable supervisor for fixed, paired controls. No teacher or model entry point is called."""
import collections
import concurrent.futures as cf
import fcntl
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from pathlib import Path
from catalog import DATA, DB, EVIDENCE, LANGS, ROOT, WORK, allocation, save
from rank import jsonlines, rank
from box import NATIVE_NETWORK_PROFILE

PYRAMID = ROOT / "scripts/swe_draw400"
NATIVE = ROOT / ".runtime/swe_rebench_v21"
CAP = int(os.environ.get('TRAJFIX_DRAW_CONTROL_WORKERS', '14'))
CHECKPOINT = "verdict.json"
REVIEW = re.compile(r"\b(?:CVE-\d{4}-\d+|GHSA-[a-z0-9-]+|remote code execution|privilege escalation|authentication bypass|arbitrary code execution|proof.of.concept exploit|exploit payload|ransomware|prototype pollution|directory traversal vulnerability|path traversal vulnerability|server.side request forgery|(?:SQL|command|template) injection vulnerability)\b",re.I)


def read(p):
    return json.loads(p.read_text()) if p.is_file() else None


def evidence(name):
    return EVIDENCE/"cases"/name


_scope_checked=set()

def register(row, idmap):
    case=evidence(row["id"])
    where=case/"input"
    case.mkdir(parents=True,exist_ok=True)
    if where.exists():
        if row["id"] not in _scope_checked:
            payload=read(where/"row.json")
            if REVIEW.search(payload["problem_statement"]) and not (where/"needs_review.json").exists():
                save(where/"needs_review.json",{"id":row["id"],"kind":"review_test_scope","title":payload["problem_statement"].splitlines()[0][:220]})
            _scope_checked.add(row["id"])
        return
    with sqlite3.connect(DB) as db:
        payload=json.loads(zlib.decompress(db.execute("select payload from rows where id=?",(row["id"],)).fetchone()[0]))
    if (payload["repo"].casefold(),payload["base_commit"],payload["image_name"])!=(row["repo"],row["base"],row["image"]):
        raise ValueError("Source/rank mismatch")
    with tempfile.TemporaryDirectory(dir=case) as tmp:
        tmpdir=Path(tmp)/"input";tmpdir.mkdir()
        save(tmpdir/"row.json",payload);save(tmpdir/"rank.json",row);save(tmpdir/"identity.json",idmap[row["repo"]])
        if REVIEW.search(payload["problem_statement"]):
            save(tmpdir/"needs_review.json",{"id":row["id"],"kind":"review_test_scope","title":payload["problem_statement"].splitlines()[0][:220]})
        tmpdir.rename(where)
        _scope_checked.add(row["id"])


def layout(row):
    return NATIVE/"incoming"/row["image"].split("@sha256:")[1]



def independently_dirty_pair(row):
    """This hints scheduling only. Never publish a verdict before all required paired checks finish."""
    if (evidence(row["id"])/CHECKPOINT).exists():
        return False
    for fp in evidence(row["id"]).glob("attempt-*/result.json"):
        result=read(fp) or {}
        if result.get("runtime_profile")!=NATIVE_NETWORK_PROFILE or result.get("stage")!="control_runner" or result.get("status")!="infra":
            continue
        if not any("timed out" in e for e in result.get("errors",{}).values()):continue
        receipt=read(fp.parent/"image_receipt.json") or {}
        if receipt.get("pinned_digest")!=row["image"].split("@")[-1]:continue
        native_paths=[]
        for kind in ("base","gold"):
            folder=fp.parent/kind;driver=folder/"driver.log"
            if not driver.is_file() or not (folder/"report.json").is_file():break
            msg=driver.read_text(errors="replace")
            prefix=f"V21_CHECKOUT declared={row['base']} actual={row['base']}\n"
            if prefix not in msg or "V21_TRACKED_CONTENT_MATCHES_HEAD" in msg or not re.search(r"(?m)^test_cmd exit code: [0-9]+$",msg):break
            names=set(re.findall(r"(?m)^ M (.+)$",msg))
            if not names:break
            native_paths.append(names)
        if len(native_paths)==2 and native_paths[0] & native_paths[1]:return True
    return False

def run_one(row,num,slot,disk=False):
    case=evidence(row["id"])
    cpus=sorted(os.sched_getaffinity(0));span=min(6,len(cpus));stride=max(1,len(cpus)//CAP)
    band=[cpus[(slot*stride+j)%len(cpus)] for j in range(span)]
    l=layout(row)
    size=sum(p.stat().st_size for p in (l/"blobs/sha256").glob("*"))
    limit=max(10,min(74,(size*7)//(2**30)+8))
    with tempfile.TemporaryDirectory(dir=WORK/"scratch") as tmp, (case/f"worker-{num:02d}.log").open("wb") as out:
        cmd=["nice","-n","7","taskset","-c",",".join(map(str,band)),"unshare","-Urnm","--fork","--kill-child",
             "bash",str(PYRAMID/"private_grade.sh"),row["id"],"disk" if disk else f"{limit}G",str(num),tmp]
        env={"PATH":"/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin","LANG":"C.UTF-8"}
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=2*2500+2400)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(proc.pid,signal.SIGKILL);rc=proc.wait()
    res=read(case/f"attempt-{num:02d}/result.json")
    if res is None:
        ordinal=1+sum((read(p) or {}).get("runtime_profile")==NATIVE_NETWORK_PROFILE for p in case.glob("attempt-*/result.json"))
        res={"id":row["id"],"lang":row["lang"],"attempt":num,"runtime_profile":NATIVE_NETWORK_PROFILE,"profile_attempt":ordinal,"status":"infra","stage":"worker",
             "errors":{"worker":f"Worker exited {rc} without an attested result"}}
        save(case/f"attempt-{num:02d}/result.json",res)
    return res


def process(row,num,res):
    case=evidence(row["id"]);status=res["status"]
    if res.get("runtime_profile")!=NATIVE_NETWORK_PROFILE:return
    ordinal=res.get("profile_attempt",num)
    statusrec={"id":row["id"],"lang":row["lang"],"source_attempt":num,"runtime_profile":NATIVE_NETWORK_PROFILE,"status":status,
               "reasons":res.get("reasons",[]),"ended":time.time()}
    if status=="accepted":
        # An infrastructure retry may recover. A contradictory measured control is flagged as unstable.
        earlier=[read(p) for p in sorted(case.glob("attempt-*/result.json")) if p.parent.name!=f"attempt-{num:02d}"]
        if any(o and o.get("runtime_profile")==NATIVE_NETWORK_PROFILE and o.get("status")=="control_failed" for o in earlier):
            statusrec.update(status="control_failed",reasons=["unstable_paired_controls"])
        save(case/CHECKPOINT,statusrec)
    elif status=="control_failed":
        ambiguous=any("missing" in r or "not_all" in r or "apply" in r for r in res.get("reasons",[]))
        if ordinal==1 and ambiguous and not res.get('confirmation_completed'):
            save(case/"retry.json",{"after":time.time()+3,"disk":False,"reason":"repeat incomplete or unsuccessful controls"})
        else:
            save(case/CHECKPOINT,statusrec)
    else:
        log=(case/f"worker-{num:02d}.log").read_bytes()[-9000:].decode(errors="replace") if (case/f"worker-{num:02d}.log").exists() else ""
        err=" ".join(res.get("errors",{}).values())+" "+log
        space=any(x in err.lower() for x in ("no space left","enospc","bus error","disk quota"))
        if ordinal<2 or (space and ordinal<3):
            save(case/"retry.json",{"after":time.time()+5,"disk":space,"reason":"repeat infrastructure control"})
        else:
            save(case/"infra_review.json",{"id":row["id"],"stage":res.get("stage"),"errors":res.get("errors",{}),
                                           "worker_log":str((case/f"worker-{num:02d}.log").relative_to(ROOT))})


def main():
    WORK.mkdir(parents=True,exist_ok=True);(WORK/"scratch").mkdir(exist_ok=True)
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    guard=(WORK/"supervisor.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(WORK/"supervisor.json",{"pid":os.getpid(),"started":time.time()})
    running={};last_rank=0;rankstate={};orders={};idmap={};last_msg=0;last_cpu=None
    adopted={a["id"]:a for a in (read(WORK/"adopt.json") or [])}
    def handle(row,num,res):
        process(row,num,res)
        save(evidence(row["id"])/"handled.json",{"attempt":num,"status":res["status"]})
    with cf.ThreadPoolExecutor(max_workers=CAP) as pool:
        while True:
            now=time.time()
            for name,item in list(adopted.items()):
                case=evidence(name)
                res=read(case/f"attempt-{item['attempt']:02d}/result.json")
                if res is None:
                    try:alive=name.encode()+b"\0" in Path(f"/proc/{item['pid']}/cmdline").read_bytes()
                    except OSError:alive=False
                    if alive:continue
                    res={"id":name,"lang":item["lang"],"attempt":item["attempt"],"runtime_profile":NATIVE_NETWORK_PROFILE,"status":"infra","stage":"worker",
                         "errors":{"worker":"Adopted process ended before persisting a control report"}}
                    save(case/f"attempt-{item['attempt']:02d}/result.json",res)
                handle(read(case/"input/rank.json"),item["attempt"],res)
                del adopted[name];save(WORK/"adopt.json",list(adopted.values()))
            for future,(row,num,slot) in list(running.items()):
                if future.done():
                    del running[future]
                    handle(row,num,future.result())
            if not rankstate or (not rankstate["all_repositories_resolved"] and now-last_rank>38):
                rankstate=rank();last_rank=now
                idmap={i["requested"]:i for i in jsonlines(DATA/"inputs/identities.jsonl",True)}
                orders={k:list(jsonlines(EVIDENCE/"ranking"/(k+".jsonl"))) for k in LANGS
                        if rankstate["missing_by_language"].get(k,1)==0}
            default=allocation()["quotas"]
            # Bounds for recalculation apply only to a fully ranked, demonstrably exhausted stratum.
            capacity={k:400 for k in LANGS}
            for k,rows in orders.items():
                if len(rows)<400:
                    capacity[k]=sum(not ((r:=read(evidence(x["id"])/CHECKPOINT)) and r["status"]!="accepted") for x in rows)
            q=allocation(capacity)["quotas"]
            stats={};wanted=[];finals={};decisions={}
            for k in LANGS:
                used=[];selected=[];waiting=[];failed=[]
                for row in orders.get(k,[]):
                    if len(selected)+len(waiting)>=q[k]:break
                    verdict=read(evidence(row["id"])/CHECKPOINT)
                    used.append(row)
                    if verdict:
                        if verdict["status"]=="accepted":selected.append(row)
                        else:failed.append(row)
                    else:
                        register(row,idmap)
                        waiting.append(row);wanted.append(row)
                finals[k]=selected;decisions[k]=used
                stats[k]={"quota":q[k],"accepted":len(selected),"in_scope":len(used),"rejected":len(failed),
                          "pending":len(waiting),"rank_complete":k in orders}
            # The admission pass above always uses the original prefix. Bring forward only the next
            # same-language checks when both completed control sandboxes independently showed the
            # same dirty tracked path in the pinned input, but the required timeout retry is still running.
            advanced=[]
            for lang,ordered in orders.items():
                if not wanted:break
                blocked=[r for r in wanted if r["lang"]==lang and (evidence(r["id"])/"retry.json").is_file()
                         and independently_dirty_pair(r)]
                if not blocked:continue
                slots_to_cover=len(blocked)
                for rr in ordered[len(decisions[lang]):]:
                    vr=read(evidence(rr["id"])/CHECKPOINT)
                    if vr and vr["status"]!="accepted":continue
                    if not vr:
                        register(rr,idmap)
                        advanced.append(rr)
                        note=evidence(rr["id"])/"ranked_reserve_precheck.json"
                        if not note.exists():
                            save(note,{"id":rr["id"],"lang":lang,"rank_sha256":rr["rank"],"blocking_cases":[x["id"] for x in blocked],
                                       "decision":"execution only; frozen membership still follows the full original rank prefix"})
                    slots_to_cover-=1
                    if not slots_to_cover:break
            wanted.extend(advanced)
            # Sort deterministically for work distribution only; acceptance always follows the frozen per-language ranks.
            wanted.sort(key=lambda r:(0 if r["lang"] in ("c","cpp") else 1, r["position"]/max(1,q[r["lang"]]),LANGS.index(r["lang"])))
            net=[];ready=[];attention=[]
            for row in wanted:
                case=evidence(row["id"])
                if (case/"input/needs_review.json").exists() and not (case/"scope_allowed.json").exists():
                    attention.append({"id":row["id"],"reason":"task_scope_review"});continue
                if (case/"infra_review.json").exists():
                    attention.append({"id":row["id"],"reason":"infrastructure_review"});continue
                if not (layout(row)/"index.json").is_file():
                    net.append({"id":row["id"],"lang":row["lang"],"image":row["image"],"position":row["position"]})
                else:ready.append(row)
            inflight={v[0]["id"] for v in running.values()}|set(adopted);slots=set(range(CAP))-{v[2] for v in running.values()}
            slots=set(sorted(slots)[len(adopted):]);drain=(WORK/"drain").exists()
            mem={k:int(v.strip().split()[0]) for k,v in (line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines()) if k=="MemAvailable"}
            cpu=list(map(int,Path("/proc/stat").open().readline().split()[1:9]))
            idle_share=1.0 if last_cpu is None else (cpu[3]-last_cpu[3])/max(1,sum(cpu)-sum(last_cpu))
            last_cpu=cpu
            # Load average includes queued threads and is not CPU utilisation on this host.
            if drain or mem.get("MemAvailable",0)<58*2**20:slots.clear()
            elif idle_share<.075 and len(running)+len(adopted)>=5:slots.clear()
            else:slots=set(sorted(slots)[:4])
            for row in ready:
                if not slots:break
                if row["id"] in inflight:continue
                case=evidence(row["id"]);retry=read(case/"retry.json") or {}
                if now<retry.get("after",0):continue
                present=[int(p.name.split("-")[1]) for p in case.glob("attempt-*") if p.is_dir()]
                n=max(present+[0])+1;slot=min(slots);slots.remove(slot)
                future=pool.submit(run_one,row,n,slot,retry.get("disk",False));running[future]=(row,n,slot)
            # All connected-side helpers share one upstream cooldown; retries never affect the task ranks.
            packets=[]
            for name in ("transfer_status.json","extra_transfers.json","far_transfers.json"):
                fp=WORK/name
                v=read(fp)
                if v and v.get("updated"):
                    packets.append((v,fp.stat().st_mtime))
            offset=max((v["updated"]-mtime for v,mtime in packets),default=0.0)
            client_now=now+offset
            gate=max((float(v.get("blocked_until",0)) for v,_ in packets),default=0.0)
            policy=read(WORK/"registry_policy.json") or {}
            gate=max(gate,float(policy.get("pause_until_utc",0)))
            if gate>0 and client_now<gate+6:
                publish_net=[]
            else:
                cap=int(policy.get("simultaneous",17))
                if gate and client_now-gate < 180:cap=min(cap,1)
                elif gate and client_now-gate < 450:cap=min(cap,3)
                usable=[]
                for nr in net:
                    stamp=nr["image"].split("@sha256:")[1]
                    prior=read(WORK/"transfers"/(stamp+".json")) or {}
                    if prior.get("state") in ("rate_limited","transfer_retry") and client_now<prior.get("retry_after",0):
                        continue
                    usable.append(nr)
                    if len(usable)>=cap:break
                publish_net=usable
            save(WORK/"transfer_queue.json",{"updated":now,"tasks":publish_net,"full_demand":len(net),"upstream_cooldown":gate})
            state={"utc_epoch":now,"phase":"validation","source_repos_resolved":rankstate["identity_rows"],"ranks_complete":rankstate["all_repositories_resolved"],
                   "by_language":stats,"execution_only_reserves":[r["id"] for r in advanced],"accepted":sum(len(v) for v in finals.values()),"queued_images":len(net),
                   "running":[v[0]["id"] for v in running.values()]+list(adopted),"attention":attention,"free_gib":int(shutil.disk_usage(ROOT).free/2**30)}
            save(EVIDENCE/"progress.json",state)
            if now-last_msg>60:print(json.dumps({k:v for k,v in state.items() if k not in ("by_language","attention","running")}),flush=True);last_msg=now
            if drain and not running and not adopted:
                print("drained",flush=True)
                break
            if state["accepted"]==400 and rankstate["all_repositories_resolved"] and not running and not adopted:
                from freeze import publish
                publish(q,orders,finals,decisions)
                save(WORK/"transfer_queue.json",{"updated":time.time(),"tasks":[],"complete":True})
                break
            time.sleep(5)


if __name__=="__main__":
    main()
