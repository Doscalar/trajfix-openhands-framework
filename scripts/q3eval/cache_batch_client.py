"""Transfer digest-pinned batches via one public registry quota, reusing the project's OCI store."""
import concurrent.futures as cf
import json
import shlex
import threading
import time

import requests

ROOT = "/data0/luyz/TRAJFIX"
WORK = ROOT + "/.runtime/qwen3_downstream_v1/bulk-cache-v1"


def run(control, connect, workers=8):
    sf = control.open_sftp()
    def module(name):
        with sf.open(ROOT + "/" + name, "rb") as f:
            data = f.read()
        ns = {"__name__": "public_image_cache"}
        exec(compile(data, name, "exec"), ns)
        return ns
    catalog = module("scripts/q3eval/cache_catalog_client.py")
    relay = module("scripts/openhands_teacher/rebench_v21/relay_image.py")
    limits = module("scripts/swe_draw400/quota_client.py")
    stream = module("scripts/swe_draw400/blob_ranges_client.py")
    load, store = catalog["load"], catalog["store"]
    target = load(sf, WORK + "/targets.json")
    previous = load(sf, WORK + "/transfer_state.json", {})
    if previous and previous["target_sha256"] != target["sha256"]:
        raise ValueError("Source task list changed")
    retry = previous.get("retry", {})
    budget = limits["Budget"](previous.get("probe_at", 0))
    local = threading.local()
    def gate_blobs():
        remaining, until, detail = budget.state()
        if detail.get("status") == 429 and time.time() < until:
            raise limits["AllowanceWait"]("Waiting for official registry cooldown")
    ranged = stream["RangeTransfer"](workers=24, gate=gate_blobs)
    def call(ssh, args):
        cmd = "cd " + ROOT + " && " + shlex.join(["python3", "-B", "scripts/q3eval/cache_server.py", *args])
        _, output, error = ssh.exec_command(cmd, timeout=3600)
        data = output.read()
        extra = error.read()
        if output.channel.recv_exit_status():
            raise RuntimeError(extra.decode(errors="replace")[-450:])
        return json.loads(data)
    def stage(meta):
        ssh = getattr(local, "ssh", None)
        if ssh is None or ssh.get_transport() is None or not ssh.get_transport().is_active():
            ssh = local.ssh = connect()
        # A previous process can have completed the blob transfer before signing its receipt.
        with ssh.open_sftp() as fs:
            existing = load(fs, ROOT+"/.runtime/swe_rebench_v21/incoming/"+meta["digest"][7:]+"/index.json", {})
        if not existing:
            relay["stage"](ssh, meta["image"]+"@"+meta["digest"], before_manifest=budget.reserve,
                          on_response=budget.record, range_transport=ranged)
        return call(ssh, ["accept", meta["suite"], meta["id"]])
    def head(meta):
        repo = meta["image"].removeprefix("docker.io/").split(":")[0]
        with requests.Session() as session:
            with session.get("https://auth.docker.io/token", params={"service":"registry.docker.io","scope":"repository:"+repo+":pull"},
                             timeout=(12,25)) as tok:
                if tok.status_code == 429:
                    budget.record("HEAD", tok)
                    return
                tok.raise_for_status()
                token = tok.json()["token"]
            with session.head("https://registry-1.docker.io/v2/"+repo+"/manifests/"+meta["digest"],
                              headers={"Authorization":"Bearer "+token,"Accept":relay["ACCEPT"]}, timeout=(15,35)) as response:
                if response.status_code not in (200,429):
                    response.raise_for_status()
                budget.record("HEAD", response)
    rows = {x["suite"]+"/"+x["id"]:x for x in target["tasks"]}
    by = {s:[k for k,x in rows.items() if x["suite"]==s] for s in ("multilingual","pro")}
    order = [k for i in range(max(map(len,by.values()))) for seq in by.values() for k in seq[i:i+1]]
    done = set()
    for suite in by:
        p = WORK+"/receipts/"+suite
        try:
            done.update(suite+"/"+n[:-5] for n in sf.listdir(p) if n.endswith(".json"))
        except FileNotFoundError:
            pass
    active = {}
    discovery = {}
    last_inventory = last_snapshot = 0
    last_capacity = previous.get("capacity_checked",0)
    cap = previous.get("capacity",{})
    last_head_error = ""
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while len(done) < len(rows):
                now = time.time()
                if now-last_inventory>=18 or not discovery:
                    inv = load(sf, WORK+"/inventory.json", {})
                    discovery = inv.get("rows",{})
                    last_inventory = now
                for f,key in list(active.items()):
                    if not f.done():
                        continue
                    del active[f]
                    try:
                        f.result()
                        done.add(key)
                        retry.pop(key,None)
                    except Exception as exc:
                        resp=getattr(exc,"response",None)
                        status=getattr(resp,"status_code",None)
                        count=retry.get(key,{}).get("attempts",0)+1
                        if isinstance(exc,limits["AllowanceWait"]) or status==429:
                            delay=max(10,budget.state()[1]-now)
                        else:
                            delay=min(480,8*2**min(count,6))
                        info = (str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__)
                        retry[key]={"attempts":count,"after":now+delay,"status":status,"message":info[:450]}
                if discovery and (now - last_capacity > 240 or not cap):
                    cap = call(control, ["capacity","--link"])
                    last_capacity=now
                free = int(sf.statvfs(ROOT).f_bavail * sf.statvfs(ROOT).f_frsize) if hasattr(sf, "statvfs") else cap.get("free_bytes",0)
                if discovery and budget.state()[0]<=0 and now>=budget.state()[1]:
                    try:
                        head(next(iter(discovery.values())))
                        last_head_error=""
                    except requests.RequestException as exc:
                        with budget.lock:
                            budget.probe_at=now+90
                        last_head_error=type(exc).__name__
                avail,until,observed=budget.state()
                # A bounded window of transfers leaves room for final assembly. This is compressed storage only.
                if discovery and free > 6*2**30:
                    busy=set(active.values())
                    for key in order:
                        if len(active)>=workers or not avail:
                            break
                        if key in done or key in busy or key not in discovery or retry.get(key,{}).get("after",0)>now:
                            continue
                        active[pool.submit(stage,discovery[key])]=key
                if now-last_snapshot>=8 or len(done)==len(rows):
                    counts={s:sum(k.startswith(s+"/") for k in done) for s in by}
                    state={"target_sha256":target["sha256"],"retry":retry,"capacity":cap,"capacity_checked":last_capacity,
                           "probe_at":until,"updated":now}
                    store(sf,WORK+"/transfer_state.json",state)
                    status={"updated":now,"workers":workers,"ready":counts,"inflight":len(active),"catalog":len(discovery),
                            "quota_remaining":avail,"next_quota_probe":until,"registry":observed,"head_error":last_head_error,
                            "retry_count":len(retry),"free_bytes":free,"jobs":list(active.values()),
                            "next_batch":min((j//24+1 for j,k in enumerate(order) if k not in done), default=None)}
                    store(sf,WORK+"/transfer_status.json",status)
                    last_snapshot=now
                if len(done)<len(rows):
                    time.sleep(1.0)
        finally:
            ranged.close()
            sf.close()
