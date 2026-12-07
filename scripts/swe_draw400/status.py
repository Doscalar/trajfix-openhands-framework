"""Read-only audit of the current sampling pass."""
import collections
import json
import time
from pathlib import Path
from catalog import DATA, EVIDENCE, ROOT, WORK


def status():
    current=json.loads((EVIDENCE/"progress.json").read_text())
    cases=list((EVIDENCE/"cases").glob("*/verdict.json"))
    counts=collections.Counter();failures=collections.Counter()
    for p in cases:
        rec=json.loads(p.read_text());counts[rec["status"]]+=1
        if rec["status"]!="accepted":failures["|".join(rec.get("reasons",[]))]+=1
    net=collections.Counter();bytes_total=0
    for f in (WORK/"transfers").glob("*.json"):
        a=json.loads(f.read_text());net[a["state"]]+=1
    dirs=ROOT/".runtime/swe_rebench_v21/blobs/sha256"
    for p in dirs.iterdir():
        try:bytes_total+=p.stat().st_size
        except FileNotFoundError:pass
    phases=collections.Counter()
    for name in current["running"]:
        live=EVIDENCE/"cases"/name/"live.json"
        if live.is_file():phases[json.loads(live.read_text())["phase"]]+=1
    return {"as_of":time.strftime("%H:%M:%S",time.gmtime()),"accepted":current["accepted"],
            "languages":{k:v["accepted"] for k,v in current["by_language"].items()},
            "rejected":sum(counts.values())-counts["accepted"],"reasons":dict(failures),"ranks_complete":current["ranks_complete"],
            "identity_rows":current["source_repos_resolved"],"transfer_states":dict(net),"pending_images":current["queued_images"],
            "image_cache_GiB":round(bytes_total/2**30,1),"running":len(current["running"]),"phase":dict(phases),
            "attention":current["attention"],"free_GiB":current["free_gib"],"state_age_s":round(time.time()-current["utc_epoch"])}


if __name__=="__main__":
    print(json.dumps(status(),separators=(",",":")))
