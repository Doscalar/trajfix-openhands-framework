"""Both native controls on one ranked external task; never constructs a teacher."""
import collections
import hashlib
import json
import os
import sqlite3
import sys
import time
import traceback
import zlib
from pathlib import Path
from catalog import DATA, DB, EVIDENCE, ROOT, WORK, save
from rebench_v21.profile import prepare
from rebench_v21.pool import check_repo
from task import Task, digest, identifier
from verify import grade
from box import NATIVE_NETWORK_PROFILE


def note(path, **fields):
    save(path, {"unix":time.time(),**fields})


def stats(task, outcome):
    stat={}
    for k,names in (("f2p",task.f2p),("p2p",task.p2p)):
        stat[k]=dict(collections.Counter(outcome.get("tests",{}).get(n,{}).get("status","MISSING") for n in names))
        stat[k+"_total"]=len(names)
    return {**stat,"passed":outcome["passed"],"reward":outcome.get("native_reward"),"reason":outcome.get("reason"),
            "checkout_valid":outcome.get("checkout_valid",True),"observed_head":outcome.get("observed_head"),
            "test_command_exit":outcome.get("test_command_exit"),"patch_sha256":outcome.get("patch_sha256")}


def reject_reasons(a,b):
    why=[]
    if not (a["checkout_valid"] and b["checkout_valid"]):why.append("image_checkout_not_clean_at_declared_base")
    if a["passed"]:why.append("empty_patch_resolved")
    if a["f2p"].get("FAILED",0)!=a["f2p_total"]:
        if a["f2p"].get("PASSED",0):why.append("empty_target_already_passes")
        if a["f2p"].get("MISSING",0) or a["f2p"].get("SKIPPED",0) or a["f2p"].get("ERROR",0):
            why.append("empty_target_missing_skipped_or_error")
    if a["p2p"].get("PASSED",0)!=a["p2p_total"]:why.append("empty_regressions_not_all_passing")
    if b["reason"]:why.append("reference_"+b["reason"])
    if not b["passed"] or b["f2p"].get("PASSED",0)!=b["f2p_total"] or b["p2p"].get("PASSED",0)!=b["p2p_total"]:
        why.append("reference_not_all_passing")
    return why


def run(name,attempt):
    start=time.time()
    case=EVIDENCE/"cases"/identifier(name)
    at=case/f"attempt-{attempt:02d}"
    at.mkdir(parents=True,exist_ok=False)
    prior=[json.loads(p.read_text()) for p in case.glob("attempt-*/result.json")]
    ordinal=1+sum(r.get("runtime_profile")==NATIVE_NETWORK_PROFILE for r in prior)
    save(at/"method.json",{"runtime_profile":NATIVE_NETWORK_PROFILE,"profile_attempt":ordinal})
    incoming=case/"input"
    item=json.loads((incoming/"rank.json").read_text())
    row=json.loads((incoming/"row.json").read_text())
    ident=json.loads((incoming/"identity.json").read_text())
    check_repo(row["repo"],ident)
    stamp=item["image"].split("@sha256:")[1]
    layout=ROOT/".runtime/swe_rebench_v21/incoming"/stamp
    taskfile=incoming/"task.json"
    stage="image"
    summary={}
    try:
        note(case/"live.json",phase="unpacking_pinned_image",attempt=attempt)
        prepare(incoming/"row.json",incoming/"identity.json",layout,taskfile)
        task=Task.load(taskfile,set())
        save(at/"image_receipt.json",task.image_config)
        ready=time.time()
        # Even when the negative control fails its admission condition, run the reference control.
        def measure(folder,label):
            pair={}
            for mode,patch in (("base",""),("gold",task.gold)):
                note(case/"live.json",phase=label+mode,attempt=attempt)
                try:
                    outcome=grade(task,patch,output=folder/mode,inspect_unqualified=True)
                    pair[mode]=stats(task,outcome)
                except Exception as e:
                    pair[mode]={"error_type":type(e).__name__,"error":str(e)[-1800:]}
            return pair
        summary=measure(at,"")
        errors={k:x["error"] for k,x in summary.items() if "error" in x}
        if errors:
            result={"status":"infra","stage":"control_runner","errors":errors}
        else:
            reasons=reject_reasons(summary["base"],summary["gold"])
            result={"status":"control_failed" if reasons else "accepted","reasons":reasons}
            uncertain=any("missing" in r or "not_all" in r or "apply" in r for r in reasons)
            if reasons and uncertain and ordinal==1:
                # Repeat in new overlays while the verified immutable lower image is still mounted.
                # This is the same pair of controls, without a second redundant decompression.
                confirmed=measure(at/"confirmation","confirm_")
                result["confirmation"]=confirmed
                errors={k:x["error"] for k,x in confirmed.items() if "error" in x}
                if errors:
                    result.update(status="infra",stage="control_runner",errors=errors)
                else:
                    second=reject_reasons(confirmed["base"],confirmed["gold"])
                    result["confirmation_completed"]=True
                    if reasons!=second:
                        result["reasons"]=list(dict.fromkeys([*reasons,*second,"unstable_paired_controls"]))
        result.update(controls=summary,task_digest=task.identity,row_sha256=task.v21["row_sha256"],
                      image_digest=task.image_config["pinned_digest"],unpack_s=round(ready-start,2))
    except Exception as e:
        result={"status":"infra","stage":stage,"errors":{stage:type(e).__name__+": "+str(e)[-2000:]}}
        (at/"error.txt").write_text(traceback.format_exc())
    result.update(id=name,lang=item["lang"],attempt=attempt,runtime_profile=NATIVE_NETWORK_PROFILE,profile_attempt=ordinal,started=start,ended=time.time(),rank_sha256=item["rank"])
    save(at/"result.json",result)
    note(case/"live.json",phase=result["status"],attempt=attempt)
    print(json.dumps({"id":name,"status":result["status"],"stage":result.get("stage"),"reasons":result.get("reasons")}),flush=True)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
