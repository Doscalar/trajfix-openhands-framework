"""Sequential isolated screening. The first officially failed case alone is eligible for repair."""
import collections
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[2]
sys.path.insert(0,str(ROOT/"scripts/openhands_teacher"))
from cli import check_identity,protocol
from function_scope import RULE
from replay_state import ISOLATION_PROFILE,require_isolated_trace
from rebench_v21.images import materialize
from task import ROOT,Task,REPAIR_RUNS,ROUNDS,read,save,exclusions,digest
import paper_repair as paper
from openai import APIStatusError

PREVIOUS=RUN/"isolated_study.py"
spec=importlib.util.spec_from_file_location("isolated_single_case",PREVIOUS)
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def counts(score,k):
    x=score.get(k)
    return [sum(v is True for v in x.values()),len(x)] if isinstance(x,dict) else None


def describe(t):
    score=t["score"]
    return {"passed":score["passed"],"steps":len(t["steps"]),"stop":t["stop"],
            "native_reward":score.get("native_reward"),"reason":score.get("reason"),
            "fail_to_pass":counts(score,"fail_to_pass"),"pass_to_pass":counts(score,"pass_to_pass"),
            "patch_sha256":score["patch_sha256"]}


def phase(stage,case,branch=None):
    save(RUN/"phase.json",{"stage":stage,"case":case,"branch":branch,"utc":time.time()})


def save_results(result):
    save(RUN/"summary.json",result)


def repair_result(task,base,b,num):
    rows=[]
    for row in b["rounds"]:
        lab=row["label"]; result=read(study.FOLDER/(lab+".json"))
        trace=result.get("trace"); scope=result.get("correction_scope")
        item={k:row.get(k) for k in ("round","error_step","status","stop","steps","scope_rejections")}
        item["functions"]=[] if not scope else [
            {"file":f["path"],"name":m["name"],"change":m["change"]}
            for f in scope["files"] for m in f["functions"]]
        item["scope_receipt"]=scope
        if trace:
            score=trace["score"]; require_isolated_trace(trace)
            if trace.get("public_notices"):raise ValueError("Unexpected public feedback")
            if hashlib.sha256(trace["patch"].encode("utf8","surrogateescape")).hexdigest()!=score["patch_sha256"]:
                raise ValueError("Patch digest differs from its native score")
            item.update(describe(trace))
            item["formally_recovered"]=result["status"]=="recovered" and trace["stop"] in ("finish","step_limit") and score["passed"]
            sub="terminal_worktree/official" if result["status"]=="rollout_format_exhausted" else "official"
            official=study.FOLDER/"rounds"/lab/sub/"outcome.json"
            assert read(official)==score
            item["official"]=str(official.relative_to(RUN))
        else:item["formally_recovered"]=False
        rows.append(item)
    return {"branch":num,"rounds":rows,"recovered":any(v["formally_recovered"] for v in rows)}


def main():
    os.umask(0o077)
    plan=read(RUN/"plan.json");frozen=ROOT/"data/swe_rebench_v21/draw400_v1/frozen/manifest.jsonl"
    assert sha(frozen)==plan["frozen_manifest_sha256"] and len(frozen.read_text().splitlines())==400
    assert sha(ROOT/plan["exclusions"])==plan["exclusions_sha256"]
    cfg={**protocol(),"algorithm":"TrajFix section 4.3, sequential cost-saving early stop",
        "selection_plan_sha256":sha(RUN/"plan.json"),"isolated_driver_sha256":sha(PREVIOUS),"run_driver_sha256":sha(Path(__file__)),
        "correction_scope_rule":RULE,"public_feedback":False,"extra_resampling":0,"finetuning":0,
        "max_search_cny":plan["max_search_cny"],"max_total_cny":plan["max_total_cny"]}
    if (cfg["actor_isolation"]!=ISOLATION_PROFILE or cfg["policy_and_diagnosis_and_correction"]!="deepseek-flash"
        or cfg["independent_auditor"]!="deepseek-flash" or REPAIR_RUNS!=2 or ROUNDS!=2):
        raise ValueError("Mismatched model, baseline or sandbox profile")
    with (RUN/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_identity(RUN/"protocol.json",cfg)
        paper.RolloutSession=study.MeasuredSession
        result={"state":"screening","search":[],"first_failure":None,"repairs":[],"finetuning":0,"extra_resamples":0}
        save_results(result)
        try:
            for pos,c in enumerate(plan["cases"],1):
                name=c["id"];folder=RUN/"cases"/name;folder.mkdir(exist_ok=True,parents=True)
                study.RUN=folder;study.FOLDER=folder
                task_file=ROOT/c["task"]
                phase("prepare",name)
                if sha(task_file)!=c["task_sha256"]:raise ValueError("Changed frozen task")
                materialize(c["image"],c["layout"])
                task=Task.load(task_file,exclusions(ROOT/plan["exclusions"]))
                if task.id!=name:raise ValueError("Incorrect selected task")
                check_identity(folder/"replay_input.json",{"task":c["task"],"identity":task.identity})
                phase("search",name)
                base=study.sample_original(task)
                require_isolated_trace(base)
                score=base["score"]
                if (base.get("public_notices") or score.get("task_digest")!=task.identity
                    or score.get("checkout_valid") is not True or
                    hashlib.sha256(base["patch"].encode("utf8","surrogateescape")).hexdigest()!=score["patch_sha256"]):
                    raise ValueError("An actual initial rollout and its native pinned score are required")
                if score.get("reason")=="private_test_patch_does_not_apply":
                    raise ValueError("Private test application must be checked before counting this case")
                searched={"position":pos,"id":name,"language":c["language"],"title":c["title"],**describe(base),
                          "official":str((folder/"initial/official/outcome.json").relative_to(RUN))}
                if not base["steps"]:
                    if base["stop"]!="format_limit" or score["passed"]:raise ValueError("Unexpected empty initial rollout")
                    searched["classification"]="zero_action_format_failure"
                    searched["repairable"]=False
                result["search"].append(searched);save_results(result)
                if score["passed"] or not base["steps"]:continue
                if base["stop"] in ("finish","step_limit"):paper.original_failure(task,base)
                result.update(state="repairing",first_failure=name);save_results(result)
                for b in range(1,REPAIR_RUNS+1):
                    phase("repair",name,b)
                    attempt=repair_result(task,base,study.one_branch(task,base,b),b)
                    result["repairs"].append(attempt);save_results(result)
                    if attempt["recovered"]:break
                result["state"]="repaired" if any(x["recovered"] for x in result["repairs"]) else "repair_attempts_complete"
                break
            else:result["state"]="screened_queue_without_failure"
        except APIStatusError as exc:
            if getattr(exc,"code",None)!="experiment_budget_stop" and "experiment_budget_stop" not in str(exc):
                raise
            result.update(state="budget_stop",budget_stop=read(RUN/"phase.json"))
        save_results(result);phase("complete",result["first_failure"])
        print(json.dumps({"state":result["state"],"cases":len(result["search"]),"failure":result["first_failure"],
                          "repair_branches":len(result["repairs"])}),flush=True)

if __name__=="__main__":main()
