"""Resume the paper method from a scored original base without new initial rolls or resampling controls."""
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path

from paper_models import PaperModels
from function_scope import RULE
from paper_repair import original_failure, round_once
from replay_contract import collection_inventory
from task import REPAIR_RUNS, ROOT, ROUNDS, Task, digest, exclusions, identifier, read, save, within


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def branch(task,base,n,folder):
    model=PaperModels()
    rows=[]
    current,previous=base,None
    for i in range(1,ROUNDS+1):
        label=f"repair{n}_round{i}"
        result_file=folder/(label+".json")
        work=folder/"rounds"/label
        if result_file.is_file():
            result=read(result_file)
        else:
            result=round_once(task,model,current,previous,label,work)
            save(result_file,result)
        if result["source"]!=current["id"]:
            raise ValueError("Round result does not belong to this branch")
        diag=result.get("diagnosis") or {}
        trace=result.get("trace",{});score=trace.get("score",{})
        accepted=result.get("accepted",{})
        calls=accepted.get("tool_calls",[])
        row={"round":i,"label":label,"source":current["id"],"error_step":diag.get("error_step"),
             "correction_tool":calls[0]["function"]["name"] if calls else None,
             "status":result["status"],"detail":result.get("detail"),
             "submitted_steps":len(trace["steps"]) if trace else None,"stop":trace.get("stop"),
             "audit_verdicts":[a["verdict"] for a in result["audit"]],"official_passed":score.get("passed"),
             "patch_sha256":score.get("patch_sha256"),"base_commit":score.get("observed_head"),
             "official_result":str((work/"official/outcome.json").relative_to(ROOT)) if score else None}
        row["correction_scope"]=result.get("correction_scope")
        row["scope_rejections"]=[{"attempt":a["scope"]["attempt"],"reason":a["scope"]["reason"],
                                 "files":a["scope"]["files"]} for a in result["audit"]
                                if "scope" in a and not a["scope"]["ok"]]
        for key in ("fail_to_pass","pass_to_pass"):
            group=score.get(key)
            if isinstance(group,dict):
                row[key]=[sum(v is True for v in group.values()),len(group)]
                row[key+"_failed"]=[name for name,passed in group.items() if not passed]
        rows.append(row)
        save(folder/f"branch{n}.json",{"branch":n,"rounds":rows})
        if result["status"]!="failed":
            break
        current,previous=trace,diag
    return {"branch":n,"rounds":rows,"success":any(row["official_passed"] is True for row in rows)}


def run(args,protocol,check_identity):
    task_path=within(ROOT,args.task)
    source_path=within(ROOT,args.source)
    task=Task.load(task_path,exclusions(within(ROOT,args.excluded_repos)))
    base=original_failure(task,read(source_path))
    if base["header"][1].get("content")!=task.public_prompt():
        raise ValueError("The original base header differs from the task as prepared")
    run_dir=within(ROOT,Path("results/openhands_teacher")/identifier(args.run))
    run_dir.mkdir(parents=True,exist_ok=True)
    case=run_dir/"cases"/task.id
    case.mkdir(parents=True,exist_ok=True)
    with (run_dir/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        settings={**protocol(),"method":"paper","initial_rollouts":0,"independent_resamples_per_initial_failure":0,
                  "source_file":str(source_path.relative_to(ROOT)),"source_sha256":sha(source_path),
                  "prompt_migration":base.get("prompt_migration"),
                  "task_file":str(task_path.relative_to(ROOT)),"task_file_sha256":sha(task_path),
                  "task_digest":task.identity,"original_steps":len(base["steps"]),"original_official_passed":False,
                  "fixed_error_step":None,"external_rollout_messages":False,"execution_feedback_to_corrector":False,
                  "correction_scope_rule":RULE,"scope_rejection_to_private_corrector_only":True,
                  "intermediate_official_grading":False}
        check_identity(run_dir/"protocol.json",settings)
        check_identity(case/"base.json",base)
        check_identity(case/"replay_input.json",{"task":settings["task_file"],"identity":task.identity})
        with concurrent.futures.ThreadPoolExecutor(max_workers=REPAIR_RUNS) as executor:
            futures=[executor.submit(branch,task,base,n,case) for n in range(1,REPAIR_RUNS+1)]
            branches=[f.result() for f in futures]
        groups={k:[] for k in ("Solved","Recovered","Unrepaired","Resampled")}
        for b in branches:
            if b["success"]:
                groups["Recovered"].append(b["rounds"][-1]["label"])
                groups["Unrepaired"].append("base")
        inventory=collection_inventory(case)
        save(case/"replay_inventory.json",inventory)
        save(case/"sets.json",{"id":task.id,"method":"paper","sets":groups,"replay_inventory_sha256":digest(inventory)})
        summary={"method":"paper","task":task.id,"source_sha256":settings["source_sha256"],
                 "teacher":settings["policy_and_diagnosis_and_correction"],"auditor":settings["independent_auditor"],
                 "branches":branches,"completed_branches":len(branches),"successful_branches":sum(b["success"] for b in branches),
                 "fine_tuning_runs":0,"extra_rollout_messages":0}
        save(run_dir/"summary.json",summary)
        return summary
