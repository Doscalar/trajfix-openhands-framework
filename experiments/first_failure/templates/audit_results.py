"""Audit the recorded calls, isolated source, scoped corrections, final patches and official results offline."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[2]
sys.path.insert(0,str(ROOT/"scripts/openhands_teacher"))
from verified_public_wire import verify_requests
from box import fresh_box
from function_scope import RULE
from paper_models import PaperModels
from paper_repair import select_step,original_failure,PrefixMismatch
from replay_state import require_isolated_trace,ISOLATION_PROFILE
from task import ROOT as PROJECT,Task,digest,read,save,exclusions

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Replies(PaperModels):
    def __init__(self,work):
        self.flash=self.pro="deepseek-flash"
        self.folder=work/"private/requests"
        self.count=Counter()
        self.ids=set();self.files=set();self.usage=Counter();self.roles=Counter()

    def complete(self,role,history,tools=None):
        if role=="rollout":
            assert sum(m["role"]=="user" for m in history)==1 and sum(m["role"]=="system" for m in history)==1
        n=sum(len(m.get("tool_calls") or []) for m in history if m["role"]=="assistant")
        self.count[role,n]+=1
        leaf=f"{role}_{n:03}_{self.count[role,n]:02}.json"
        raw=read(self.folder/leaf)
        assert raw["role"]==role and raw["requested"]==raw["model"]==self.flash
        assert raw["input_sha256"]==digest([self.flash,role,history,tools,1.0,.95,32768]),leaf
        assert raw["response_id"] and raw["response_id"] not in self.ids
        self.ids.add(raw["response_id"]);self.files.add(leaf);self.roles[role]+=1
        for k in ("prompt_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens"):
            self.usage[k]+=raw["usage"].get(k,0)
        return raw["output"]

    def end(self,global_ids,usage,roles):
        assert self.files=={p.name for p in self.folder.glob("*.json")}
        assert not self.ids.intersection(global_ids)
        global_ids.update(self.ids);usage.update(self.usage);roles.update(self.roles)


def grade_receipt(task,trace,official,candidate):
    score=read(official/"outcome.json")
    assert score["task_digest"]==task.identity and score["image"]==task.v21["image_name"] and score["observed_head"]==task.head
    assert score["checkout_valid"] and score["patch_sha256"]==sha(candidate)==hashlib.sha256(trace["patch"].encode("utf8","surrogateescape")).hexdigest()
    record={"official":str((official/"outcome.json").relative_to(RUN)),"patch_sha256":score["patch_sha256"],
            "passed":score["passed"],"steps":len(trace["steps"]),"stop":trace["stop"]}
    if (official/"report.json").is_file():
        report=read(official/"report.json")
        assert report["resolved"]==score["passed"] and int(report["resolved"])==score["native_reward"]
        for k,ids in (("fail_to_pass",task.f2p),("pass_to_pass",task.p2p)):
            assert set(score[k])==set(ids) and score[k]==report[k]
            record[k]=[sum(b is True for b in score[k].values()),len(ids)]
        record["not_passing"]={n:v.get("status") for n,v in score["tests"].items() if v.get("status")!="PASSED"}
    elif score["passed"] or not score.get("reason"):
        raise ValueError("Missing official test report")
    else:record["reason"]=score["reason"]
    return record


def measured_scope(task,source,work,proposal,n,attempt):
    d=work/"private/scope"/f"attempt_{attempt:02}";p=read(d/"receipt.json")
    assert p["rule"]==RULE and p["step"]==n and p["attempt"]==attempt and p["proposal_sha256"]==digest(proposal)
    for name,val in p["patches_sha256"].items():assert sha(d/name)==val
    def at(key):return {"tree":p[key+"_tree"],"patch":(d/(key+".patch")).read_bytes().decode("utf8","surrogateescape")}
    with fresh_box(task,"verify") as evaluator: offline=evaluator.call("correction_scope",before=at("before"),after=at("after"))
    assert offline.pop("step_patch").encode("utf8","surrogateescape")==(d/"change.patch").read_bytes()
    assert all(p[k]==v for k,v in offline.items())
    if p["ok"]:assert p["file_count"]<=1 and p["function_count"]<=1
    if n>1:assert p["before_tree"]==source["steps"][n-2]["tree"]
    return p


def main():
    assert PROJECT==ROOT
    proto=read(RUN/"protocol.json");plan=read(RUN/"plan.json");summary=read(RUN/"summary.json")
    assert proto["selection_plan_sha256"]==sha(RUN/"plan.json") and proto["actor_isolation"]==ISOLATION_PROFILE
    assert sha(ROOT/"data/swe_rebench_v21/draw400_v1/frozen/manifest.jsonl")==plan["frozen_manifest_sha256"]
    assert sha(ROOT/plan["exclusions"])==plan["exclusions_sha256"]
    assert not proto["public_feedback"] and proto["finetuning"]==proto["extra_resampling"]==0
    assert proto["run_driver_sha256"]==sha(RUN/"run_budgeted.py")
    assert proto["isolated_driver_sha256"]==sha(RUN/"isolated_study.py")
    frozen_dir=ROOT/"data/swe_rebench_v21/draw400_v1/frozen"
    frozen_rows={r["instance_id"]:r for r in map(json.loads,(frozen_dir/"manifest.jsonl").read_text().splitlines())}
    assert len(frozen_rows)==400
    candidates=plan["cases"]
    assert len({c["id"] for c in candidates})==len(candidates)
    for c in candidates:
        original=frozen_rows[c["id"]]
        assert c["image"]==original["image_name"] and c["task_sha256"]==original["task_file_sha256"]
        assert ROOT/c["task"]==frozen_dir/original["task_file"]
        assert original["base"]["reward"]==0 and original["gold"]["reward"]==1
    global_ids=set();usage=Counter();roles=Counter();initials=[];repairs=[]
    rows=summary["search"];assert rows and len(rows)<=len(candidates)
    assert [v["id"] for v in rows]==[c["id"] for c in candidates[:len(rows)]]
    assert not set(v["id"] for v in rows).intersection(plan["prior_case_ids_excluded"])
    actual_cases={p.name for p in (RUN/"cases").iterdir() if p.is_dir()};assert actual_cases=={v["id"] for v in rows}
    for j,(rec,info) in enumerate(zip(rows,candidates)):
        task_path=ROOT/info["task"];assert sha(task_path)==info["task_sha256"]
        task=Task.load(task_path,exclusions(ROOT/plan["exclusions"]));case=RUN/"cases"/task.id;work=case/"initial"
        assert task.id==rec["id"]
        base=read(case/"base.json");trace=read(work/"trajectory.json");start=read(work/"start.json")
        assert not start["trace"]["steps"] and start["trace"]["patch"]=="" and base["header"]==start["trace"]["header"]
        assert base["header"][-1]["content"]==task.public_prompt() and not base.get("public_notices")
        assert {k:v for k,v in base.items() if k!="score"}==trace and read(work/"official/outcome.json")==base["score"]
        require_isolated_trace(base)
        replay=Replies(work);assert verify_requests(task,trace,0,work,replay)==len(trace["steps"]);replay.end(global_ids,usage,roles)
        outcome=grade_receipt(task,trace,work/"official",work/"candidate.patch")
        assert outcome["passed"]==rec["passed"] and outcome["steps"]==rec["steps"]
        initials.append(dict(id=task.id,**outcome))
        if not trace["steps"]:
            assert not rec["passed"] and trace["stop"]=="format_limit" and rec["classification"]=="zero_action_format_failure"
            assert not (case/"rounds").exists()
            initials[-1]["classification"]="zero_action_format_failure"
            continue
        if base["score"]["passed"]:
            assert not (case/"rounds").exists()
            continue
        assert j==len(rows)-1 and summary["first_failure"]==task.id
        if base["stop"] in ("finish","step_limit"):original_failure(task,base)
        for idx,b in enumerate(summary["repairs"],1):
            assert b["branch"]==idx and idx<=2
            prev=None;current=base;round_rows=[]
            parent_status={i:read(work/"actions"/f"{i:04}.json")["tool_status"] for i in range(1,len(base["steps"])+1)}
            for iteration,reported in enumerate(b["rounds"],1):
                label=f"repair{idx}_round{iteration}";sw=case/"rounds"/label;decision=read(case/(label+".json"));replay=Replies(sw)
                def recorded_inspection(prop,n,k):
                    receipt=sw/"private/scope"/f"attempt_{k:02}"/"receipt.json"
                    if not receipt.is_file() and decision["status"]=="replay_environment_error":
                        record=decision["audit"][k-1]
                        assert k==len(decision["audit"]) and record["verdict"]=="NATURAL" and record["proposal"]==prop
                        assert "scope" not in record and not (sw/"official/outcome.json").exists() and decision.get("detail")
                        raise PrefixMismatch(decision["detail"])
                    return measured_scope(task,current,sw,prop,n,k)
                selected=select_step(task,replay,current,prev,recorded_inspection)
                assert all(decision[k]==v for k,v in selected.items())
                diag=selected.get("diagnosis") or {};rr={"round":iteration,"step":diag.get("error_step"),"status":decision["status"],
                    "scope":selected.get("correction_scope"),"detail":decision.get("detail"),"scope_rejections":len(reported["scope_rejections"]) if isinstance(reported["scope_rejections"],list) else reported["scope_rejections"]}
                if decision.get("trace"):
                    tr=decision["trace"];n=diag["error_step"];require_isolated_trace(tr)
                    assert not tr.get("public_notices") and tr["header"]==base["header"] and tr["steps"][:n-1]==current["steps"][:n-1]
                    assert tr["steps"][n-1]["action"]==selected["accepted"] and tr["steps"][n-1]["tree"]==rr["scope"]["after_tree"]
                    assert verify_requests(task,tr,n,sw,replay,prefix_status=parent_status)==len(tr["steps"])
                    score_dir=sw/"terminal_worktree" if decision["status"]=="rollout_format_exhausted" else sw
                    assert read(score_dir/"official/outcome.json")==tr["score"]
                    rr.update(grade_receipt(task,tr,score_dir/"official",score_dir/"candidate.patch"))
                    rr["trace"]=str((sw/"trajectory.json").relative_to(RUN))
                    assert rr["passed"]==reported.get("passed")
                    parent_status={i:(parent_status[i] if i<n else read(sw/"actions"/f"{i:04}.json")["tool_status"]) for i in range(1,len(tr["steps"])+1)}
                    current,prev=tr,diag
                replay.end(global_ids,usage,roles);round_rows.append(rr)
            repaired=any(row["status"]=="recovered" and row.get("passed") and row["stop"] in ("finish","step_limit") for row in round_rows)
            assert repaired==b["recovered"] and (not repaired or idx==len(summary["repairs"]))
            repairs.append({"branch":idx,"success":repaired,"rounds":round_rows})
    assert summary["state"] in ("repaired","repair_attempts_complete","screened_queue_without_failure")
    assert (summary["state"]=="repaired")==any(b["success"] for b in repairs)
    assert usage["prompt_tokens"]==usage["prompt_cache_hit_tokens"]+usage["prompt_cache_miss_tokens"]
    peak=(usage["prompt_cache_hit_tokens"]*.04+usage["prompt_cache_miss_tokens"]*2+usage["completion_tokens"]*8)/1e6
    result={"state":summary["state"],"tested":initials,"first_failure":summary["first_failure"],
        "repairs":repairs,"model":"deepseek-flash","isolation":ISOLATION_PROFILE,"one_function_rule":RULE,
        "additional_rollout_messages":0,"independent_resamples":0,"training_runs":0,"verified_requests":len(global_ids),
        "roles":dict(roles),"tokens":dict(usage),"estimated_peak_price_cny":round(peak,6),"estimated_offpeak_price_cny":round(peak/2,6)}
    save(RUN/"verified_results.json",result)
    print(json.dumps({k:result[k] for k in ("state","first_failure","verified_requests","estimated_peak_price_cny","estimated_offpeak_price_cny")}),flush=True)

if __name__=="__main__":main()
