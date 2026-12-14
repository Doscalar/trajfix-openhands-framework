"""TrajFix Algorithm 1, using the two independent runs from section 4.3."""
import copy
from contextlib import ExitStack
import tempfile
import hashlib
import json
from pathlib import Path

from box import fresh_box
from function_scope import RULE
from tool_batches import checkpoint_tail, replay_action
from native import BadAction, Session, messages_before, native_message
from replay_state import prefix_resources, require_isolated_trace, shell_allocations
from task import PROPOSALS, digest, read, save
from verify import grade
from workflow import diagnose, parse_audit


def original_failure(task, source):
    require_isolated_trace(source)
    if (source.get("id")!="base" or source.get("parent") is not None or source.get("original")!="base"
            or source.get("stop") not in ("finish","step_limit") or not source.get("steps") or source.get("public_notices")
            or [m["role"] for m in source["header"]]!=["system","user"]):
        raise ValueError("Repair an original, nonempty base rollout with its original task header")
    score=source["score"]
    if score.get("passed") is not False:
        raise ValueError("Input must be an officially scored failure")
    if task.v21:
        sha=hashlib.sha256(source["patch"].encode("utf8","surrogateescape")).hexdigest()
        if (score.get("task")!=task.id or score.get("task_digest")!=task.identity or score.get("patch_sha256")!=sha):
            raise ValueError("Stored official result does not identify this task and patch")
    return task.experiment_trace(source)


def actor(task, source=None, count=0, factory=fresh_box):
    if factory is not fresh_box:
        return factory(task,"actor")
    # Fresh paper rollouts use the plain executor, with no state journal or build-profile changes.
    plan=prefix_resources(source,count) if source is not None else {}
    return fresh_box(task,"actor",replay_plan=plan)


def replay_prefix(session, source, count, *, admitted_splice=None, resume_tail=None):
    require_isolated_trace(source)
    if source.get("public_notices") or session.header!=source["header"] or session.tools!=source["tools"]:
        raise ValueError("Input contains extra dialogue or a different OpenHands header")
    if not 0<=count<=len(source["steps"]):
        raise ValueError("Invalid paper prefix")
    steps=source["steps"][:count]
    bindings=shell_allocations(steps)
    contract=source.get("replay_contract")
    last_tree=session.box.initial_tree
    for i,old in enumerate(steps,1):
        if old["observation"] is None:
            if i!=count:raise ValueError("A recorded tool call follows finish")
        if contract and session.recorder:
            live=replay_action(session,steps,i,resume_tail=resume_tail,replay_allocations=contract["records"][i-1]["state"]["allocations"])
        elif i in bindings:
            live=replay_action(session,steps,i,resume_tail=resume_tail,replay_shell_args=bindings[i][0])
        else:
            live=replay_action(session,steps,i,resume_tail=resume_tail)
        if admitted_splice and i==admitted_splice["step"]:
            if (last_tree,live["tree"])!=(admitted_splice["before_tree"],admitted_splice["after_tree"]):
                return {"step":i,"reason":"admitted_correction_tree_changed"}
        last_tree=live["tree"]
        if live["action"]!=old["action"]:
            return {"step":i,"reason":"different_tool_call"}
        # Algorithm 1 preserves the original prefix in the conversation. Keep the measured
        # observation digest privately when real re-execution changes its rendering.
        if live["observation"]!=old["observation"] or live.get("tool_output")!=old.get("tool_output"):
            if not live["observation"] or not old["observation"]:
                return {"step":i,"reason":"terminal_boundary_changed"}
            session.replay_notes.append({"step":i,"kind":"paper_prefix_observation",
                                         "recorded":digest(old["observation"]),"live":digest(live["observation"])})
            session.state.history[-1].content=old["tool_output"]
            if session.last_observation()!=old["observation"]:
                return {"step":i,"reason":"original_tool_message_unavailable"}
        session.steps[-1]=copy.deepcopy(old)
        if session.recorder:session.recorder.adopt(old)
    if count and session.box.call("tree")["tree"]!=steps[-1]["tree"]:
        return {"step":count,"reason":"worktree_not_restored_at_branch"}
    return None


def select_step(task, models, source, previous, scope_check):
    diag=diagnose(task,source,previous,models)
    selected={"source":source["id"],"diagnosis":diag,"audit":[]}
    if diag is None:
        return {**selected,"status":"invalid_diagnosis"}
    step=diag["error_step"]
    prefix=messages_before(source,step-1)
    prompt={"prefix":prefix,"wrong_step":source["steps"][step-1]["action"],"step":step,
            "error_reason":diag["error_reason"],"suggested_action":diag["suggested_action"]}
    for slot in range(1,PROPOSALS+1):
        raw=models.correct(prompt,source["tools"])
        try:
            proposal=native_message(raw,source["tools"],step,cap_at_execution=True)
            if not (proposal.get("reasoning_content") or proposal.get("content")):
                raise BadAction("A corrected step requires its prefix-grounded explanation")
        except BadAction as exc:
            selected["audit"].append({"verdict":"INVALID","reason":str(exc)})
            continue
        audit=parse_audit(models.audit({"prefix":prefix,"proposed_step":proposal}))
        entry={**audit,"proposal":proposal}
        selected["audit"].append(entry)
        if audit["verdict"]!="NATURAL":
            continue
        try:scope=scope_check(proposal,step,slot)
        except PrefixMismatch as exc:
            return {**selected,"status":"replay_environment_error","detail":exc.detail}
        entry["scope"]=scope
        if scope["ok"]:
            return {**selected,"accepted":proposal,"correction_scope":scope}
        prompt={**prompt,"scope_retry":True}
    return {**selected,"status":"no_admissible_step"}


class RolloutSession(Session):
    def __init__(self,task,models,box):
        super().__init__(task,models,box,paper_tools=True)
        self.output_dir=None

    def step(self,*args,**kwargs):
        row=super().step(*args,**kwargs)
        if self.output_dir:
            receipt={"row":row,"tool_status":self.last_tool_status}
            if row.get("batch_start")==len(self.steps) and len(self.llm.last["tool_calls"])>1:
                receipt["sampled_batch"]=self.llm.last
            save(self.output_dir/"actions"/f"{len(self.steps):04}.json",receipt)
            save(self.output_dir/"progress.json",{"phase":"rollout","step":len(self.steps)})
        return row


def conclude(task, folder, trace, factory):
    patch=trace["patch"]
    stamp=hashlib.sha256(patch.encode("utf8","surrogateescape")).hexdigest()
    patch_path=folder/"candidate.patch"
    if not patch_path.exists() or hashlib.sha256(patch_path.read_bytes()).hexdigest()!=stamp:
        patch_path.write_bytes(patch.encode("utf8","surrogateescape"))
    saved=folder/"official/outcome.json"
    if saved.is_file():
        score=read(saved)
        if score.get("patch_sha256")!=stamp or score.get("task_digest")!=task.identity:
            raise ValueError("Official receipt is for a different submission")
    else:
        score=grade(task,patch,factory,output=folder/"official")
    return {**trace,"score":score}


class PrefixMismatch(Exception):
    def __init__(self, detail):
        super().__init__(str(detail))
        self.detail=detail


def snapshot(box, tree):
    exported=box.call("export")
    if exported.get("tree",tree)!=tree:
        raise RuntimeError("Working tree changed while measuring the correction")
    return {"tree":tree,"patch":exported["patch"]}


def measured_scope(task, factory, before, after, proposal, n, slot, folder, tool_status):
    if before["tree"]==after["tree"]:
        inspected={"rule":RULE,"ok":True,"reason":None,"before_tree":before["tree"],"after_tree":after["tree"],
                   "files":[],"file_count":0,"function_count":0,"step_patch":""}
    else:
        # The isolated inspector only reconstructs the actor's two Git trees. No test is executed.
        with factory(task,"verify") as inspector:
            inspected=inspector.call("correction_scope",before=before,after=after)
    if (inspected["before_tree"],inspected["after_tree"])!=(before["tree"],after["tree"]):
        raise RuntimeError("Scope inspector returned different trees")
    step_patch=inspected.pop("step_patch")
    docs={"before.patch":before["patch"],"after.patch":after["patch"],"change.patch":step_patch}
    data={k:v.encode("utf8","surrogateescape") for k,v in docs.items()}
    hashes={name:hashlib.sha256(content).hexdigest() for name,content in data.items()}
    proof={**inspected,"step":n,"attempt":slot,"proposal_sha256":digest(proposal),
           "patches_sha256":hashes,"tool_status":dict(tool_status)}
    parent=folder/"private/scope"
    parent.mkdir(parents=True,exist_ok=True)
    dst=parent/f"attempt_{slot:02}"
    if dst.exists():
        if read(dst/"receipt.json")!=proof or any(hashlib.sha256((dst/k).read_bytes()).hexdigest()!=v for k,v in hashes.items()):
            raise RuntimeError("A saved scope decision differs from the repeated candidate")
    else:
        with tempfile.TemporaryDirectory(dir=parent) as td:
            stage=Path(td)/"receipt";stage.mkdir()
            for name,content in data.items():(stage/name).write_bytes(content)
            save(stage/"receipt.json",proof);stage.rename(dst)
    return proof


def checked_candidate(task, source, proposal, n, slot, folder, factory, live):
    with ExitStack() as trial:
        box=trial.enter_context(actor(task,source,n-1,factory))
        session=RolloutSession(task,live["models"],box)
        mismatch=replay_prefix(session,source,n-1)
        if mismatch:raise PrefixMismatch(mismatch)
        before=snapshot(box,box.call("tree")["tree"])
        row=session.step(proposal)
        after=snapshot(box,row["tree"]) if row["tree"]!=before["tree"] else before
        proof=measured_scope(task,factory,before,after,proposal,n,slot,folder,session.last_tool_status)
        if live.get("check_execution") and proof["ok"]:
            call = proposal["tool_calls"][0]["function"]
            reason = None
            if proof["tool_status"]["tool_error"]:
                reason = "tool_error"
            elif (call["name"] == "str_replace_editor" and
                  json.loads(call["arguments"]).get("command") != "view" and
                  proof["before_tree"] == proof["after_tree"]):
                reason = "no_editor_effect"
            elif row["observation"] is None:
                reason = "executor_must_submit"
            if reason:
                return {**proof, "ok": False, "reason": reason}
        if proof["ok"]:
            # The accepted action ran once. The rollout inherits that same shell, editor and checkout.
            live["stack"].enter_context(trial.pop_all())
            live["session"]=session
        return proof


def continue_accepted(task,models,source,selected,folder,factory,live):
    n=selected["diagnosis"]["error_step"];proof=selected["correction_scope"]
    if not proof["ok"] or proof["rule"]!=RULE or proof["proposal_sha256"]!=digest(selected["accepted"]):
        raise ValueError("Missing verified single-function correction")
    session=live.get("session")
    prior=sorted((folder/"actions").glob("*.json"))
    if session is None and not prior:
        # Crash after the private decision but before the accepted action was published.
        repeated=checked_candidate(task,source,selected["accepted"],n,proof["attempt"],folder,factory,live)
        if repeated!=proof:raise RuntimeError("The accepted scope did not reproduce")
        session=live["session"]
    elif session is None:
        steps=list(source["steps"][:n-1])
        for i,path in enumerate(prior,n):
            if path.name!=f"{i:04}.json":raise ValueError("Missing saved rollout step")
            steps.append(read(path)["row"])
        if steps[n-1]["action"]!=selected["accepted"]:
            raise ValueError("Saved continuation has a different corrected step")
        material={**source,"steps":steps}
        material.pop("replay_contract",None)
        material["replay_resources"]=read(folder/"runtime.json")
        box=live["stack"].enter_context(actor(task,material,len(steps),factory))
        session=RolloutSession(task,models,box)
        mismatch=replay_prefix(session,material,len(steps),admitted_splice=proof,
                               resume_tail=checkpoint_tail(folder,steps))
        if mismatch:raise PrefixMismatch(mismatch)
    elif prior:
        raise ValueError("New selection unexpectedly has an existing public continuation")
    if not prior:
        save(folder/"runtime.json",getattr(session.box,"replay_resources",{}))
        save(folder/"actions"/f"{n:04}.json",{"row":session.steps[-1],"tool_status":session.last_tool_status})
    session.output_dir=folder
    save(folder/"progress.json",{"phase":"rollout","step":len(session.steps)})
    return session.rollout()


def round_once(task, models, source, previous, label, folder, factory=fresh_box, *, check_execution=False):
    require_isolated_trace(source)
    if source.get("public_notices"):raise ValueError("Paper repair cannot use a source with external feedback")
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if hasattr(models,"begin_round"):models.begin_round(folder)
    decision=folder/"private/decision.json";public=folder/"trajectory.json"
    with ExitStack() as stack:
        live={"stack":stack,"models":models,"check_execution":check_execution}
        def scope_check(proposal,n,slot):
            save(folder/"progress.json",{"phase":"candidate_scope","step":n,"attempt":slot})
            return checked_candidate(task,source,proposal,n,slot,folder,factory,live)
        if decision.is_file():
            selected=read(decision)
        else:
            save(folder/"progress.json",{"phase":"diagnosis"})
            selected=select_step(task,models,source,previous,scope_check)
            # Infrastructure interruptions must be resumable from the same journal.
            if not check_execution or selected.get("status") != "replay_environment_error":
                save(decision,selected)
        if selected.get("status"):
            save(folder/"progress.json",{"phase":selected["status"]})
            return selected
        n=selected["diagnosis"]["error_step"]
        if not public.is_file():
            try:trace=continue_accepted(task,models,source,selected,folder,factory,live)
            except PrefixMismatch as exc:
                save(folder/"progress.json",{"phase":"replay_environment_error",**exc.detail})
                return {**selected,"status":"replay_environment_error","detail":exc.detail}
            trace.update(id=label,parent=source["id"],original=source["original"])
            if trace.get("public_notices") or trace["steps"][:n-1]!=source["steps"][:n-1]:
                raise RuntimeError("The public output is not the paper trajectory")
            save(public,trace)
    trace=read(public)
    if trace["stop"] not in ("finish","step_limit"):
        save(folder/"progress.json",{"phase":"rollout_format_exhausted","step":n,"steps":len(trace["steps"])})
        return {**selected,"status":"rollout_format_exhausted","detail":{"stop":trace["stop"],"steps":len(trace["steps"])}}
    save(folder/"progress.json",{"phase":"official_verification","step":n})
    if not selected.get("correction_scope",{}).get("ok"):
        raise ValueError("A submission lacks its admissible correction receipt")
    trace=conclude(task,folder,trace,factory)
    status="recovered" if trace["score"]["passed"] else "failed"
    save(folder/"progress.json",{"phase":status,"step":n,"steps":len(trace["steps"])})
    return {**selected,"status":status,"trace":trace}
