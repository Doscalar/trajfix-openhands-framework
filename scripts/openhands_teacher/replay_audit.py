"""Offline replay acceptance. Uses recorded actions, checks state and public history, and never loads a model client."""
import argparse
import collections
import concurrent.futures
import difflib
import hashlib
import json
import re
import time
import tempfile
from pathlib import Path

from native import Session, messages_before
from box import fresh_box
from replay_contract import FORMAT, restore_code_state
from task import ROOT, Task, digest, identifier, read, save, within
from workflow import replay, replay_box, stable_observation


class RecordedOnly:
    def __init__(self, model):
        self.flash = model

    def action(self, *_):
        raise RuntimeError("Offline replay attempted to generate a new action")


def text_hash(s):
    return hashlib.sha256(s.encode("utf8", "surrogateescape")).hexdigest()


def public_delta(expected, actual):
    a=(expected or {}).get("content","").splitlines()
    b=(actual or {}).get("content","").splitlines()
    diff=list(difflib.unified_diff(a,b,n=0))
    # Retain a small local diagnostic, never private diagnosis/model reasoning or complete tool payloads.
    scrub=lambda s:re.sub(r"(?i)(?:sk-[a-z0-9_-]{10,}|bearer\s+\S+)", "[redacted]", s)[:300]
    def diagnostic(line):
        if len(line)>1800:
            return line[:1]+"[long line; chars="+str(len(line)-1)+", sha256="+text_hash(line[1:])+"]"
        return scrub(line)
    return [diagnostic(l) for l in diff[2:] if l.startswith(("-","+"))][:12]


class ObservedSession(Session):
    def step(self, *args, **kwargs):
        row=super().step(*args, **kwargs)
        self.last_live=row
        i=len(self.steps)
        self.last_ordinal=i
        old=self.to_check["steps"][i-1]
        if old["observation"]!=row["observation"]:
            self.raw_differences.append(i)
        return row


def _live(entry):
    started=time.monotonic()
    source_path=within(ROOT,entry["trace"])
    task_path=within(ROOT,entry["task"])
    raw=read(source_path); trace=raw.get("trace",raw)
    task=Task.load(task_path,set()).for_replay(trace)
    steps=trace["steps"];count=entry.get("steps",len(steps))
    if type(count) is not int or not 0<=count<=len(steps):
        raise ValueError("Prefix length is outside the recorded trace")
    strict = entry.get("strict", False)
    policy = entry.get("replay_policy", "exact" if strict else "continuation")
    if policy not in ("continuation","exact") or (strict and policy!="exact"):
        raise ValueError("Strict replay requires the exact policy")
    info={"replay_policy":policy,"id":entry["id"],"issue":task.id,"cohort":entry.get("cohort",""),
          "trace":str(source_path.relative_to(ROOT)),"task":str(task_path.relative_to(ROOT)),
          "trace_sha256":hashlib.sha256(source_path.read_bytes()).hexdigest(),"steps":count,"available_steps":len(steps),
          "format":trace.get("replay_format","legacy"),"model_calls":0,"task_sha256":hashlib.sha256(task_path.read_bytes()).hexdigest()}
    if not steps:
        return {**info,"status":"empty_trace","matched_steps":0}
    if count==0:
        return {**info,"status":"empty_prefix","matched_steps":0}
    model=RecordedOnly(trace.get("policy_model") or entry.get("model") or "deepseek-flash")
    try:
        with replay_box(task,trace,count) as box:
            session=ObservedSession(task,model,box)
            session.to_check=trace;session.raw_differences=[];session.last_live=None;session.last_ordinal=0
            try:
                error=replay(session,trace,count,allow_recorded_files=not strict,replay_policy=policy)
            except Exception as exc:
                return {**info,"status":"runtime_error","matched_steps":session.verified_replay_steps,
                        "error_type":type(exc).__name__,"detail":str(exc)[:500],"seconds":round(time.monotonic()-started,2)}
            info["cache_variations"] = [note for note in session.replay_notes if note["kind"]=="regenerable_cache_difference"]
            if error:
                n=error.get("step",session.last_ordinal)
                reason=error["reason"]
                report={"reason":reason,"step":n if "step" in error else (n or None)}
                if error.get("detail"):report["detail"]=error["detail"]
                if n and session.last_live is not None and n==session.last_ordinal:
                    old,new=steps[n-1],session.last_live
                    fn=old["action"]["tool_calls"][0]["function"];args=json.loads(fn["arguments"])
                    first=old["observation"];second=new["observation"]
                    report.update(tool=fn["name"],action_equal=old["action"]==new["action"],tree_equal=old["tree"]==new["tree"],
                                  expected_tree=old["tree"],actual_tree=new["tree"],
                                  observation_delta=public_delta(first,second))
                    if not report["action_equal"]:reason="action_mismatch"
                    elif not report["tree_equal"]:reason="working_tree_mismatch"
                    elif reason=="prefix_replay_mismatch":
                        reason="tool_output_mismatch" if first and second else "terminal_state_mismatch"
                    if fn["name"]=="execute_bash":
                        report["command_head"]=re.sub(r"\s+"," ",args["command"])[:150]
                        if first and second:
                            pair = [old.get("tool_output",""), new.get("tool_output","")] if reason=="raw_tool_output_mismatch" else [first["content"],second["content"]]
                            normalized=[stable_observation({"content":s},args["command"]) for s in pair]
                            report["comparison_delta"]=public_delta(*normalized)
                report["category"]=reason
                return {**info,"status":"diverged","matched_steps":session.verified_replay_steps,"mismatch":report,
                        "seconds":round(time.monotonic()-started,2)}
            history=messages_before({"header":session.header,"steps":session.steps,"public_notices":session.public_notices},count)
            same_history=history==messages_before(trace,count); val=box.call("export")["patch"]
            patch_match=(val==trace["patch"]) if count==len(steps) else None
            last_tree=box.call("tree")["tree"]
            ok=same_history and last_tree==steps[count-1]["tree"] and patch_match is not False
            return {**info,"status":"passed" if ok else "final_state_mismatch","matched_steps":count,
                    "history_equal":same_history,"final_tree_equal":last_tree==steps[count-1]["tree"],
                    "patch_equal":patch_match,"patch_sha256":text_hash(val),"raw_observation_differences":session.raw_differences,
                    "restored_files":[x for x in session.replay_notes if x["kind"] in ("restored_bootstrap_data","restored_recorded_data")],
                    "seconds":round(time.monotonic()-started,2)}
    except (OSError,KeyError,ValueError,RuntimeError,TimeoutError) as exc:
        return {**info,"status":"runtime_error","matched_steps":0,"error_type":type(exc).__name__,
                "detail":str(exc)[:350],"seconds":round(time.monotonic()-started,2)}



def assess(entry):
    result = _live(entry)
    status = result["status"]
    result["live_evidence"] = "not_verified"
    if status == "passed":
        result["live_evidence"] = ("recorded_state_restored" if result.get("restored_files") else "recorded_state") if result["format"] == FORMAT else "legacy_observables"
        if result.get("cache_variations"):
            result["live_evidence"] = "continuation_equivalent"
        result["code_state"] = {"verified":True, "method":"live_replay", "sha256":result["patch_sha256"]}
    elif status not in ("empty_trace","empty_prefix"):
        raw = read(within(ROOT,entry["trace"]))
        trace = raw.get("trace",raw)
        task = Task.load(within(ROOT,entry["task"]),set())
        try:
            patch,tree = restore_code_state(task,trace,result["steps"],fresh_box)
        except (ValueError,KeyError,OSError,RuntimeError,TimeoutError) as error:
            result["code_state"] = {"verified":False,"detail":str(error)[:280]}
        else:
            result["code_state"] = {"verified":True,"method":"checkpoint_in_fresh_image","sha256":text_hash(patch),"tree":tree}
    return result


def batch(entries, directory, workers, run_identity):
    if not 1<=workers<=32:raise ValueError("Invalid worker count")
    names=[identifier(r["id"]) for r in entries]
    if not entries or len(set(names))!=len(names):raise ValueError("Empty manifest or duplicate record IDs")
    directory=within(ROOT,directory);directory.mkdir(parents=True,exist_ok=True)
    inputs={r["id"]:{field:hashlib.sha256(within(ROOT,r[field]).read_bytes()).hexdigest()
                     for field in ("trace","task")} for r in entries}
    ident={"manifest_sha256":digest(entries),"inputs_sha256":digest(inputs),"pipeline_sha256":run_identity}
    stamp=directory/"identity.json"
    import fcntl
    with (directory/"audit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stamp.exists() and read(stamp)!=ident:raise ValueError("Use a fresh directory for a changed audit")
        save(stamp,ident)
        def entry_job(row):
            path=directory/"records"/(row["id"]+".json")
            if path.is_file():
                old=read(path)
                if (old.get("status") not in ("runtime_error","input_error") and old.get("trace_sha256")==inputs[row["id"]]["trace"] and old.get("task_sha256")==inputs[row["id"]]["task"]):
                    return old
            try:
                result=assess(row)
            except (OSError,ValueError,KeyError,RuntimeError,TimeoutError) as exc:
                result={"id":row["id"],"cohort":row.get("cohort",""),"status":"input_error","matched_steps":0,
                        "model_calls":0,"error_type":type(exc).__name__,"detail":str(exc)[:500]}
            save(path,result);return result
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            reports=list(pool.map(entry_job,entries))
        stats=collections.Counter(r["status"] for r in reports)
        live = sum(r.get("live_evidence") in ("recorded_state","recorded_state_restored","legacy_observables","continuation_equivalent") for r in reports)
        code_only = sum(r.get("live_evidence")=="not_verified" and r.get("code_state",{}).get("verified",False) for r in reports)
        summary={**ident,"records":len(reports),"counts":dict(stats),"matched_steps":sum(r["matched_steps"] for r in reports),
                 "nonempty":len(reports)-stats["empty_trace"]-stats["empty_prefix"], "live_verified":live,
                 "code_only":code_only,"evidence":dict(collections.Counter(r.get("live_evidence","not_verified") for r in reports)),
                 "model_calls":0,"complete":True}
        save(directory/"summary.json",summary)
        return summary


def collection_entries(run):
    folder=within(ROOT,Path("results/openhands_teacher") / identifier(run))
    result=[]
    for case in sorted((folder/"cases").iterdir()):
        if not case.is_dir():continue
        pointer=case/"replay_input.json"
        task_path=within(ROOT, read(pointer)["task"]) if pointer.is_file() else within(ROOT,folder/"inputs"/(case.name+".json"))
        task=Task.load(task_path,set())
        meta=read(case/"identity.json") if (case/"identity.json").is_file() else {}
        if pointer.is_file() and read(pointer).get("identity")!=task.identity:raise ValueError("Collection input fingerprint changed")
        if (case/"sets.json").is_file():
            from replay_contract import verify_inventory
            verify_inventory(case,read(case/"sets.json"))
        if task.id!=case.name or meta.get("task_digest",task.identity)!=task.identity:
            raise ValueError("Collection task identity changed for "+case.name)
        # Walk actual raw trials once, including genuine failed and zero-action trials.
        for f in sorted(case.glob("*.json")):
            if f.name in ("sets.json","controls.json","identity.json","replay_input.json","replay_inventory.json"):continue
            wrapped=read(f)
            if not isinstance(wrapped,dict):continue
            t=wrapped.get("trace",wrapped)
            if not isinstance(t,dict) or not {"header","tools","steps","stop","patch"}.issubset(t):continue
            result.append({"id":case.name+"_"+f.stem, "cohort":run,
                           "task":str(task_path.relative_to(ROOT)),"trace":str(f.relative_to(ROOT))})
    return result


def publish_code(args):
    import fcntl
    task=Task.load(within(ROOT,args.task),set());source=within(ROOT,args.trace)
    raw=read(source); trace=raw.get("trace",raw); count=len(trace["steps"]) if args.steps is None else args.steps
    if type(count) is not int or not 0<=count<=len(trace["steps"]):raise ValueError("Invalid boundary")
    out=within(ROOT,args.output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.with_name(out.name+".lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        patch,tree=restore_code_state(task,trace,count,fresh_box)
        receipt={"kind":"verified_code_only","task":task.id,"task_digest":task.identity,"steps":count,
                 "trace_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"tree":tree,"patch_sha256":text_hash(patch),
                 "verified_live_session":False,"model_calls":0}
        if out.exists():
            if read(out/"receipt.json")!=receipt or hashlib.sha256((out/"candidate.patch").read_bytes()).hexdigest()!=receipt["patch_sha256"]:
                raise ValueError("Code recovery destination already describes a different state")
        else:
            with tempfile.TemporaryDirectory(dir=out.parent) as td:
                stage=Path(td)/"result";stage.mkdir()
                (stage/"candidate.patch").write_bytes(patch.encode("utf8","surrogateescape"))
                save(stage/"receipt.json",receipt);stage.rename(out)
        return receipt


def arguments(cmds):
    p=cmds.add_parser("replay-check",help="offline prefix/whole-trace replay audit; no model calls")
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest",help="project-local JSON array of id/task/trace/optional steps")
    source.add_argument("--task",help="one prepared task JSON")
    source.add_argument("--collection",help="discover recorded trajectories in an OpenHands collection")
    p.add_argument("--trace");p.add_argument("--steps",type=int);p.add_argument("--output",required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--replay-policy",choices=("continuation","exact"),help="allow measured build-cache variation or require matching recorded state")
    p.add_argument("--strict",action="store_true",help="require exact measured state without restoring archived data-file contents")
    p.add_argument("--require-live",action="store_true",help="exit nonzero when no nonempty input or a nonempty input lacks verified live replay")
    c=cmds.add_parser("replay-restore-code",help="restore and verify a saved patch in a clean image without resuming an agent")
    c.add_argument("--task",required=True);c.add_argument("--trace",required=True);c.add_argument("--steps",type=int)
    c.add_argument("--output",required=True)


def run(args, pipeline):
    if args.command=="replay-restore-code":return publish_code(args)
    if args.collection:
        if args.trace is not None or args.steps is not None:raise ValueError("Use a manifest for selected prefixes")
        entries=collection_entries(args.collection)
    elif args.manifest:
        if args.trace is not None or args.steps is not None:raise ValueError("Put per-trace options in the manifest")
        entries=read(within(ROOT,args.manifest))
    else:
        if not args.trace:raise ValueError("A single-task replay needs --trace")
        entries=[{"id":"trace","task":args.task,"trace":args.trace}]
        if args.steps is not None:entries[0]["steps"]=args.steps
    if getattr(args, "replay_policy", None):
        entries = [{**e, "replay_policy":args.replay_policy} for e in entries]
    if args.strict:
        if getattr(args,"replay_policy",None)=="continuation":
            raise ValueError("--strict requires --replay-policy exact")
        entries = [{**e,"strict":True,"replay_policy":"exact"} for e in entries]
    return batch(entries,args.output,args.workers,pipeline)
