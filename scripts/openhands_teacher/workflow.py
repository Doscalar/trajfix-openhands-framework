"""Independent repair branches rooted at one verified failure; held-out resampling controls."""
import copy
import json
import re
from contextlib import contextmanager

from box import fresh_box
from continuation_replay import ContinuationCaches
from layer_evidence import fingerprint
from execution_check import check_execution, correction_feedback
from replay_output import canonical_output, legacy_window_match
from replay_contract import LayerHistory, Recorder, checked_contract, collection_inventory, state_difference, state_is_observed
from replay_state import prefix_resources, require_isolated_trace, shell_allocations
from tool_batches import replay_action
from native import BadAction, FORMAT_ERRORS, Session, messages_before, native_message, notices_by_step
from retention import PublicRegressionWatch, UnobservedPublicTest, verified_checkpoint
from task import FLASH, PROPOSALS, REPAIR_RUNS, RESAMPLES, ROUNDS, digest, read, save
from verify import controls, grade


def cached(path, build):
    if path.exists():
        return read(path)
    value = build()
    save(path, value)
    return value


def diagnose(task, trace, previous, models):
    boundary = previous["error_step"] if previous else 0
    steps = [{"step": i, "action": s["action"], "observation": s["observation"],
              **({"batch_start":s["batch_start"]} if "batch_start" in s else {})}
             for i, s in enumerate(trace["steps"], 1)]
    for number, notices in notices_by_step(trace).items():
        steps[number - 1]["subsequent_public_messages"] = [
            {"origin":event["origin"],"message":event["message"]} for event in notices
        ]
    payload = {"issue": task.issue, "trajectory": steps, "reference_patch": task.gold,
               "test_patch": task.test_patch, "previous_diagnosis": previous}
    if boundary >= len(steps):
        return None
    for _ in range(10):
        raw = models.diagnose(payload)
        try:
            data = json.loads(re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$", "", raw))
            step = data["error_step"]
            fields = ("error_analysis", "error_reason", "suggested_action")
            if type(step) is int and boundary < step <= len(steps) and all(
                    isinstance(data[k], str) and data[k].strip() for k in fields):
                return {k: data[k] for k in ("error_step", *fields)}
        except (KeyError, TypeError, ValueError):
            pass
    return None


_AUDIT_RESPONSE = re.compile(
    r"\s*<REASONING>(.*?)</REASONING>\s*<VERDICT>\s*(Natural Continuation|Reasoning Jump)\s*</VERDICT>\s*",
    re.IGNORECASE | re.DOTALL,
)


def parse_audit(text):
    match = _AUDIT_RESPONSE.fullmatch(text) if isinstance(text, str) else None
    if match:
        reasoning = match.group(1).strip()
        if reasoning and not re.search(r"</?(?:REASONING|VERDICT)>", reasoning, re.IGNORECASE):
            mark = "NATURAL" if match.group(2).casefold() == "natural continuation" else "JUMP"
            return {"verdict": mark, "reasoning": reasoning, "report": text}
    return {"verdict": "INVALID", "reasoning": None, "report": text}


_TIME = re.compile(r"(?im)^(?P<prefix>(?:[=\s]*[^\n]*\b(?:passed|failed|skipped|deselected|errors?)\b"
                   r"[^\n]*?\bin\s+|[ \t]*Ran \d+ tests? in\s+|[ \t]*Elapsed(?: time)?[:=]\s*))"
                   r"\d+(?:\.\d+)?(?P<unit>[ \t]*(?:s\b|seconds?\b))(?=[ \t=]*$)")


_CARGO_ELAPSED = re.compile(
    r"(?m)^(?P<prefix>[ \t]*Finished \x60[^\x60\n]+\x60 profile(?: \[[^\]\n]+\])? target\(s\) in )"
    r"\d+(?:\.\d+)?(?:ms|s|m|h)(?:[ \t]+\d+(?:\.\d+)?(?:ms|s|m|h))*(?=[ \t]*$)"
)


def stable_observation(message, command=""):
    result = dict(message)
    result["content"] = _TIME.sub(r"\g<prefix><duration>\g<unit>", result["content"])
    result["content"] = _CARGO_ELAPSED.sub(r"\g<prefix><duration>", result["content"])
    result["content"] = canonical_output(result["content"], command)
    return result


def replay_box(task, source, count, factory=fresh_box):
    if factory is fresh_box:
        return fresh_box(task, "actor", replay_plan=prefix_resources(source,count))
    return factory(task, "actor")


def check_replay_state(session, row, expected, layers, caches, before, allow_restore):
    actual = session.recorder.records[-1]["state"]
    difference = state_difference(expected, actual)
    if difference != "writable_layer_changed":
        if caches is not None:
            caches.previous.clear()
        return difference
    # A layer mismatch must never mask a simultaneous change in the shell or other session evidence.
    wanted_layer = expected["writable_layer"]
    other = state_difference(expected, {**actual, "writable_layer": wanted_layer})
    if other:
        return other
    desired = layers.files
    categories = {}
    live_hash = actual["writable_layer"]["sha256"]
    if caches is not None:
        layer = session.box.writable_layer
        output = row.get("tool_output","") if session.last_tool_status=={"exit_code":0,"tool_error":False} else ""
        desired, categories = caches.project(desired, layer.previous, row["action"],
                                              layer.absent_from_image,successful_output=output)
    compared = expected
    if categories:
        compared = {**expected, "writable_layer": {**wanted_layer, "sha256": fingerprint(desired)}}
    if compared["writable_layer"]["sha256"] != live_hash:
        if not allow_restore:
            return difference
        names = layers.restore(session, row, compared, desired, before)
        if not names:
            return difference
        session.replay_notes.append({"step": len(session.steps), "kind": "restored_recorded_data",
                                     "paths": names, "operations": session.box.last_data_operations})
    if categories:
        session.replay_notes.append({"step": len(session.steps), "kind": "regenerable_cache_difference",
                                     "counts": categories, "recorded_layer": wanted_layer["sha256"],
                                     "compared_layer": compared["writable_layer"]["sha256"]})
    return None


def replay(session, trace, count, *, allow_recorded_files=True, replay_policy="continuation"):
    if replay_policy not in ("continuation", "exact"):
        raise ValueError("Invalid replay policy")
    session.verified_replay_steps = 0
    try:
        require_isolated_trace(trace)
    except ValueError as exc:
        return {"reason":"incompatible_actor_runtime","detail":str(exc)}
    if session.header != trace["header"] or session.tools != trace["tools"]:
        return {"reason": "public_prompt_or_tools_changed"}
    if not 0 <= count <= len(trace["steps"]):
        raise ValueError("Prefix length is outside the recorded trajectory")
    try:
        contract = checked_contract(trace, session.task, count)
    except (ValueError, KeyError, TypeError) as error:
        return {"reason": "invalid_state_contract", "detail": str(error)[:220]}
    if contract is not None:
        identity = contract["identity"]
        if session.recorder is None:
            return {"reason":"state_evidence_unavailable_on_replay"}
        current = session.recorder.identity
        for field in ("driver", "resources", "initial_tree"):
            if current[field] != identity[field]:
                return {"reason":"runtime_identity_mismatch", "field":field}
        difference = state_difference(identity["initial_state"],current["initial_state"])
        if allow_recorded_files and difference=="writable_layer_changed" and not session.steps:
            try:
                names=session.box.restore_bootstrap(identity["initial_state"])
            except (OSError,ValueError,RuntimeError) as exc:
                return {"reason":"initial_data_restore_failed","step":0,"detail":str(exc)[:200]}
            if names:
                session.last_replay_state=session.box.initial_replay_state
                session.recorder=Recorder(session.task,session.box,session.header,session.tools)
                session.replay_notes.append({"step":0,"kind":"restored_bootstrap_data","paths":names})
                difference=state_difference(identity["initial_state"],session.last_replay_state)
        if difference:
            return {"reason":difference,"step":0}
    try:
        layers = LayerHistory(identity["initial_state"]) if contract is not None else None
    except (KeyError,ValueError) as exc:
        return {"reason":"invalid_state_contract","step":0,"detail":str(exc)[:200]}
    caches = ContinuationCaches(session.task.workdir) if contract and replay_policy == "continuation" else None
    steps = trace["steps"][:count]
    bindings = {} if contract is not None else shell_allocations(steps)
    notices = notices_by_step(trace)
    for i, old in enumerate(steps, 1):
        evidence = contract["records"][i-1] if contract is not None else None
        if evidence is not None:
            problem = state_is_observed(evidence["state"])
            if problem:
                return {"reason":problem,"step":i}
            before = session.box.writable_layer.previous
            new = replay_action(session,steps,i,replay_allocations=evidence["state"]["allocations"])
        elif i in bindings:
            args, path = bindings[i]
            new = replay_action(session,steps,i,replay_shell_args=args)
            session.replay_notes.append({"step": i, "kind":"restored_temp_path", "path":path})
        else:
            new = replay_action(session,steps,i)
        if old["action"] != new["action"] or old["tree"] != new["tree"]:
            return {"reason":"prefix_replay_mismatch","step":i,"expected":digest(old),"observed":digest(new)}
        kind = None
        first, second = old["observation"], new["observation"]
        if first != second or old.get("tool_output") != new.get("tool_output"):
            fn = old["action"]["tool_calls"][0]["function"]
            cmd = json.loads(fn["arguments"]).get("command","") if fn["name"]=="execute_bash" else ""
            if not first or not second or stable_observation(first,cmd) != stable_observation(second,cmd):
                return {"reason":"prefix_replay_mismatch","step":i,"expected":digest(old),"observed":digest(new)}
            raw_a = stable_observation({"content":old["tool_output"]},cmd)["content"]
            raw_b = stable_observation({"content":new["tool_output"]},cmd)["content"]
            if raw_a != raw_b:
                if evidence is not None or first != second or not legacy_window_match(raw_a, raw_b):
                    return {"reason":"raw_tool_output_mismatch","step":i}
                kind = "legacy_clipped_window"
            else:
                kind = "duration_only" if stable_observation(first)==stable_observation(second) else "equivalent_tool_records"
        if evidence is not None:
            current = session.recorder.records[-1]
            if current["status"]!=evidence["status"] or current["patch"]!=evidence["patch"]:
                return {"reason":"exit_or_patch_changed","step":i}
            try:
                layers.advance(evidence["state"])
            except (KeyError,ValueError) as exc:
                return {"reason":"invalid_state_contract","step":i,"detail":str(exc)[:200]}
            try:
                difference = check_replay_state(session,new,evidence["state"],layers,caches,before,allow_recorded_files)
            except (ValueError,OSError,RuntimeError) as exc:
                return {"reason":"data_checkpoint_restore_failed","step":i,"detail":str(exc)[:200]}
            if difference:
                return {"reason":difference,"step":i}
        if kind:
            session.replay_notes.append({"step":i,"kind":kind,"actual":digest(second),"historical":digest(first)})
            session.state.history[-1].content = old["tool_output"]
            if session.last_observation() != first:
                return {"reason":"historical_observation_not_restored","step":i}
            session.steps[-1] = copy.deepcopy(old)
            if session.recorder is not None:
                session.recorder.adopt(old)
        for event in notices.get(i, ()):
            session.add_public_notice(event["origin"], event["message"]["content"])
        session.verified_replay_steps = i
    return None

def record_trace(trace, label, parent, original, task, factory):
    trace.update(id=label, parent=parent, original=original, score=grade(task, trace["patch"], factory))
    return trace


def fresh(task, models, label, factory):
    with factory(task, "actor") as box:
        result = Session(task, models, box).rollout()
    return record_trace(result, label, None, "base", task, factory)


def checkpoint_prefix(task, source, count, directory, factory=fresh_box, *, policy_name=None, replay_policy="continuation"):
    class ReplayOnly:
        flash = source.get("policy_model") or policy_name or FLASH
        def action(self, *args):
            raise RuntimeError("A prefix checkpoint may only replay recorded actions")

    @contextmanager
    def restored():
        with replay_box(task,source,count,factory) as box:
            session = Session(task,ReplayOnly(),box)
            yield session,replay(session,source,count,replay_policy=replay_policy)

    return verified_checkpoint(task,source,count,directory,restored,factory,replay_policy=replay_policy)


def repair_round(task, models, source, previous, label, factory, *, resume_approved=None, session_factory=None,
                 prefix_directory=None, public_check=None, watch_directory=None, replay_policy="continuation"):
    require_isolated_trace(source)
    audits = []
    if resume_approved is None:
        diag = diagnose(task, source, previous, models)
        if diag is None:
            return {"status": "invalid_diagnosis", "source": source["id"]}
    else:
        if (resume_approved["source"] != source["id"] or resume_approved["status"] != "unreplayable"
                or resume_approved.get("detail", {}).get("reason") != "prefix_replay_mismatch"):
            raise ValueError("Only an interrupted prefix replay may resume from a saved proposal")
        diag = copy.deepcopy(resume_approved["diagnosis"])
        audits = copy.deepcopy(resume_approved["audit"])
        if not 0 < len(audits) <= PROPOSALS:
            raise ValueError("Invalid saved proposal budget")
        last = audits[-1]
        if (last.get("verdict") != "NATURAL" or parse_audit(last.get("report"))["verdict"] != "NATURAL"
                or "edit_scope" in last or not (previous["error_step"] if previous else 0) < diag["error_step"] <= len(source["steps"])):
            raise ValueError("No unexecuted, independently approved correction to resume")
    index = diag["error_step"]
    if prefix_directory is not None:
        checkpoint = checkpoint_prefix(task,source,index-1,prefix_directory,factory,policy_name=models.flash,replay_policy=replay_policy)
        if checkpoint.get("replay_mismatch"):
            status = "verified_code_only" if checkpoint.get("kind")=="code_only" and checkpoint["passed"] else "unreplayable"
            return {"source":source["id"],"diagnosis":diag,"audit":audits,"status":status,
                    "detail":checkpoint["replay_mismatch"],"checkpoint":checkpoint}
        if checkpoint["passed"]:
            return {"source":source["id"],"diagnosis":diag,"audit":audits,"status":"verified_prefix","checkpoint":checkpoint}
    prefix = messages_before(source, index - 1)
    correction_input = {"prefix": prefix, "wrong_step": source["steps"][index-1]["action"],
                        "step": index, "error_reason": diag["error_reason"], "suggested_action": diag["suggested_action"]}
    outcome = {"source": source["id"], "diagnosis": diag, "audit": audits}
    first_slot = len(audits) - 1 if resume_approved is not None else 0
    for _ in range(first_slot, PROPOSALS):
        if resume_approved is not None:
            audit = audits[-1]
            proposal = native_message(audit["proposal"], source["tools"], index)
            if proposal != audit["proposal"]:
                raise ValueError("Saved action differs from its audited OpenHands representation")
            resume_approved = None
        else:
            raw = models.correct(correction_input, source["tools"])
            try:
                proposal = native_message(raw, source["tools"], index)
                if not (proposal.get("reasoning_content") or proposal.get("content")):
                    raise BadAction("Missing prefix-grounded explanation")
            except BadAction as exc:
                audits.append({"verdict": "INVALID", "reason": str(exc)})
                continue
            evaluation = models.audit({"prefix": prefix, "proposed_step": proposal})
            audit = {**parse_audit(evaluation), "proposal": proposal}
            audits.append(audit)
            if audit["verdict"] != "NATURAL":
                continue
        with replay_box(task, source, index - 1, factory) as box:
            session = (session_factory or Session)(task, models, box)
            mismatch = replay(session, source, index - 1, replay_policy=replay_policy)
            if mismatch:
                return {**outcome, "status": "unreplayable", "detail": mismatch}
            tree = session.steps[-1]["tree"] if session.steps else box.initial_tree
            try:
                checked = check_execution(session, task, proposal, tree)
            except FORMAT_ERRORS as exc:
                audit["invalid_native_action"] = type(exc).__name__
                checked = {"accepted": False, "reason": "invalid_native_action", "tool_message": str(exc)[:500]}
            audit["execution_check"] = checked
            if "scope" in checked:
                audit["edit_scope"] = checked["scope"]
            if not checked["accepted"]:
                # The failed trial is discarded. Only the private corrector gets its observation.
                correction_input = {**correction_input,
                                    "execution_feedback": correction_feedback(proposal, len(audits), checked)}
                continue
            if public_check is not None:
                if watch_directory is None:
                    raise ValueError("Public regression monitoring requires a receipt directory")
                try:
                    watch = PublicRegressionWatch(task,source,index-1,public_check,watch_directory,factory)
                except UnobservedPublicTest as exc:
                    audit.update(public_watch_enabled=False, public_watch_reason=str(exc))
                else:
                    audit["public_watch_enabled"] = watch.attach(session)
                    if not audit["public_watch_enabled"]:
                        audit["public_watch_reason"] = "Public tests did not reproduce the previously observed pass"
            result = session.rollout()
        trace = record_trace(result, label, source["id"], source["original"], task, factory)
        return {**outcome, "status": "recovered" if trace["score"]["passed"] else "failed", "trace": trace}
    return {**outcome, "status": "no_admissible_step"}


def collect(task, models, folder, factory=fresh_box, *, protect_prefix=False, public_check=None,
            replay_policy="continuation", method="paper"):
    # The caller holds the exclusive case lock and verifies the task/protocol identity.
    if method not in ("paper","enhanced"):
        raise ValueError("Unknown repair method")
    if method=="paper" and (protect_prefix or public_check is not None):
        raise ValueError("Prefix grading and public feedback require the enhanced method")
    def initial_sample(label):
        if method=="enhanced":
            return fresh(task,models,label,factory)
        from paper_repair import actor
        if hasattr(models,"begin_round"):models.begin_round(folder/"rounds"/label)
        with actor(task,factory=factory) as box:
            trace=Session(task,models,box,paper_tools=True).rollout()
        if trace["stop"] not in ("finish","step_limit"):
            return {**trace,"id":label,"parent":None,"original":"base",
                    "score":{"passed":False,"submitted":False,"reason":trace["stop"]}}
        return record_trace(trace,label,None,"base",task,factory)
    def try_repair(label,source,previous):
        if method=="paper":
            from paper_repair import round_once
            return round_once(task,models,source,previous,label,folder/"rounds"/label,factory)
        return repair_round(task,models,source,previous,label,factory,
            prefix_directory=folder/"prefix_checkpoints" if protect_prefix else None,
            public_check=public_check,watch_directory=folder/"public_checks"/label,replay_policy=replay_policy)
    if method=="enhanced":
        cached(folder / "controls.json", lambda: controls(task, factory))
    base = cached(folder / "base.json", lambda: initial_sample("base"))
    groups = {k: [] for k in ("Solved", "Recovered", "Unrepaired", "Resampled")}
    checkpoints, code_checkpoints = {}, {}
    if base["score"]["passed"]:
        groups["Solved"].append("base")
    elif method!="paper" or base["score"].get("submitted",True):
        for branch in range(1, REPAIR_RUNS + 1):
            current, previous = base, None
            for i in range(1, ROUNDS + 1):
                label = f"repair{branch}_round{i}"
                result = cached(folder / (label + ".json"), lambda: try_repair(label,current,previous))
                if result["status"] in ("verified_prefix","verified_code_only"):
                    item = result["checkpoint"]
                    group = checkpoints if result["status"]=="verified_prefix" else code_checkpoints
                    group[item["key"]] = item["directory"]
                    break
                if result["status"] == "recovered":
                    groups["Recovered"].append(label)
                    groups["Unrepaired"].append("base")
                    break
                if result["status"] != "failed":
                    break
                # In section 4.3 N=1, so this is the unique (shortest) failed continuation.
                current, previous = result["trace"], result["diagnosis"]
        for i in range(1, RESAMPLES + 1):
            label = f"resample{i}"
            trace = cached(folder / (label + ".json"), lambda: initial_sample(label))
            if trace["score"]["passed"]:
                groups["Resampled"].append(label)
    summary = {"id": task.id, "method":method, "sets": groups, "observed_models_this_invocation": sorted(models.seen)}
    if protect_prefix:
        summary["verified_prefixes"] = checkpoints
        summary["verified_code_only"] = code_checkpoints
    inventory=collection_inventory(folder)
    save(folder/"replay_inventory.json",inventory)
    summary["replay_inventory_sha256"]=digest(inventory)
    save(folder / "sets.json", summary)
    return summary


def examples(folder, group):
    index = read(folder / "sets.json")
    for pos, label in enumerate(index["sets"][group]):
        raw = read(folder / (label + ".json"))
        trace = raw["trace"] if group == "Recovered" else raw
        if trace["score"]["passed"] != (group != "Unrepaired"):
            raise ValueError("Trace class and verifier result disagree")
        paired = index["sets"]["Recovered"][pos] if group == "Unrepaired" else None
        training = copy.deepcopy(messages_before(trace, len(trace["steps"])))
        for message in training:
            message["content"] = message.get("content") or ""
            for call in message.get("tool_calls", []):
                fn = call["function"]
                fn["arguments"] = json.loads(fn["arguments"])
        yield {"instance_id": index["id"], "trajectory_id": label, "paired_recovery": paired,
               "initial_failure_id": None if group == "Solved" else "base",
               "stop": trace["stop"], "tools": trace["tools"], "messages": training}
