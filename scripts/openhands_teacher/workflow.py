"""Independent repair branches rooted at one verified failure; held-out resampling controls."""
import copy
import json
import re

from box import fresh_box
from native import BadAction, FORMAT_ERRORS, Session, messages_before, native_message
from task import PROPOSALS, REPAIR_RUNS, RESAMPLES, ROUNDS, digest, read, save
from verify import controls, grade


def cached(path, build):
    if path.exists():
        return read(path)
    value = build()
    save(path, value)
    return value


def diagnose(task, trace, previous, models):
    boundary = previous["error_step"] if previous else 0
    steps = [{"step": i, "action": s["action"], "observation": s["observation"]}
             for i, s in enumerate(trace["steps"], 1)]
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
    r"\d+(?:\.\d+)?(?P<unit>ms|s)(?=[ \t]*$)"
)


def stable_observation(message):
    result = dict(message)
    result["content"] = _TIME.sub(r"\g<prefix><duration>\g<unit>", result["content"])
    result["content"] = _CARGO_ELAPSED.sub(r"\g<prefix><duration>\g<unit>", result["content"])
    return result


def replay(session, trace, count):
    if session.header != trace["header"] or session.tools != trace["tools"]:
        return {"reason": "public_prompt_or_tools_changed"}
    for i, old in enumerate(trace["steps"][:count], 1):
        new = session.step(old["action"])
        same = old["tree"] == new["tree"] and old["action"] == new["action"]
        first, second = old["observation"], new["observation"]
        if same and first == second:
            continue
        if same and first and second and stable_observation(first) == stable_observation(second):
            # Verify the real replay, then keep the exact historical prefix shown to the original policy.
            session.replay_notes.append({"step": i, "kind": "duration_only", "actual": digest(second)})
            session.state.history[-1].content = old["tool_output"]
            if session.visible()[-1] == first:
                session.steps[-1] = copy.deepcopy(old)
                continue
        return {"reason": "prefix_replay_mismatch", "step": i, "expected": digest(old), "observed": digest(new)}
    return None


def record_trace(trace, label, parent, original, task, factory):
    trace.update(id=label, parent=parent, original=original, score=grade(task, trace["patch"], factory))
    return trace


def fresh(task, models, label, factory):
    with factory(task, "actor") as box:
        result = Session(task, models, box).rollout()
    return record_trace(result, label, None, "base", task, factory)


def repair_round(task, models, source, previous, label, factory, *, resume_approved=None):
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
        with factory(task, "actor") as box:
            session = Session(task, models, box)
            mismatch = replay(session, source, index - 1)
            if mismatch:
                return {**outcome, "status": "unreplayable", "detail": mismatch}
            tree = session.steps[-1]["tree"] if session.steps else box.initial_tree
            try:
                session.step(proposal)
            except FORMAT_ERRORS as exc:
                audit["invalid_native_action"] = type(exc).__name__
                continue
            audit["edit_scope"] = box.call("scope", before=tree)
            if not audit["edit_scope"]["ok"]:
                continue
            result = session.rollout()
        trace = record_trace(result, label, source["id"], source["original"], task, factory)
        return {**outcome, "status": "recovered" if trace["score"]["passed"] else "failed", "trace": trace}
    return {**outcome, "status": "no_admissible_step"}


def collect(task, models, folder, factory=fresh_box):
    # The caller holds the exclusive case lock and verifies the task/protocol identity.
    cached(folder / "controls.json", lambda: controls(task, factory))
    base = cached(folder / "base.json", lambda: fresh(task, models, "base", factory))
    groups = {k: [] for k in ("Solved", "Recovered", "Unrepaired", "Resampled")}
    if base["score"]["passed"]:
        groups["Solved"].append("base")
    else:
        for branch in range(1, REPAIR_RUNS + 1):
            current, previous = base, None
            for i in range(1, ROUNDS + 1):
                label = f"repair{branch}_round{i}"
                result = cached(folder / (label + ".json"), lambda: repair_round(
                    task, models, current, previous, label, factory))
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
            trace = cached(folder / (label + ".json"), lambda: fresh(task, models, label, factory))
            if trace["score"]["passed"]:
                groups["Resampled"].append(label)
    summary = {"id": task.id, "sets": groups, "observed_models_this_invocation": sorted(models.seen)}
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
