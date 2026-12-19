"""One private locator, OpenHands rollouts, stock Pro correction rounds and isolated grading."""
import hashlib
import json
import re
import time
from pathlib import Path

import paper_repair as paper
from paper_models import PaperModels
from replay_state import require_isolated_trace
from task import MAX_STEPS, digest, read, require_submission_rule, save
from tool_batches import checkpoint_tail, group_end, group_message
from verify import grade
from inputs import freeze


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked_score(task, trace):
    s = trace.get("score")
    if not s or type(s.get("passed")) is not bool or s.get("submitted") is False:
        raise ValueError("Missing official verdict")
    patch = hashlib.sha256(trace["patch"].encode("utf8", "surrogateescape")).hexdigest()
    if s.get("reason") == "private_test_patch_does_not_apply":
        raise RuntimeError("Verifier could not apply its own test patch")
    if hasattr(task, "gym"):
        if (s.get("task") != task.id or s.get("task_digest") != task.identity
                or s.get("patch_sha256") != patch or s.get("observed_head") != task.head
                or not s.get("checkout_valid") or s.get("image") != task.gym["image_name"]
                or s.get("upstream") != task.gym["revision"] or s.get("test_command") != task.gym["test_cmd"]):
            raise ValueError("Invalid Gym receipt")
        if s.get("reason") != "invalid_candidate_patch" and (
                s.get("native_reward") != int(s["passed"]) or set(s["fail_to_pass"]) != set(task.f2p)
                or set(s["pass_to_pass"]) != set(task.p2p) or s.get("log_parser") != task.gym["parser"]):
            raise ValueError("Incomplete Gym verdict")
    if task.v21:
        if (s.get("task") != task.id or s.get("task_digest") != task.identity or
                s.get("observed_head") != task.head or not s.get("checkout_valid") or
                s.get("image") != task.v21["image_name"] or s.get("test_command") != task.v21["test_cmd"] or
                s.get("patch_sha256") != patch):
            raise ValueError("Official task, checkout, command, image or patch mismatch")
        if s.get("reason") != "invalid_candidate_patch":
            if (s.get("native_reward") != int(s["passed"]) or s.get("log_parser") != task.v21["log_parser"] or
                    set(s["fail_to_pass"]) != set(task.f2p) or set(s["pass_to_pass"]) != set(task.p2p)):
                raise ValueError("Incomplete native score")
        elif s["passed"]:
            raise ValueError("An invalid patch cannot pass")
    return s


def validate(task, trace):
    """Accept only original isolated Pro records. Never change the archive's public steps."""
    if (trace.get("id") != "base" or trace.get("original") != "base" or trace.get("parent") is not None
            or trace.get("public_notices") or trace.get("stop") not in ("finish", "step_limit", "format_limit")):
        raise ValueError("Expected an original, unassisted OpenHands base.json")
    require_isolated_trace(trace)
    active = task.experiment_trace(trace)
    require_submission_rule(active["header"])
    steps = active["steps"]
    if len(steps) > MAX_STEPS or not trace.get("tools"):
        raise ValueError("Malformed steps or tools")
    i = 0
    while i < len(steps):
        end = group_end(steps, i, len(steps))
        group_message(steps[i:end])
        i = end
    for i, step in enumerate(steps):
        terminal = trace["stop"] == "finish" and i == len(steps)-1
        if ((step["observation"] is None) != terminal or
                (step["action"]["tool_calls"][0]["function"]["name"] == "finish") != terminal):
            raise ValueError("Incorrect finish boundary")
    if active["stop"] == "finish":
        if not steps:
            raise ValueError("Empty submission")
        if not checked_score(task, active)["passed"]:
            active = paper.original_failure(task, active)
    return active


def rotate_incomplete(folder):
    p = folder/"official"
    if p.is_dir() and not (p/"outcome.json").is_file():
        p.rename(folder/("incomplete-grading-" + str(time.time_ns())))


def control_pair(task, folder):
    """Optional code/environment check, without model calls."""
    for label, patch, wanted in [("empty", "", False), ("gold", task.gold, True)]:
        p = folder/label
        freeze(p/"input.json", {"task": task.identity, "patch": digest(patch)})
        rotate_incomplete(p)
        final = p/"official/outcome.json"
        score = read(final) if final.exists() else grade(task, patch, output=p/"official")
        if not final.exists():
            save(final, score)
        checked_score(task, {"score": score, "patch": patch})
        if score["passed"] != wanted or score.get("reason"):
            raise RuntimeError("Unqualified control: " + task.id + "/" + label)


def compact(s, limit):
    return s if len(s) <= limit else s[:limit*2//3] + "\n[... clipped ...]\n" + s[-limit//3:]


def locate(task, source, folder):
    """Read-only private diagnostics. The actor receives only the integer fork position."""
    path = folder/"anchors.json"
    freeze(folder/"input.json", {"task": task.identity, "trace": digest(source)})
    if path.is_file():
        return read(path)
    history = []
    for i, row in enumerate(source["steps"], 1):
        a = row["action"]
        item = dict(step=i, action=compact(json.dumps(a["tool_calls"], ensure_ascii=False), 4800),
                    public_text=compact(a.get("content") or "", 700),
                    observation=compact((row["observation"] or {}).get("content", ""), 2000),
                    tree_changed=(i > 1 and row["tree"] != source["steps"][i-2]["tree"]),
                    plan_context=compact(a.get("reasoning_content") or "", 4600))
        if "batch_start" in row:
            item["batch_start"] = row["batch_start"]
        history.append(item)
    payload = dict(issue=task.issue, root=task.workdir, reference_diff=task.gold,
                   test_diff=task.test_patch, failed_patch=compact(source["patch"], 20000),
                   original_history=history)
    ctx = [{"role": "system", "content": Path(__file__).with_name("anchors.txt").read_text(encoding="utf8")},
           {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    models = PaperModels()
    models.begin_round(folder)
    anchors = {}
    if len(history) >= 2:
        for _ in range(3):
            raw = models.complete("anchors", ctx)
            try:
                a = json.loads(re.sub(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$", "", raw, flags=re.I))
                h, j, k = (a[z]["step"] for z in "hjk")
                if (all(type(idx) is int for idx in (h, j, k)) and 1 < h <= j <= k <= len(history)
                        and all(isinstance(a[z]["event"], str) and a[z]["event"].strip() for z in "hjk")):
                    anchors = {z: a[z] for z in "hjk"}
                    break
            except (TypeError, KeyError, ValueError):
                pass
            ctx = ctx[:2] + [{"role":"user", "content":"Output valid compact JSON as instructed. "
                              "Use numbered steps from this recorded trajectory; 1 < h <= j <= k."}]
    save(path, anchors)
    return anchors


class Engine:
    def __init__(self, task, case):
        self.task = task
        self.case = case

    def trace(self, result):
        p = self.case/result["trace"]
        if sha(p) != result["trace_sha"]:
            raise ValueError("Changed trajectory: " + str(p))
        return read(p)

    def stage(self, folder, trace, state, parent=None):
        goal = folder/"trajectory.json"
        finish = trace["stop"] == "finish"
        if trace.get("public_notices") or len(trace["steps"]) > MAX_STEPS:
            raise ValueError("Unexpected intervention or extra steps")
        require_submission_rule(trace["header"])
        if (trace["header"][1]["content"] != self.task.public_prompt() or
                [r["role"] for r in trace["header"]] != ["system", "user"]):
            raise ValueError("Unexpected rollout header")
        if finish and (not trace["steps"] or trace["steps"][-1]["observation"] is not None
                       or trace["steps"][-1]["action"]["tool_calls"][0]["function"]["name"] != "finish"):
            raise ValueError("Missing terminal tool")
        s = checked_score(self.task, trace) if finish else None
        data = trace["patch"].encode("utf8", "surrogateescape")
        patch = folder/"candidate.patch"
        if not patch.exists():
            patch.write_bytes(data)
        if patch.read_bytes() != data:
            raise ValueError("Stored patch does not match trajectory")
        if s:
            freeze(folder/"official/outcome.json", s)
        freeze(goal, trace)
        rel = str(goal.relative_to(self.case))
        result = dict(phase=folder.name, stop=trace["stop"], steps=len(trace["steps"]),
                      passed=s["passed"] if s else None, state=state, trace=rel, trace_sha=sha(goal),
                      source_sha=parent, patch_sha=sha(patch), reason=(s or {}).get("reason"),
                      policy=trace.get("policy_model"))
        for group in ("fail_to_pass", "pass_to_pass"):
            tests = (s or {}).get(group)
            if tests is not None:
                result[group] = [sum(tests.values()), len(tests)]
        return result

    def initial(self):
        raw = self.case/"archive.json"
        folder = self.case/"base"
        if not raw.is_file():
            return self.rollout(folder, None, None)
        active = validate(self.task, read(raw))
        result = self.stage(folder, active, "archived")
        result["archive_sha"] = sha(raw)
        return result

    def rollout(self, folder, base, start, *, checkpoint=None):
        """Fresh draw or true fork. Only a restart restores a partly consumed tool queue."""
        parent = base["trace_sha"] if base else None
        k = start - 1 if base else 0
        if base and not 0 < k < base["steps"] + int(checkpoint is not None):
            raise ValueError("Invalid rollback position")
        freeze(folder/"origin.json", {"task": self.task.identity, "source": parent, "keep": k})
        current = folder/"trajectory.json"
        if current.exists():
            trace = read(current)
        else:
            source = self.trace(base) if base else None
            seq = list(source["steps"][:k]) if base else []
            prior = sorted((folder/"actions").glob("*.json"))
            for n, p in enumerate(prior, k+1):
                if p.stem != f"{n:04}":
                    raise ValueError("Missing saved action")
                seq.append(read(p)["row"])
            material = dict(source or {}, steps=seq)
            if prior:
                material.pop("replay_contract", None)
                material["replay_resources"] = read(folder/"runtime.json")
            models = PaperModels()
            models.begin_round(folder)
            with paper.actor(self.task, material if seq else None, len(seq)) as box:
                session = paper.RolloutSession(self.task, models, box)
                if seq:
                    mismatch = paper.replay_prefix(session, material, len(seq),
                                resume_tail=checkpoint_tail(folder, seq) if prior else None)
                    if mismatch:
                        raise paper.PrefixMismatch(mismatch)
                    if session.steps != seq or (not prior and session.agent.pending_actions):
                        raise ValueError("Fork prefix or pending queue changed")
                if base and (session.header != source["header"] or session.tools != source["tools"]):
                    raise ValueError("Actor differs from archived runtime")
                if not prior:
                    if checkpoint is not None and box.call("context_fingerprint") != checkpoint:
                        raise paper.PrefixMismatch({"step":k,"reason":"context_state_changed"})
                    save(folder/"runtime.json", box.replay_resources)
                session.output_dir = folder
                trace = session.rollout()
            trace.update(id="base", original="base", parent=None)
            if base and trace["steps"][:k] != source["steps"][:k]:
                raise ValueError("Original prefix changed")
            save(current, trace)
        if trace["stop"] == "finish" and not trace.get("score"):
            rotate_incomplete(folder)
            trace = paper.conclude(self.task, folder, trace, paper.fresh_box)
            save(current, trace)
        state = ("passed" if trace["score"]["passed"] else "failed") if trace["stop"] == "finish" else trace["stop"]
        return self.stage(folder, trace, state, parent)

    def repair(self, folder, source, previous):
        """Same private diagnosis, audit, single-function check and executor in every arm."""
        src = self.trace(source)
        parent = source["trace_sha"]
        prior = None
        if previous:
            prior = read(self.case/Path(previous["trace"]).parent/"round.json")["diagnosis"]
        else:
            src = paper.original_failure(self.task, src)
        freeze(folder/"origin.json", {"task": self.task.identity, "source": parent, "previous": prior})
        path = folder/"round.json"
        if not path.is_file():
            rotate_incomplete(folder)
            result = paper.round_once(self.task, PaperModels(), src, prior, folder.name, folder,
                                      check_execution=True)
            if result.get("status") == "replay_environment_error":
                raise paper.PrefixMismatch(result["detail"])
            # The trace file is canonical. A metadata-only round avoids another large copy.
            if "trace" in result:
                save(folder/"trajectory.json", result.pop("trace"))
            save(path, result)
        result = read(path)
        state = result["status"]
        if result["source"] != src["id"]:
            raise ValueError("Wrong repair parent")
        step = (result.get("diagnosis") or {}).get("error_step")
        if prior and step is not None and step <= prior["error_step"]:
            raise ValueError("Round two moved behind the protected correction")
        goal = folder/"trajectory.json"
        if goal.exists():
            trace = read(goal)
            proof = result["correction_scope"]
            if (not proof["ok"] or proof["file_count"] > 1 or proof["function_count"] > 1
                    or result["audit"][-1]["verdict"] != "NATURAL"
                    or trace["steps"][:step-1] != src["steps"][:step-1]
                    or trace["steps"][step-1]["action"] != result["accepted"]
                    or trace["header"] != src["header"]):
                raise ValueError("Correction lineage or scope mismatch")
            rec = self.stage(folder, trace, state if trace["stop"] == "finish" else trace["stop"], parent)
        else:
            if state in ("failed", "recovered", "rollout_format_exhausted"):
                raise ValueError("Repair missing its trajectory")
            rec = dict(phase=folder.name, stop=None, passed=None, state=state, source_sha=parent)
        return dict(rec, error_step=step, proposals=len(result["audit"]),
                    files=(result.get("correction_scope") or {}).get("files", []))
