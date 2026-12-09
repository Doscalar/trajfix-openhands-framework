"""Save an already-solved prefix. Monitor only public tests previously observed in a rollout."""
import fcntl
import hashlib
import json
import shlex
import tempfile
from pathlib import Path

from box import fresh_box
from task import ROOT, digest, read, save, within
from verify import grade

NOTICE = ("[Continuation review] Use the public issue to decide which tracked changes belong in the final patch. "
          "When behavior changes, a maintained repository test may need a new expectation. "
          "Before reverting a tracked change, check what behavior it verifies. Clean up temporary experiments "
          "and verify the actual working tree you submit. A check from your earlier public test run is being monitored.")


def verified_checkpoint(task, source, count, directory, replay_session, factory=fresh_box, *, replay_policy="continuation"):
    directory = within(ROOT, directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"task": task.identity, "prefix": digest([source["header"], source["tools"], source["steps"][:count],
                [e for e in source.get("public_notices", []) if e["after_step"] <= count]]),
                "steps": count, "runtime": source.get("replay_resources", {})}
    from replay_contract import checked_contract
    contract = checked_contract(source, task, count)
    identity["replay_policy"] = replay_policy
    if contract:
        identity["recorded_state"] = contract["records"][count-1]["link"] if count else digest(contract["identity"])
    key = digest(identity)
    target = directory / key
    with (directory / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_dir():
            record = read(target / "receipt.json")
            score = read(target/"score.json")
            if (record["key"] != key or record["identity"] != identity or record["passed"] != score["passed"]
                    or hashlib.sha256((target/"candidate.patch").read_bytes()).hexdigest() != record["patch_sha256"]
                    or score.get("patch_sha256",record["patch_sha256"]) != record["patch_sha256"]):
                raise ValueError("Verified-prefix checkpoint changed")
            if record["passed"] and digest(read(target/"trajectory.json")) != record["trajectory_digest"]:
                raise ValueError("Verified-prefix trajectory changed")
            return record
        with replay_session() as (session, mismatch):
            if mismatch is None:
                trace = session.snapshot("verified_prefix")
                if trace["steps"] != source["steps"][:count]:
                    raise ValueError("Checkpoint is not the recorded public prefix")
                patch = trace["patch"]
                tree = trace["steps"][-1]["tree"] if count else session.box.initial_tree
        if mismatch is not None:
            # A portable code checkpoint can still be graded. It must never authorize continuation.
            from replay_contract import restore_code_state
            try:
                patch, tree = restore_code_state(task, source, count, factory)
            except (ValueError, OSError, KeyError, RuntimeError, TimeoutError) as exc:
                return {"passed":False,"replay_mismatch":mismatch,"code_state_error":str(exc)[:240]}
            parent = directory/"code_only"
            parent.mkdir(exist_ok=True)
            target = parent/key
            trace = None
            if target.is_dir():
                rec = read(target/"receipt.json")
                score = read(target/"score.json")
                ph = hashlib.sha256(patch.encode("utf8","surrogateescape")).hexdigest()
                if (rec["kind"]!="code_only" or rec["identity"]!=identity or rec["tree"]!=tree or
                        rec["patch_sha256"]!=ph or hashlib.sha256((target/"candidate.patch").read_bytes()).hexdigest()!=ph
                        or rec["passed"]!=score["passed"]):
                    raise ValueError("Cached code-only verification changed")
                return {**rec,"replay_mismatch":mismatch}
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage=Path(tmp)/"checkpoint";stage.mkdir()
            data=patch.encode("utf8","surrogateescape")
            (stage/"candidate.patch").write_bytes(data)
            score=grade(task,patch,factory,output=stage/"official")
            record={"key":key,"identity":identity,"passed":score["passed"],"patch_sha256":hashlib.sha256(data).hexdigest(),
                    "directory":str(target.relative_to(ROOT)),"tree":tree,"kind":"live_prefix" if trace is not None else "code_only"}
            save(stage/"score.json",score)
            if mismatch is not None:
                record["replay_mismatch"]=mismatch
            if record["passed"] and trace is not None:
                trace.update(id=key,original=source.get("original",source.get("id")),parent=source.get("id"),score=score)
                save(stage/"trajectory.json",trace)
                record["trajectory_digest"]=digest(trace)
            save(stage/"receipt.json",record)
            stage.rename(target)
        return record


class UnobservedPublicTest(ValueError):
    """The selected public test does not have a verified observation in this particular prefix."""


def evidenced_public_check(trace, count, spec):
    """The argv and each passing marker must already occur in the public prefix."""
    n = spec["source_step"]; argv = spec["argv"]; markers = spec["passed_lines"]
    if (type(n) is not int or n < 1 or not isinstance(argv,list) or not argv
            or not all(isinstance(w,str) and w and "\x00" not in w for w in argv)
            or not isinstance(markers,list) or not markers
            or not all(isinstance(m,str) and m.strip() and "\n" not in m for m in markers) or len(set(markers))!=len(markers)):
        raise ValueError("Invalid public-test evidence specification")
    if not 0 <= count <= len(trace["steps"]):
        raise ValueError("Invalid prefix length")
    if n > count:
        raise UnobservedPublicTest("The requested test has not yet been observed in the prefix")
    row=trace["steps"][n-1]
    fn=row["action"]["tool_calls"][0]["function"]
    if fn["name"]!="execute_bash":
        raise UnobservedPublicTest("Public test source is not a recorded shell action")
    lexer=shlex.shlex(json.loads(fn["arguments"])["command"],posix=True,punctuation_chars=";&|<>")
    lexer.whitespace_split=True
    words=list(lexer)
    starts={";","&&","||","|"}
    present=any(words[i:i+len(argv)]==argv and (i==0 or words[i-1] in starts) and
                (i+len(argv)==len(words) or words[i+len(argv)] in starts or
                 words[i+len(argv):i+len(argv)+2] in (["2",">&"],["2",">"],))
                for i in range(len(words)))
    if not present or not set(markers).issubset(set(row["tool_output"].splitlines())):
        raise UnobservedPublicTest("Requested command or passing test markers absent from the public prefix")
    return list(argv), list(markers)


class PublicRegressionWatch:
    def __init__(self, task, source, count, spec, directory, factory=fresh_box):
        self.task=task
        self.argv,self.markers=evidenced_public_check(source,count,spec)
        self.directory=within(ROOT,directory)
        self.factory=factory
        self.tree=None
        self.last_status=None
        self.events=[]

    def _check(self, session, tree):
        patch=session.box.call("export")["patch"]
        with self.factory(self.task,"verify") as box:
            if patch.strip():
                applied=box.call("apply",kind="public_candidate",patch=patch)
                if not applied["applied"]:
                    raise RuntimeError("Public test could not restore the working patch: "+applied["log"][-300:])
            if box.call("tree")["tree"]!=tree:
                raise RuntimeError("Public test checkout differs from the actor working tree")
            observed=box.call("test",argv=self.argv,pass_lines=self.markers)
        if observed["code"] in (124,126,127,137):
            raise RuntimeError("Public test runner unavailable or timed out: "+str(observed["code"]))
        # Presence is checked over the complete process output. The retained tail is for display only.
        missing=observed["missing_passing_markers"]
        return {"step":len(session.steps),"tree":tree,"argv":self.argv,"exit_code":observed["code"],
                "missing_passing_markers":missing,"passed":observed["code"]==0 and not missing,
                "log_tail":observed["log"],"log_bytes":observed["log_bytes"],"patch_sha256":hashlib.sha256(patch.encode("utf8","surrogateescape")).hexdigest()}

    def _record(self, result):
        self.events.append(result)
        save(self.directory/"checks.json",self.events)

    def attach(self, session):
        tree=session.box.call("tree")["tree"]
        record=self._check(session,tree)
        self._record(record)
        if not record["passed"]:
            # The recorded pass is no longer reproducible on this starting point.
            return False
        self.tree=tree;self.last_status=(True,())
        session.public_watch=self
        if session.steps[-1]["observation"] is not None:
            session.add_public_notice("continuation_review",NOTICE)
        return True

    def after_step(self, session, row):
        if row["tree"] == self.tree:
            return
        record=self._check(session,row["tree"])
        self._record(record)
        self.tree=row["tree"]
        status=(record["passed"],tuple(record["missing_passing_markers"]))
        prior=self.last_status;self.last_status=status
        if row["observation"] is None or status==prior:
            return
        command=shlex.join(self.argv)
        if record["passed"]:
            notice=f"[Public test check] The earlier repository tests pass again on this working tree: {command}"
        else:
            notice=(f"[Public test check] A repository test that passed earlier now regresses on this working tree. Command: {command}\n"
                    f"Exit code: {record['exit_code']}. Previously passing results missing: {record['missing_passing_markers']}\n"
                    +record["log_tail"][-1800:]+"\nCheck the working diff against the public issue before submitting.")
        session.add_public_notice("public_test",notice)
