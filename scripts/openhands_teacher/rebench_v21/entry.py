"""Preparation and verification only. These entry points do not instantiate an agent or a model."""
import fcntl
import tempfile
import uuid
from pathlib import Path

from task import ROOT, Task, digest, read, save, within
from verify import controls, grade
from .profile import prepare
from .pool import allocation


def arguments(commands):
    p = commands.add_parser("v21-prepare", help="import one V2.1 row and its pinned native image")
    p.add_argument("--row", required=True, help="one JSON object from the pinned Hugging Face revision")
    p.add_argument("--repo-identity", help="project-local cached GitHub repository lookup")
    p.add_argument("--oci-layout", help="verified local OCI image layout, for an offline server")
    p.add_argument("--output", help="project-local path for the prepared task JSON")
    v = commands.add_parser("v21-verify", help="run a fixed patch or the empty/reference controls, without a teacher")
    v.add_argument("--task", required=True)
    which = v.add_mutually_exclusive_group(required=True)
    which.add_argument("--controls", action="store_true")
    which.add_argument("--patch", help="project-local candidate patch file")
    v.add_argument("--output", required=True, help="project-local verification artifacts directory")
    commands.add_parser("v21-plan", help="display the 400-task design; does not read or draw candidate rows")


def counts(task, result):
    summary = {"passed": result["passed"], "reason": result.get("reason"),
               "test_command_exit": result.get("test_command_exit")}
    states = result.get("tests", {})
    for k, names in (("fail_to_pass", task.f2p), ("pass_to_pass", task.p2p)):
        summary[k] = {"passed": sum(result[k].values()) if k in result else None, "total": len(names),
                      "observed": sum(states.get(n, {}).get("status") in ("PASSED", "FAILED", "SKIPPED", "ERROR")
                                      for n in names)}
    return summary


def run(args, protocol):
    if args.command == "v21-plan":
        return allocation()
    if args.command == "v21-prepare":
        return prepare(args.row, args.repo_identity, args.oci_layout, args.output)
    task = Task.load(within(ROOT, args.task), set())
    if not task.v21:
        raise ValueError("v21-verify requires a prepared SWE-rebench V2.1 task")
    patch = None if args.controls else within(ROOT, args.patch).read_bytes().decode("utf8", "surrogateescape")
    out = within(ROOT, args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = digest([task.identity, "controls" if args.controls else "candidate", patch, protocol()["pipeline_sha256"]])
    with out.with_name(out.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            fp = out / "summary.json"
            if fp.is_file() and read(fp)["identity"] == stamp:
                return read(fp)
            raise ValueError("Output already exists with different or incomplete inputs; choose a fresh output")
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".v21-check-") as tmp:
            stage = Path(tmp) / "logs"
            stage.mkdir()
            try:
                if args.controls:
                    full = controls(task, output=stage)
                    result = {kind: counts(task, record) for kind, record in full.items()}
                else:
                    result = {"candidate": counts(task, grade(task, patch, output=stage / "candidate"))}
                summary = {"instance_id": task.id, "image_digest": task.image_config["pinned_digest"],
                           "workdir": task.workdir, "log_parser": task.v21["log_parser"], "identity": stamp,
                           **result, "artifacts": str(out.relative_to(ROOT))}
                save(stage / "summary.json", summary)
            except Exception as exc:
                failed = out.with_name(out.name + ".failed-" + uuid.uuid4().hex[:10])
                save(stage / "error.json", {"reason": str(exc), "identity": stamp})
                stage.rename(failed)
                raise RuntimeError(f"{exc}; verifier diagnostics: {failed}") from exc
            stage.rename(out)
    return summary
