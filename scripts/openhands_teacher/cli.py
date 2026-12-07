"""OpenHands teacher entry point. Inspect/help are offline; only collect uses models."""
import argparse
import fcntl
import importlib.metadata
import json
import os
import tempfile
import sys
from pathlib import Path

from task import (ACTION_SECONDS, FLASH, MAX_STEPS, PRO, PROPOSALS, REPAIR_RUNS, RESAMPLES, ROOT,
                  ROUNDS, SESSION_SECONDS, VERSION, Task, digest, exclusions, identifier, read, save, within)

GROUPS = ("Solved", "Recovered", "Unrepaired", "Resampled")
RESULTS = within(ROOT, "results/openhands_teacher")


def protocol():
    here = Path(__file__).resolve().parent
    sources = [p for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")]
    sources += [here / "isolate.sh", here.parent / "q3add36" / "inside.py"]
    native = here / "rebench_v21"
    sources += sorted(p for p in native.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".sh")
                      and not p.name.startswith("test_"))
    source_hash = digest([(str(p.relative_to(ROOT)), p.read_text()) for p in sources])
    return {"version": VERSION, "pipeline_sha256": source_hash,
            "openhands": importlib.metadata.version("openhands-ai"),
            "policy_and_diagnosis_and_correction": os.environ.get("TRAJFIX_TEACHER_MODEL", FLASH),
            "independent_auditor": os.environ.get("TRAJFIX_AUDITOR_MODEL", PRO),
            "native_tools": ["execute_bash", "str_replace_editor", "finish"],
            "initial_rollouts": 1, "independent_repair_runs": REPAIR_RUNS, "diagnosis_rounds_per_run": ROUNDS,
            "continuations_per_round": 1, "independent_resamples_per_initial_failure": RESAMPLES,
            "max_corrected_step_proposals": PROPOSALS, "total_steps_including_prefix": MAX_STEPS,
            "temperature": 1.0, "top_p": .95, "max_output_tokens": 32768, "request_retries": 10,
            "action_timeout_s": ACTION_SECONDS, "sandbox_session_s": SESSION_SECONDS}


def check_identity(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Inputs or protocol differ from the recorded run at {path}")
    else:
        save(path, data)


def collect_case(args):
    from models import Models
    from workflow import collect

    excluded = exclusions(within(ROOT, args.excluded_repos))
    task = Task.load(within(ROOT, args.task), excluded)
    run = within(RESULTS, identifier(args.run))
    run.mkdir(parents=True, exist_ok=True)
    with (run / "protocol.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        check_identity(run / "protocol.json", {**protocol(), "excluded_repo_set": digest(sorted(excluded))})
    folder = within(run / "cases", task.id)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "case.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        check_identity(folder / "identity.json", {"id": task.id, "repo": task.repo, "head": task.head,
                                                 "task_digest": task.identity})
        if (folder / "sets.json").exists():
            return read(folder / "sets.json")
        return collect(task, Models(), folder)


def export(args):
    from workflow import examples

    run = within(RESULTS, identifier(args.run))
    if not (run / "protocol.json").is_file():
        raise ValueError("Unknown teacher collection")
    with (run / "export.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        cases = sorted(p.parent for p in (run / "cases").glob("*/sets.json"))
        # A single immutable snapshot holds all four groups, even if collection continues.
        snapshot = digest([[p.name, read(p / "sets.json")["sets"]] for p in cases])
        parent = run / "exports"
        parent.mkdir(exist_ok=True)
        target = parent / snapshot
        if not target.exists():
            from shutil import rmtree
            tmp = Path(tempfile.mkdtemp(dir=parent))
            try:
                counts = {}
                for group in GROUPS:
                    count = 0
                    with (tmp / (group + ".jsonl")).open("w", encoding="utf8") as out:
                        for folder in cases:
                            for example in examples(folder, group):
                                out.write(json.dumps(example, ensure_ascii=True) + "\n")
                                count += 1
                    counts[group] = count
                save(tmp / "summary.json", {"cases": len(cases), "counts": counts})
                tmp.rename(target)
            finally:
                if tmp.exists():
                    rmtree(tmp)
        return {"path": str(target), **read(target / "summary.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    from rebench_v21 import entry
    entry.arguments(cmds)
    cmds.add_parser("inspect", help="show the offline collection protocol")
    cmds.add_parser("check", help="exercise a temporary synthetic repository offline")
    one = cmds.add_parser("collect", help="run or resume one explicitly provided training task")
    one.add_argument("--task", required=True, help="project-local prepared task JSON")
    one.add_argument("--excluded-repos", required=True, help="project-local Verified, Multilingual and Pro lists")
    one.add_argument("--run", required=True, help="new or matching collection identifier")
    emit = cmds.add_parser("export", help="export completed cases into the four JSONL training/control sets")
    emit.add_argument("--run", required=True)
    args = parser.parse_args()
    if args.command == "check":
        os.execvp("unshare", ["unshare", "-Urn", sys.executable, "-B", str(Path(__file__).with_name("test_offline.py"))])
    if args.command.startswith("v21-"):
        result = entry.run(args, protocol)
    elif args.command == "inspect":
        result = protocol()
    elif args.command == "collect":
        result = collect_case(args)
    else:
        result = export(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
