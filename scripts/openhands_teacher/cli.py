"""OpenHands teacher entry point. Inspect/help are offline; only collect uses models."""
import argparse
import fcntl
import importlib.metadata
import json
import os
import tempfile
import sys
from pathlib import Path

from replay_state import ISOLATION_PROFILE
from task import (ACTION_SECONDS, FLASH, MAX_STEPS, PRO, PROPOSALS, REPAIR_RUNS, RESAMPLES, ROOT,
                  ROUNDS, SESSION_SECONDS, SUBMISSION_RULE, VERSION, Task, digest, exclusions, identifier, read, save, within)

GROUPS = ("Solved", "Recovered", "Unrepaired", "Resampled")
RESULTS = within(ROOT, "results/openhands_teacher")


def protocol():
    here = Path(__file__).resolve().parent
    sources = [p for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")]
    sources += [here / "isolate.sh"]
    native = here / "rebench_v21"
    sources += sorted(p for p in native.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".sh")
                      and not p.name.startswith("test_"))
    source_hash = digest([(str(p.relative_to(ROOT)), p.read_text()) for p in sources])
    return {"version": VERSION, "submission_rule": SUBMISSION_RULE, "pipeline_sha256": source_hash, "actor_isolation":ISOLATION_PROFILE,
            "openhands": importlib.metadata.version("openhands-ai"),
            "policy_and_diagnosis_and_correction": os.environ.get("TRAJFIX_TEACHER_MODEL", FLASH),
            "independent_auditor": os.environ.get("TRAJFIX_AUDITOR_MODEL", PRO),
            "native_tools": ["execute_bash", "str_replace_editor", "finish"],
            "rollout_tool_policy":"upstream-fifo", "correction_tool_calls":1,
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
    profile = getattr(args,"replay_io_profile",None) or os.environ.get("TRAJFIX_REPLAY_IO_PROFILE","standard")
    if profile not in ("standard","build","deep-build"):raise ValueError("Invalid replay I/O profile")
    os.environ["TRAJFIX_REPLAY_IO_PROFILE"]=profile
    numeric=bool(getattr(args,"replay_python_rng",False) or os.environ.get("TRAJFIX_REPLAY_PYTHON_RNG")=="1")
    os.environ["TRAJFIX_REPLAY_PYTHON_RNG"]="1" if numeric else "0"
    stable=bool(getattr(args,"replay_stable_build",False) or os.environ.get("TRAJFIX_REPLAY_STABLE_BUILD")=="1")
    os.environ["TRAJFIX_REPLAY_STABLE_BUILD"]="1" if stable else "0"
    method = getattr(args,"method","paper")
    replay_policy = getattr(args,"replay_policy",None) or "continuation"
    protect = bool(getattr(args, "protect_passing_prefix", False))
    plan_path = getattr(args, "public_test_plan", None)
    if method=="paper" and (protect or plan_path or numeric or stable or getattr(args,"replay_policy",None) or getattr(args,"replay_io_profile",None)):
        raise ValueError("These optional replay/feedback experiments require --method enhanced")
    plans = read(within(ROOT, plan_path)) if plan_path else {}
    run = within(RESULTS, identifier(args.run))
    run.mkdir(parents=True, exist_ok=True)
    with (run / "protocol.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        settings = {**protocol(), "method":method, "excluded_repo_set": digest(sorted(excluded))}
        if method=="paper":
            from function_scope import RULE
            settings["correction_scope_rule"]=RULE
        settings["replay_io_profile"]=profile
        settings["replay_python_rng"]=numeric
        settings["replay_stable_build"]=stable
        settings["replay_policy"]=replay_policy if method=="enhanced" else "paper"
        if protect:
            settings["protect_passing_prefix"] = True
        if plan_path:
            settings["public_test_plan_sha256"] = digest(plans)
        check_identity(run / "protocol.json", settings)
    folder = within(run / "cases", task.id)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "case.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        check_identity(folder / "identity.json", {"id": task.id, "repo": task.repo, "head": task.head,
                                                 "task_digest": task.identity})
        check_identity(folder/"replay_input.json",{"task":str(within(ROOT,args.task).relative_to(ROOT)),"identity":task.identity})
        if (folder / "sets.json").exists():
            from replay_contract import verify_inventory
            data=read(folder/"sets.json");verify_inventory(folder,data)
            return data
        from paper_models import PaperModels
        models = PaperModels() if method=="paper" else Models()
        return collect(task,models,folder,protect_prefix=protect,public_check=plans.get(task.id),replay_policy=replay_policy,method=method)


def export(args):
    from workflow import examples

    run = within(RESULTS, identifier(args.run))
    if not (run / "protocol.json").is_file():
        raise ValueError("Unknown teacher collection")
    if (run / "superseded.json").is_file():
        raise ValueError("This superseded run is excluded from baseline exports; see superseded.json")
    with (run / "export.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        cases = sorted(p.parent for p in (run / "cases").glob("*/sets.json"))
        from replay_contract import verify_inventory
        for folder in cases:verify_inventory(folder,read(folder/"sets.json"))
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
    from replay_audit import arguments as replay_arguments
    replay_arguments(cmds)
    entry.arguments(cmds)
    cmds.add_parser("inspect", help="show the offline collection protocol")
    cmds.add_parser("check", help="exercise a temporary synthetic repository offline")
    one = cmds.add_parser("collect", help="run or resume one explicitly provided training task")
    one.add_argument("--task", required=True, help="project-local prepared task JSON")
    one.add_argument("--excluded-repos", required=True, help="project-local Verified, Multilingual and Pro lists")
    one.add_argument("--run", required=True, help="new or matching collection identifier")
    one.add_argument("--method",choices=("paper","enhanced"),default="paper",help="TrajFix paper procedure or the separately labelled extensions")
    one.add_argument("--replay-policy", choices=("continuation","exact"), help="enhanced replay comparison policy")
    one.add_argument("--replay-stable-build",action="store_true",help="opt in to commit-time, nonincremental Cargo and serial Rust tests in new actors only")
    one.add_argument("--replay-python-rng",action="store_true",help="opt-in per-rollout reproducible Python random/hash seeds in the actor only")
    one.add_argument("--replay-io-profile",choices=("standard","build","deep-build"),help="per-step writable-layer observation budget for this collection")
    one.add_argument("--protect-passing-prefix", action="store_true", help="checkpoint a prefix already verified before correction")
    one.add_argument("--public-test-plan", help="project-local JSON mapping issue IDs to previously observed public test evidence")
    existing = cmds.add_parser("repair-existing",help="two independent paper repairs of one original, officially failed rollout")
    existing.add_argument("--task",required=True)
    existing.add_argument("--source",required=True,help="original failed base.json")
    existing.add_argument("--excluded-repos",required=True)
    existing.add_argument("--run",required=True)
    emit = cmds.add_parser("export", help="export completed cases into the four JSONL training/control sets")
    emit.add_argument("--run", required=True)
    args = parser.parse_args()
    if args.command == "check":
        os.execvp("unshare", ["unshare", "-Urn", sys.executable, "-B", str(Path(__file__).with_name("test_offline.py"))])
    if args.command in ("replay-check","replay-restore-code"):
        from replay_audit import run as replay_audit
        result = replay_audit(args, protocol()["pipeline_sha256"])
    elif args.command.startswith("v21-"):
        result = entry.run(args, protocol)
    elif args.command=="repair-existing":
        from paper_run import run as repair_existing
        result=repair_existing(args,protocol,check_identity)
    elif args.command == "inspect":
        result = protocol()
    elif args.command == "collect":
        result = collect_case(args)
    else:
        result = export(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command=="replay-check" and args.require_live and (not result["nonempty"] or result["live_verified"]!=result["nonempty"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
