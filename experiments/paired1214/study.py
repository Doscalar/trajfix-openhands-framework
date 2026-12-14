"""Paired large-cohort study. Entry point is run.sh in this directory."""
import argparse
import concurrent.futures
import fcntl
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"scripts/openhands_teacher"))
from task import digest, identifier, read, save, within
from cli import protocol
import design
import inputs
import report


def settings(args, manifest):
    cfg = protocol()
    cfg.update(experiment="paired1214", manifest=digest(manifest), initial_rollouts="archived or 1",
               independent_repair_runs=3, independent_resamples_per_initial_failure=3,
               subset_size=args.sample, seed=args.seed, fixed_gap=args.gap,
               source=digest([(p.name, p.read_text()) for p in sorted(HERE.iterdir())
                              if p.suffix in (".py", ".sh", ".txt") and not p.name.startswith("test")]),
               submission_required=True, executable_correction=True, training_runs=0)
    return cfg


def record(folder, name, produce):
    path = folder/name
    if not path.is_file():
        save(path, produce())
    return read(path)


def run_group(case, engine, base, group, positions):
    for i, start in enumerate(positions, 1):
        d = case/group/str(i)
        inputs.freeze(d/"branch.json", {"base":base["trace_sha"], "start":start, "group":group})
        if group not in ("trajfix", "resample") and start is None:
            inputs.freeze(d/"result.json", dict(mode=group, start=None, first=None, rounds=[],
                          success=False, winner=None, status="no_anchor"))
        else:
            record(d, "result.json", lambda: design.execute(engine, d, base, group, start))


def experiment(case, engine, base, positions, stage):
    """Groups reused across experiments have exactly one result and one set of receipts."""
    if stage == 1:
        for group in ("resample", "trajfix", "hjk"):
            run_group(case, engine, base, group, positions.get(group, [None]*3))
    elif stage == 2:
        for group in report.ABLATIONS:
            run_group(case, engine, base, group, positions.get(group, [None]*3))
    else:
        for i in ("1", "2", "3"):
            main = read(case/"hjk"/i/"result.json")
            if main["first"] and design.eligible(main["first"]):
                d = case/"paired_old"/i
                inputs.freeze(d/"pair.json", {"t0":base["trace_sha"], "t1":main["first"]["trace_sha"]})
                record(d, "result.json", lambda: design.matched(engine, d, base, main))


def process(out, manifest, cfg, item, stage):
    from engine import Engine, locate
    case = out/"cases"/item["id"]
    engine = Engine(inputs.restore(out, manifest, item), case)
    base = record(case, "initial.json", engine.initial)
    if not design.eligible(base):
        return
    engine.trace(base)
    if stage == 0:
        return
    anchors = locate(engine.task, engine.trace(base), case/"locator")
    plan = design.starts(anchors, item["id"], cfg["seed"], cfg["fixed_gap"]) if anchors else {}
    inputs.freeze(case/"positions.json", plan)
    experiment(case, engine, base, plan, stage)


def parallel(out, manifest, cfg, items, stage, workers):
    """Parallelize by issue. A failure stops new scheduling, never counts as a model result."""
    iterator = iter(items)
    def submit():
        item = next(iterator, None)
        if item:
            future = pool.submit(process, out, manifest, cfg, item, stage)
            active[future] = item["id"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        for _ in range(min(workers, len(items))):
            submit()
        finished = 0
        while active:
            done, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            for job in done:
                name = active.pop(job)
                if job.exception():
                    err = type(job.exception()).__name__
                    save(out/"interruption.json", {"stage":stage, "task":name, "type":err})
                    print(f"Interrupted stage {stage} on {name} ({err}). Resume with the same run ID.",
                          file=sys.stderr, flush=True)
                    job.result()
                finished += 1
                print(f"[{stage}] {finished}/{len(items)} {name}", flush=True)
            for _ in done:
                submit()


def run(out, manifest, cfg, args):
    from worker_mounts import package_paths
    for key in ("TRAJFIX_TEACHER_BASE_URL", "TRAJFIX_TEACHER_API_KEY"):
        if not os.environ.get(key):
            raise ValueError("Set " + key + " in the environment")
    package_paths("actor")
    package_paths("verify")
    tasks = manifest["tasks"]
    parallel(out, manifest, cfg, tasks, 0, args.workers)
    failed = [r for r in tasks if design.eligible(read(out/"cases"/r["id"]/"initial.json"))]
    subset = design.stratified(failed, cfg["subset_size"], cfg["seed"])
    inputs.freeze(out/"cohort.json", {"failures":[r["id"] for r in failed], "subset":subset})
    print(f"Frozen: {len(tasks)} tasks, {len(failed)} failures, {len(subset)} ablation/pairing tasks.")
    ids = set(subset)
    for stage in (1, 2, 3):
        if stage not in args.experiments:
            continue
        group = failed if stage == 1 else [r for r in failed if r["id"] in ids]
        parallel(out, manifest, cfg, group, stage, args.workers)
        inputs.freeze(out/f"stage{stage}.json", {"tasks":[r["id"] for r in group]})
    report.generate(out)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "report", "status"))
    parser.add_argument("--run", required=True, type=identifier)
    parser.add_argument("--dataset", type=Path, help="Prepared task directory, task.json, JSONL or V2.1 Parquet")
    parser.add_argument("--bases", type=Path, help="Archived base.json directory. Strict one-to-one matching")
    parser.add_argument("--identities", type=Path, help="Repository identity JSON for raw V2.1 rows")
    parser.add_argument("--images", type=Path, help="External unpacked V2.1 images cache")
    parser.add_argument("--pull-images", action="store_true", help="Allow registry downloads of pinned images")
    parser.add_argument("--controls", action="store_true", help="Verify empty/gold patches during check")
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--sample", type=positive, help="Shared language-stratified subset for 2 and 3")
    parser.add_argument("--gap", type=positive, help="Fixed rollback distance, default 5")
    parser.add_argument("--seed", type=int, help="Subset and random fork seed, default 1214")
    parser.add_argument("--workers", type=positive, default=2, help="Concurrent issues")
    parser.add_argument("--experiments", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    args = parser.parse_args()
    os.umask(0o077)
    out = within(ROOT/"results/paired1214", args.run)
    if args.command == "status":
        if not out.is_dir():
            parser.error("No such run")
        report.status(out)
        return
    if args.command != "check" and not (out/"protocol.json").exists():
        parser.error("Run check first")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "report":
            report.generate(out)
            return
        if args.command == "check":
            if not args.dataset:
                parser.error("check requires --dataset")
            args.seed = 1214 if args.seed is None else args.seed
            args.sample, args.gap = args.sample or 200, args.gap or 5
            from engine import validate, control_pair
            manifest = inputs.prepare(args, out, validate, control_pair)
            cfg = settings(args, manifest)
            inputs.freeze(out/"protocol.json", cfg)
            n = len(manifest["tasks"])
            archived = sum(bool(i["base_sha"]) for i in manifest["tasks"])
            print(f"Checked {n} tasks ({archived} archived, {n-archived} require an initial rollout). "
                  f"No paid calls. Prepared {out}")
            return
        if args.dataset or args.bases or args.images or args.identities or args.limit or args.pull_images or args.controls:
            parser.error("Supply dataset and preparation options only to check")
        if args.sample is not None or args.seed is not None or args.gap is not None:
            parser.error("Sampling options are frozen during check")
        cfg = read(out/"protocol.json")
        manifest = read(out/"inputs.json")
        args.sample, args.seed, args.gap = cfg["subset_size"], cfg["seed"], cfg["fixed_gap"]
        inputs.freeze(out/"protocol.json", settings(args, manifest))
        if 1 not in args.experiments and not (out/"stage1.json").exists():
            parser.error("Experiments 2 and 3 reuse experiment 1. Run 1 first or include it.")
        run(out, manifest, cfg, args)


if __name__ == "__main__":
    main()
