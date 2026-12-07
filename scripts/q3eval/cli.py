"""Four independent OpenHands trials for each task in the three released test splits."""
import argparse
import json
import os
from pathlib import Path

from assets import SOURCES
from benchmarks import Benchmark
from environment import image_state, pinned
from eval_common import ARMS, CONTEXT, LIMIT, OUT, TRAIN_SEAL, TRAIN_SHA, TRIALS, ident, sha, weights
from experiment import report, run


def shard(value):
    try:
        idx, size = map(int, value.split("/"))
        if 0 <= idx < size:
            return idx, size
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected a zero-based shard I/N with 0 <= I < N")


def benchmarks(parser):
    parser.add_argument("--bench", nargs="+", choices=list(SOURCES), default=["verified"],
                        help="default: verified; multilingual and pro require explicit selection")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    plan = cmd.add_parser("plan", help="list task/trial counts without creating an experiment")
    benchmarks(plan)
    check = cmd.add_parser("check", help="verify all pinned inputs and official grader definitions offline")
    benchmarks(check)
    check.add_argument("--manifest", help="also verify a completed new-training checkpoint against this manifest")
    check.add_argument("--arm", default="Solved")
    launch = cmd.add_parser("run", help="run/resume an explicitly selected checkpoint")
    benchmarks(launch)
    launch.add_argument("--manifest", required=True)
    launch.add_argument("--arm", required=True, choices=[*ARMS, "B", "C", "A"])
    launch.add_argument("--run-id", default="external400-v1", type=ident)
    launch.add_argument("--shard", type=shard, default=(0, 1))
    launch.add_argument("--gpu", type=int, default=0, help="one visible physical GPU per worker")
    stats = cmd.add_parser("report", help="write per-arm, per-benchmark summary.json and print rates")
    benchmarks(stats)
    stats.add_argument("--run-id", default="external400-v1", type=ident)
    stats.add_argument("--arm", action="append", choices=[*ARMS, "B", "C", "A"])
    image_list = cmd.add_parser("images", help="list official image tags and offline cache availability as JSONL")
    benchmarks(image_list)
    image_list.add_argument("--shard", type=shard, default=(0, 1))
    img = cmd.add_parser("import-image", help="bind a project-local offline OCI layout to one official task tag")
    img.add_argument("--bench", required=True, choices=list(SOURCES))
    img.add_argument("--instance", required=True, type=ident)
    img.add_argument("--digest", required=True)
    img.add_argument("--layout", required=True)
    args = parser.parse_args(argv)
    if args.command == "import-image":
        b = Benchmark(args.bench)
        print(json.dumps(pinned(b.public(args.instance), args.digest, Path(args.layout))))
        return
    if len(set(args.bench)) != len(args.bench):
        parser.error("Duplicate benchmark")
    if args.command == "images":
        idx, size = args.shard
        for suite in args.bench:
            bench = Benchmark(suite)
            for pos, iid in enumerate(sorted(bench.rows)):
                if pos % size == idx:
                    print(json.dumps({"suite": suite, "instance_id": iid, **image_state(bench.public(iid))}))
        return
    if args.command in ("plan", "check"):
        if sha(TRAIN_SEAL) != TRAIN_SHA:
            raise ValueError("Frozen 400-task training pool digest differs")
        result = []
        for suite in args.bench:
            bench = Benchmark(suite)
            result.append(bench.check() if args.command == "check" else
                          {"suite": suite, "tasks": len(bench.rows), "trials": len(bench.rows) * len(TRIALS)})
        data = {"benchmarks": result, "trials_per_arm": sum(r["trials"] for r in result),
                "rollouts_per_task": 4, "max_steps": LIMIT, "max_context": CONTEXT,
                "training_pool_sha256": TRAIN_SHA, "available_training_arms": list(ARMS)}
        if args.command == "check" and args.manifest:
            data["checkpoint"] = weights(args.manifest, args.arm)[0]
        print(json.dumps(data, indent=2))
        return
    if args.command == "run":
        if args.gpu < 0:
            parser.error("GPU index must be nonnegative")
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
        run(args)
    root = OUT / args.run_id
    if args.command == "run":
        arms = [args.arm]
    elif args.arm:
        arms = args.arm
    elif (root / "arms").is_dir():
        arms = sorted(p.name for p in (root / "arms").iterdir() if p.is_dir())
    else:
        arms = list(ARMS)
    arms = list(dict.fromkeys({"B": "Solved", "C": "Solved+Recovered"}.get(a, a) for a in arms))
    print("arm\tbenchmark\tscored/expected\tAvg@4\tPass@4")
    for suite in args.bench:
        b = Benchmark(suite)
        for arm in arms:
            if not (root / "arms" / arm / "weights.json").is_file():
                print(arm, suite, f"0/{len(b.rows) * len(TRIALS)}", "pending", "pending", sep="\t")
                continue
            s = report(root, arm, b)
            rates = [f"{s[k]:.2f}%" if s["complete"] else "pending" for k in ("avg_at_4_pct", "pass_at_4_pct")]
            print(arm, suite, f"{s['scored_trials']}/{s['expected_trials']}", *rates, sep="\t")


if __name__ == "__main__":
    main()
