"""Bind one experiment and resume immutable (suite, task, arm, trial) predictions and scores."""
import contextlib
import hashlib
import os
import tempfile
import uuid
from pathlib import Path

from assets import SOURCES
from benchmarks import Benchmark, PRO_BUNDLE_SHA, SWEBENCH_VERSION
from environment import image_for
from eval_common import CONTEXT, HERE, LIMIT, OH_PY, OUT, PROTOCOL, Q3, ROOT, TRAIN_SHA, TRIALS
from eval_common import atomic, digest, ident, lock, read, sha, summarize, weights
from official_grade import grade
from transport import Peer


def bind_file(path, value):
    with lock(path.with_suffix(".lock")):
        if path.is_file():
            if read(path) != value:
                raise ValueError("Run identity changed: " + str(path))
        else:
            atomic(path, value)


def method():
    used = [p for p in HERE.glob("*.py") if not p.name.startswith("test")]
    used += [Q3 / (n + ".py") for n in ("actor_native", "box", "inside", "protocol", "native_response", "sft_manifest")]
    used += [ROOT / "scripts/openhands_teacher" / p for p in
             ("worker.py", "box.py", "isolate.sh", "rebench_v21/images.py")]
    return digest({str(p.relative_to(ROOT)): sha(p) for p in sorted(used)})


def bind_run(root, manifest, arm):
    selected, ck = weights(manifest, arm)
    fixed = {"protocol": PROTOCOL, "code_sha256": method(), "training_pool": selected.get("training_pool_sha256",TRAIN_SHA),
             "train_manifest_sha256": selected["manifest_sha256"], "splits": SOURCES,
             "pro_harness_sha256": PRO_BUNDLE_SHA, "swebench": SWEBENCH_VERSION,
             "trials": list(TRIALS), "max_steps": LIMIT, "context": CONTEXT, "temperature": 1, "top_p": .95}
    # JSON normalizes tuples when read back.
    fixed["splits"] = {k: list(v) for k, v in SOURCES.items()}
    bind_file(root / "experiment.json", fixed)
    arm_dir = root / "arms" / selected["arm"]
    identity = {**selected, "experiment_sha256": digest(fixed)}
    bind_file(arm_dir / "weights.json", identity)
    return arm_dir, identity, ck


def trial_key(binding, bench, instance_id, trial):
    return {"binding_sha256": digest(binding), "benchmark": bench.suite, "benchmark_sha256": bench.signature,
            "instance_id": instance_id, "trial": trial}


def load_prediction(folder, key):
    item = read(folder / "prediction.json")
    if item["key"] != key or sha(folder / "model.patch") != item["patch_sha256"]:
        raise ValueError("Stored patch or trial identity differs: " + str(folder))
    return item


def score_record(folder, key, expected_image=None):
    if not (folder / "score.json").is_file():
        return None
    prediction = load_prediction(folder, key)
    if expected_image is not None and prediction["image_digest"] != expected_image:
        raise ValueError("Trial used a different image from the experiment: " + str(folder))
    score = read(folder / "score.json")
    if (score["key"] != key or score["patch_sha256"] != prediction["patch_sha256"] or
            score["image_digest"] != prediction["image_digest"] or type(score["resolved"]) is not bool):
        raise ValueError("Score is not bound to this prediction: " + str(folder))
    return {"instance_id": key["instance_id"], "trial": key["trial"], "resolved": score["resolved"]}


def episode(folder, key, bench, public, image, generate, judge):
    with lock(folder / "trial.lock", blocking=False) as acquired:
        if not acquired or score_record(folder, key) is not None:
            return
        if not (folder / "prediction.json").is_file():
            result = generate(public, image, key["trial"])
            patch = result.pop("patch").encode("utf8", "surrogateescape")
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
                out.write(patch)
            os.replace(out.name, folder / "model.patch")
            atomic(folder / "prediction.json", {"key": key, **result, "patch_sha256": hashlib.sha256(patch).hexdigest(),
                                               "image_digest": image["digest"]})
        pred = load_prediction(folder, key)
        if pred["image_digest"] != image["digest"]:
            raise ValueError("Prediction and scoring images differ")
        stage = folder / ("judge-" + uuid.uuid4().hex)
        stage.mkdir()
        patch = (folder / "model.patch").read_bytes().decode("utf8", "surrogateescape")
        result = judge(bench, public, image, patch, stage)
        if type(result.get("resolved")) is not bool:
            raise ValueError("Official scorer did not produce a final result")
        atomic(folder / "score.json", {"key": key, **result, "patch_sha256": pred["patch_sha256"],
                                       "image_digest": image["digest"], "evidence": stage.name})


def run(args):
    root = OUT / ident(args.run_id)
    arm_dir, binding, checkpoint = bind_run(root, args.manifest, args.arm)
    shard, shards = args.shard
    with contextlib.ExitStack() as stack:
        actor = None
        def generate(public, image, trial):
            nonlocal actor
            if actor is None:
                logs = arm_dir / "workers"
                logs.mkdir(exist_ok=True)
                stream = stack.enter_context((logs / (uuid.uuid4().hex + ".log")).open("w"))
                actor = Peer([str(OH_PY), "-B", str(HERE / "actor.py")], stderr=stream, own_group=True)
                stack.callback(actor.close)
                actor.call({"init": {"binding": binding, "checkpoint": str(checkpoint) if checkpoint else None}})
            return actor.call({"public": public, "image": image, "trial": trial})
        for suite in args.bench:
            bench = Benchmark(suite)
            for pos, issue in enumerate(sorted(bench.rows)):
                if pos % shards != shard:
                    continue
                case = arm_dir / suite / issue
                jobs = [(case / str(t), trial_key(binding, bench, issue, t)) for t in TRIALS]
                if all(score_record(folder, key) is not None for folder, key in jobs):
                    continue
                public = bench.public(issue)
                try:
                    with image_for(public) as image:
                        bind_file(root / "images" / suite / (issue + ".json"),
                                  {"image": public["image"], "digest": image["digest"]})
                        for folder, key in jobs:
                            episode(folder, key, bench, public, image, generate, grade)
                except Exception as exc:
                    atomic(case / "last_error.json", {"type": type(exc).__name__, "error": str(exc)[:1200]})
                    raise


def report(root, arm, bench):
    fixed = read(root / "experiment.json")
    folder = root / "arms" / arm
    binding = read(folder / "weights.json")
    if binding["arm"] != arm or binding["experiment_sha256"] != digest(fixed):
        raise ValueError("Mismatched run/weights identity")
    with lock(folder / bench.suite / "summary.lock"):
        return summarize_arm(root, folder, arm, binding, bench)


def summarize_arm(root, folder, arm, binding, bench):
    ids = sorted(bench.rows)
    records = []
    for issue in ids:
        pin = None
        for t in TRIALS:
            trial = folder / bench.suite / issue / str(t)
            if not (trial / "score.json").is_file():
                continue
            if pin is None:
                pin = read(root / "images" / bench.suite / (issue + ".json"))["digest"]
            outcome = score_record(trial, trial_key(binding, bench, issue, t), pin)
            if outcome is not None:
                records.append(outcome)
    summary = {"arm": arm, "benchmark": bench.suite, "weights": binding, **summarize(ids, records)}
    atomic(folder / bench.suite / "summary.json", summary)
    return summary
