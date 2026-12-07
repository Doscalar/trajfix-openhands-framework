"""Offline contract/regression checks. No model inference or real task execution."""
import concurrent.futures
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

from benchmarks import Benchmark
from eval_common import BASE_REVISION, CACHE, ROOT, TRAIN_SEAL, TRIALS, atomic, read, seed, sha, summarize, weights
from experiment import bind_file, digest, episode, report, score_record, trial_key
from official_grade import pro_result
from sft_manifest import FORMAT, paper_index, statistics


class Contracts(unittest.TestCase):
    def setUp(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=CACHE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bench = SimpleNamespace(suite="verified", signature="mock-dataset", rows={"one": {}, "two": {}})
        self.public = {"instance_id": "one"}
        self.image = {"digest": "mock-image"}
        self.binding = {"arm": "Solved"}

    def test_four_trial_metrics_and_missing(self):
        vals = [{"instance_id": k, "trial": t, "resolved": k == "one" and t in (1, 3)}
                for k in self.bench.rows for t in TRIALS]
        full = summarize(list(self.bench.rows), vals)
        self.assertEqual((full["avg_at_4_pct"], full["pass_at_4_pct"]), (25, 50))
        self.assertIsNone(summarize(list(self.bench.rows), vals[:-1])["avg_at_4_pct"])
        self.assertIsNone(summarize(list(self.bench.rows), vals[:-1])["pass_at_4_pct"])
        for extra in [vals[0], {**vals[0], "trial": 5}, {**vals[0], "instance_id": "unknown"}]:
            with self.assertRaises(ValueError):
                summarize(list(self.bench.rows), vals + [extra])

    def test_seeds_and_public_fields(self):
        self.assertEqual(len({seed("pro", "id", t, 1) for t in TRIALS}), 4)
        self.assertNotEqual(seed("pro", "id", 1, 1), seed("pro", "id", 1, 2))
        b = Benchmark("pro")
        row = next(iter(b.rows.values()))
        public = b.public(row["instance_id"])
        self.assertEqual(set(public), {"instance_id", "issue", "base_commit", "image", "workdir", "suite"})
        self.assertIn(row["requirements"], public["issue"])
        self.assertIn(row["interface"], public["issue"])
        self.assertEqual(public["workdir"], "/app")
        self.assertNotIn(row["test_patch"], public["issue"])

    def test_retry_keeps_prediction_and_rejects_mixed_scores(self):
        dst = self.root / "trial"
        key = trial_key(self.binding, self.bench, "one", 1)
        def generate(*_):
            return {"patch": "toy prediction", "steps": 3}
        def fail(*_):
            raise RuntimeError("worker disconnected")
        def never(*_):
            raise AssertionError("unexpected generation or grading")
        def judge(*args):
            self.assertEqual(args[-2], "toy prediction")
            return {"resolved": False}
        with self.assertRaises(RuntimeError):
            episode(dst, key, self.bench, self.public, self.image, generate, fail)
        self.assertTrue((dst / "prediction.json").is_file())
        self.assertIsNone(score_record(dst, key))
        episode(dst, key, self.bench, self.public, self.image, never, judge)
        episode(dst, key, self.bench, self.public, self.image, never, never)
        self.assertFalse(score_record(dst, key)["resolved"])
        with self.assertRaises(ValueError):
            score_record(dst, {**key, "trial": 2})
        (dst / "model.patch").write_text("different")
        with self.assertRaises(ValueError):
            score_record(dst, key)

    def test_concurrent_workers_claim_only_once(self):
        entered, release = threading.Event(), threading.Event()
        counts = []
        def make(*_):
            counts.append(1)
            entered.set()
            release.wait(5)
            return {"patch": "toy"}
        def job():
            episode(self.root / "claim", trial_key(self.binding, self.bench, "one", 1), self.bench,
                    self.public, self.image, make, lambda *_: {"resolved": True})
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            f = pool.submit(job)
            self.assertTrue(entered.wait(5))
            pool.submit(job).result(timeout=5)
            release.set()
            f.result(timeout=5)
        self.assertEqual(counts, [1])

    def test_new_checkpoint_and_aliases(self):
        with TRAIN_SEAL.open() as fp:
            issue = json.loads(fp.readline())["instance_id"]
        rows = {issue + "/Solved/base": {"class": "Solved", "instance_id": issue, "trajectory_id": "base",
                                        "paired_recovery": None, "initial_failure_id": None,
                                        "targets": 1, "full_tokens": 2, "chunks": []}}
        classes, groups, pairs = paper_index(rows)
        manifest = self.root / "data/train.json"
        atomic(manifest, {"format": FORMAT, "rows": rows, "classes": classes, "groups": groups, "pairs": pairs,
                          "stats": {a: statistics(rows, ks) for a, ks in groups.items()}})
        for alias, arm in [("B", "Solved"), ("C", "Solved+Recovered"),
                           ("Solved+Unrepaired", "Solved+Unrepaired"), ("Solved+Resampled", "Solved+Resampled")]:
            folder = self.root / "training" / arm
            ck = folder / "checkpoint_1"
            ck.mkdir(parents=True)
            wf = ck / "adapter_model.safetensors"
            wf.write_bytes(("fixture-only-" + arm).encode())
            atomic(ck / "adapter_config.json", {"peft_type": "LORA"})
            atomic(folder / "config.json", {"arm": arm, "base_revision": BASE_REVISION, "input_sha256": sha(manifest)})
            atomic(folder / "done.json", {"checkpoint": str(ck.relative_to(ROOT)), "sha256": sha(wf),
                                          "input_sha256": sha(manifest)})
            binding, actual = weights(manifest, alias)
            self.assertEqual((actual, binding["arm"]), (ck, arm))
            wf.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                weights(manifest, alias)
        self.assertIsNone(weights(manifest, "A")[1])
        old = ROOT / "results/qwen3_8b_trajfix_add36_400_100_v1/data/train.json"
        if old.exists():
            with self.assertRaises(ValueError):
                weights(old, "B")

    def test_official_pro_v1_scoring(self):
        row = {"fail_to_pass": "['target']", "pass_to_pass": "['regression']"}
        tests = [{"name": n, "status": "PASSED"} for n in ("target", "regression")]
        self.assertTrue(pro_result(row, {"tests": tests}))
        self.assertFalse(pro_result(row, {"tests": tests[:1]}))
        self.assertFalse(pro_result(row, {"tests": [{**tests[0], "status": "FAILED"}, tests[1]]}))
        with self.assertRaises(RuntimeError):
            pro_result(row, {})

    def test_report_requires_complete_coverage(self):
        fixed = {"protocol": "fixture"}
        bind_file(self.root / "experiment.json", fixed)
        binding = {**self.binding, "experiment_sha256": digest(fixed)}
        arm = self.root / "arms/Solved"
        bind_file(arm / "weights.json", binding)
        for issue in self.bench.rows:
            bind_file(self.root / "images/verified" / (issue + ".json"), {"digest": self.image["digest"]})
            for t in TRIALS:
                key = trial_key(binding, self.bench, issue, t)
                dst = arm / "verified" / issue / str(t)
                episode(dst, key, self.bench, {"instance_id": issue}, self.image,
                        lambda *_: {"patch": "toy"}, lambda *_: {"resolved": t == 1})
                if issue == "one" and t == 4:
                    self.assertFalse(report(self.root, "Solved", self.bench)["complete"])
        out = report(self.root, "Solved", self.bench)
        self.assertEqual((out["avg_at_4_pct"], out["pass_at_4_pct"]), (25, 100))

    def test_cli_run_resume_and_report_with_in_memory_doubles(self):
        import contextlib
        import io
        import cli
        import experiment
        from unittest.mock import patch
        calls = []
        class ToyBench:
            def __init__(self, suite):
                self.suite, self.signature, self.rows = suite, "toy-" + suite, {"fictional": {}}
            def public(self, issue):
                return {"instance_id": issue, "suite": self.suite, "image": "toy"}
        class Actor:
            def __init__(self, *args, **kwargs):
                pass
            def call(self, job):
                if "init" in job:
                    return True
                calls.append((job["public"]["suite"], job["trial"]))
                return {"patch": str(job["trial"]), "steps": 1, "model_calls": 0}
            def close(self):
                pass
        def judge(bench, public, image, patch_text, stage):
            return {"resolved": patch_text == "1"}
        root = self.root / "offline-output"
        binding = {"arm": "Solved", "manifest_sha256": "fictional"}
        with contextlib.ExitStack() as stack:
            for module in (cli, experiment):
                stack.enter_context(patch.object(module, "OUT", root))
                stack.enter_context(patch.object(module, "Benchmark", ToyBench))
            stack.enter_context(patch.dict(__import__("os").environ))
            stack.enter_context(patch.object(experiment, "weights", return_value=(binding, self.root)))
            stack.enter_context(patch.object(experiment, "Peer", Actor))
            stack.enter_context(patch.object(experiment, "grade", judge))
            stack.enter_context(patch.object(experiment, "image_for", side_effect=lambda _: contextlib.nullcontext(self.image)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            for _ in range(2):
                cli.main(["run", "--run-id", "offline", "--arm", "B", "--manifest", "fixture"])
            self.assertEqual(len(calls), 4)
            self.assertEqual({suite for suite, t in calls}, {"verified"})
            cli.main(["run", "--run-id", "offline", "--arm", "B", "--manifest", "fixture",
                      "--bench", "verified", "multilingual", "pro"])
            self.assertEqual(len(calls), 12)
            for suite in ("verified", "multilingual", "pro"):
                receipt = read(root / "offline/arms/Solved" / suite / "summary.json")
                self.assertEqual((receipt["avg_at_4_pct"], receipt["pass_at_4_pct"]), (25, 100))


if __name__ == "__main__":
    unittest.main()
