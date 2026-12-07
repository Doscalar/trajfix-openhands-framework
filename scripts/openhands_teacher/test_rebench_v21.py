"""Verifier and sampling-design regression checks; no model, rollout, or training."""
import ast
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from box import fresh_box
from task import RUNTIME, ROOT, Task, read
from test_offline import make_task
from verify import controls, grade
from rebench_v21 import UPSTREAM
from rebench_v21.grade import per_test
from rebench_v21.images import BASE, image_ref, materialize
from rebench_v21.pool import allocation, catalogue, check_repo, ranking_record
from rebench_v21.upstream.task_files import TEMPLATES, grader_source


def render_grade(parser, text, target, regression):
    namespace = {"__name__": "standalone_verifier"}
    exec(compile(grader_source(parser), "pinned-grader", "exec"), namespace)
    return namespace["grade"]({"FAIL_TO_PASS": target, "PASS_TO_PASS": regression}, text)


class RebenchIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=RUNTIME)
        cls.addClassCleanup(cls.temp.cleanup)
        cls.dir = Path(cls.temp.name)
        cls.legacy = Task.load(make_task(cls.dir), set())
        # This independent temporary checkout deliberately uses a different native workdir.
        checkout = cls.legacy.layers[0] / "native-workspace"
        shutil.copytree(cls.legacy.layers[0]/"testbed", checkout, symlinks=True)
        def git(*args):
            return subprocess.check_output(["git", "-C", str(checkout), *args], text=True, stderr=subprocess.DEVNULL)
        protected = checkout / "protected.txt"
        protected.write_text("original\n")
        git("add", "protected.txt")
        git("-c", "user.name=fixture", "-c", "user.email=fixture@localhost", "commit", "-qm", "sample")
        head = git("rev-parse", "HEAD").strip()
        protected.write_text("authoritative test input\n")
        test_patch = git("diff")
        git("restore", "protected.txt")
        protected.write_text("candidate note\n")
        changed_test = git("diff")
        git("restore", "protected.txt")
        cmd = (
            'test "$(pwd)" = /native-workspace && test "$IMAGE_MARK" = image && test "$DATA_MARK" = row '
            '&& test "$PRIVATE_MARK" = grading && test "$(cat protected.txt)" = "authoritative test input" || exit 127\n'
            'if grep -Fq "return n + 1" count.py; then echo "PASSED tests/test_math.py::increment"; '
            'else echo "FAILED tests/test_math.py::increment"; fi\n'
            'echo "PASSED tests/test_math.py::echo"\necho "FAILED tests/test_math.py::unrelated"\nexit 1')
        profile = {"workdir": "/native-workspace", "log_parser": "parse_log_pytest", "test_files": ["protected.txt"],
                   "test_cmd": cmd, "env": [{"name": "DATA_MARK", "value": "row"}],
                   "test_env": [{"name": "PRIVATE_MARK", "value": "grading"}], "image_name": "offline-fixture"}
        cls.task = replace(cls.legacy, head=head, v21=profile, image_config={"image_env": ["IMAGE_MARK=image"],
                           "entrypoint": [], "image_user": ""}, f2p=["tests/test_math.py::increment"],
                           p2p=["tests/test_math.py::echo"], test_patch=test_patch)
        cls.candidate = cls.task.gold + changed_test

    def test_upstream_hashes_and_every_standalone_parser(self):
        root = TEMPLATES.parent
        origin = read(root / "UPSTREAM.json")
        self.assertEqual(origin["commit"], UPSTREAM)
        for name, sha in origin["sha256"].items():
            f = root / name.removeprefix("lib/harbor_tasks/")
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), sha)
        names = [n.name for n in ast.parse((root / "log_parsers.py").read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name.startswith("parse_")]
        self.assertEqual(len(names), 33)
        for parser in names:
            compile(grader_source(parser), parser, "exec")
        for parser, log, name in [
                ("parse_log_cargo", "test math::sum ... ok\n", "math::sum"),
                ("parse_log_js", "\u2714 sums integers\n", "sums integers"),
                ("parse_log_gotest", '{"Action":"pass","Test":"TestSum","Package":"math"}\n', "math::TestSum")]:
            with self.subTest(parser=parser):
                self.assertTrue(render_grade(parser, log, [name], [])["resolved"])

    def test_verify_order_env_and_suite_exit(self):
        # The candidate also edits a tracked test input. The official script restores it before the test patch.
        outcome = grade(self.task, self.candidate)
        self.assertEqual(outcome["test_command_exit"], 1)
        self.assertEqual(outcome["native_reward"], 1)
        self.assertTrue(outcome["passed"])
        self.assertTrue(all(t["status"] == "PASSED" for t in outcome["tests"].values()))
        bad = grade(self.task, "a non-patch\n")
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["reason"], "invalid_candidate_patch")

    def test_missing_skipped_and_failure_are_distinct(self):
        names = ["tests/x.py::bad", "tests/x.py::skip", "tests/x.py::absent", "tests/x.py::err"]
        report = render_grade("parse_log_pytest","FAILED tests/x.py::bad\nSKIPPED tests/x.py::skip\nERROR tests/x.py::err\n",names,[])
        state = per_test(report, report["test_results"])
        self.assertEqual([state[n]["status"] for n in names], ["FAILED","SKIPPED","MISSING","ERROR"])
        self.assertEqual([state[n]["code"] for n in names], [1,None,None,None])
        with self.assertRaisesRegex(RuntimeError, "Base control"):
            controls(replace(self.task, f2p=["tests/test_math.py::not_run"]))

    def test_unmodified_legacy_controls(self):
        pair = controls(self.legacy)
        self.assertFalse(pair["base"]["passed"])
        self.assertTrue(pair["gold"]["passed"])

    def test_native_actor_workdir_is_public(self):
        with fresh_box(self.task, "actor") as box:
            result = box.call("tool", name="execute_bash", args={"command":
                'getent hosts localhost >/dev/null && getent hosts trajfix >/dev/null && '
                'test "$PWD" = /native-workspace && test "$IMAGE_MARK" = image && test "$DATA_MARK" = row '
                '&& test -z "$PRIVATE_MARK" && test ! -e /tests/config.json && test ! -e /solution/gold.patch && pwd'})
        self.assertEqual(result["rc"], 0)
        self.assertIn("/native-workspace", result["content"])

    def test_repository_ids_old_names_and_sampling_design(self):
        cat = catalogue()
        self.assertEqual([len(cat[n]) for n in ("verified","multilingual","pro")],[12,41,11])
        self.assertEqual(cat["sources"]["pro"]["config"], "v1")
        vue = cat["repositories"]["vuejs/core"]["github_id"]
        for old, target in cat["aliases"].items():
            # A known old name remains excluded even if a different repository later reclaims the string.
            with self.assertRaisesRegex(ValueError,"Evaluation repository"):
                check_repo(old.upper(), {"requested":old,"canonical":"someone/new","github_id":1})
        with self.assertRaisesRegex(ValueError,"Evaluation repository"):
            check_repo("unlisted/old", {"requested":"unlisted/old","canonical":"unlisted/old","github_id":vue})
        w = {"requested":"outside/project","canonical":"outside/project","github_id":543210}
        sample = {"repo":"outside/project","instance_id":"outside__project-22","language":"go","quality_flags":[]}
        frozen = ranking_record(sample,w)
        self.assertEqual(frozen,ranking_record(sample,w))
        self.assertEqual(frozen["pr"],22)
        with self.assertRaises(ValueError):ranking_record({**sample,"quality_flags":["weak_f2p"]},w)
        with self.assertRaises(ValueError):ranking_record({**sample,"instance_id":"anything-64"},{**w,"github_id":225120376})
        with self.assertRaises(ValueError):check_repo("outside/project", {**w,"github_id":None})
        plan=allocation()
        self.assertEqual(sum(plan["quotas"].values()),400)
        self.assertEqual(len(plan["quotas"]),9)
        self.assertGreater(min(plan["quotas"].values()),0)
        self.assertFalse(plan["selection_executed"])
        caps = {k:1000 for k in plan["quotas"]}
        caps["cpp"] = 0
        redistributed = allocation(caps)["quotas"]
        self.assertEqual((redistributed["cpp"], sum(redistributed.values())), (0,400))
        with self.assertRaisesRegex(ValueError, "Fewer than 400"):
            allocation({k:1 for k in caps})

    def test_image_reference_and_offline_digest_rejection(self):
        with self.assertRaises(ValueError):image_ref("docker.io/swerebenchv2/example:latest")
        layout=self.dir/"bad-layout"
        (layout/"blobs/sha256").mkdir(parents=True)
        sha="1"*64
        (layout/"oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
        (layout/"index.json").write_text('{"schemaVersion":2,"manifests":[]}')
        (layout/"blobs/sha256"/sha).write_bytes(b"incorrect bytes")
        with self.assertRaisesRegex(ValueError,"corrupted OCI"):
            materialize("docker.io/example/bad@sha256:"+sha,layout)
        self.assertFalse((BASE/"images"/sha/"image.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
