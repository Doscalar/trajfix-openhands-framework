"""Infrastructure-only checks on invented data; no benchmark test, trajectory or Qwen inference."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from eval_common import CACHE, ROOT, sha


def adapter():
    import safetensors.torch
    import torch
    import inference
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="test-adapter-") as td:
        path = Path(td)
        ck = path / "checkpoint"
        ck.mkdir()
        config = {"peft_type": "LORA", "r": 1, "lora_alpha": 2, "target_modules": ["q_proj"],
                  "bias": "none", "task_type": "CAUSAL_LM"}
        (ck / "adapter_config.json").write_text(json.dumps(config))
        prefix = "base_model.model.model.layers.0.self_attn.q_proj.lora_"
        wf = ck / "adapter_model.safetensors"
        safetensors.torch.save_file({prefix + "A.weight": torch.ones(1, 4096),
                                     prefix + "B.weight": torch.ones(4096, 1)}, str(wf))
        from unittest.mock import patch
        binding = {"arm": "Solved", "adapter_sha256": sha(wf), "adapter_config_sha256": sha(ck / "adapter_config.json")}
        with patch.object(inference, "CACHE", path):
            converted = inference.adapter_file(binding, ck)
            if converted.read_bytes()[:4] != b"GGUF" or inference.adapter_file(binding, ck) != converted:
                raise AssertionError("Conversion or converted adapter cache failed")
    print("Synthetic PEFT adapter converted and verified; no weights loaded for inference.")


def shell_fixture(path, workdir):
    os_layer = next(p for p in sorted((ROOT / ".runtime/verified500_layer_views").glob("*/rootfs"))
                    if (p / "usr/bin/git").is_file() and (p / "bin/bash").is_file()
                    and not (p / "testbed").exists() and not (p / "app").exists())
    top = path / "fixture"
    repo = top / workdir.lstrip("/")
    repo.mkdir(parents=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    git("init", "-q")
    (repo / "hello.txt").write_text("sample\n")
    git("add", "hello.txt")
    git("-c", "user.name=smoke", "-c", "user.email=smoke@invalid", "commit", "-qm", "fixture")
    return {"suite": "pro" if workdir == "/app" else "multilingual", "instance_id": "fictional-workspace",
            "base_commit": git("rev-parse", "HEAD"), "workdir": workdir, "issue": "fixture"}, {
        "head": "", "legacy_site": None, "static": False, "digest": "fixture", "config": {},
        "layers": [str(top), str(os_layer)]}


def sandbox():
    import actor
    class FixedResponse:
        def call(self, payload):
            assert payload["seed"] >= 0 and payload["tools"] and payload["messages"]
            return {"raw": '<think>Fixture.</think><tool_call>{"name":"finish","arguments":{"message":"done"}}</tool_call>'}
    for workdir in ("/testbed", "/app"):
        with tempfile.TemporaryDirectory(dir=CACHE, prefix="test-tools-") as td:
            path = Path(td)
            public, image = shell_fixture(path, workdir)
            state = path / "actor"
            state.mkdir()
            with actor.workspace(public, image, state) as box:
                if box.call("export")["patch"]:
                    raise AssertionError("An untouched artificial checkout produced a patch")
            result = actor.episode(FixedResponse(), public, image, 1)
            if (result["stop"], result["steps"], result["model_calls"], result["patch"]) != ("finish", 1, 1, ""):
                raise AssertionError("Unexpected fixed-response OpenHands result")
    print("Both official workdir conventions opened an isolated clean toy checkout.")


def graders():
    from types import SimpleNamespace
    from benchmarks import Benchmark
    from official_grade import grade_swe, grade_pro
    from swebench.harness.constants import START_TEST_OUTPUT, END_TEST_OUTPUT
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="test-swe-parser-") as td:
        path = Path(td)
        public, image = shell_fixture(path, "/testbed")
        # Supply invented target names and a canned test transcript to the installed official parser.
        template = next(r for r in Benchmark("verified").rows.values() if r["log_parser"] == "parse_log_pytest")
        row = {"repo": template["repo"], "version": template["version"], "instance_id": public["instance_id"],
               "FAIL_TO_PASS": ["test_mock"], "PASS_TO_PASS": ["test_keep"], "log_parser": "parse_log_pytest",
               "eval_type": "pass_and_fail",
               "eval_script": "\n".join(["#!/bin/bash", f"echo '{START_TEST_OUTPUT}'", "echo 'PASSED test_mock'",
                                         "echo 'PASSED test_keep'", f"echo '{END_TEST_OUTPUT}'"])}
        patch = "diff --git a/hello.txt b/hello.txt\n--- a/hello.txt\n+++ b/hello.txt\n@@ -1 +1 @@\n-sample\n+changed\n"
        state, logs = path / "state", path / "logs"
        state.mkdir()
        logs.mkdir()
        if not grade_swe(None, row, public, image, patch, logs, state)["resolved"]:
            raise AssertionError("Synthetic SWE report disagrees")
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="test-pro-parser-") as td:
        path = Path(td)
        public, image = shell_fixture(path, "/app")
        state, logs = path / "state", path / "logs"
        state.mkdir()
        logs.mkdir()
        def fixture_files(row, patch):
            return {"entryscript.sh": "cd /workspace && touch stdout.log stderr.log && "
                    "printf '%s' '{\"tests\":[{\"name\":\"toy\",\"status\":\"PASSED\"}]}' > output.json"}
        toy = SimpleNamespace(pro=SimpleNamespace(grade_files=fixture_files))
        if not grade_pro(toy, {"fail_to_pass": ["toy"], "pass_to_pass": []}, public, image, "", logs, state)["resolved"]:
            raise AssertionError("Synthetic Pro report disagrees")
    print("Both scoring adapters accepted canned toy reports in fresh isolated environments.")


if __name__ == "__main__":
    {"adapter": adapter, "sandbox": sandbox, "graders": graders}[sys.argv[1]]()
