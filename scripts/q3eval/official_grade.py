"""Execute the release's test program in a new sandbox; keep the publisher's scoring semantics."""
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import tempfile

from benchmarks import names, swe_spec
from environment import CACHE, LEGACY, ROOT, overlay_command
from eval_common import atomic, sha


def run_logged(cmd, path, data=None, env=None, limit=1800):
    with path.open("ab") as out:
        return subprocess.run(cmd, input=data, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT,
                              env=env, timeout=limit).returncode


def pro_result(row, result):
    if not isinstance(result, dict) or not isinstance(result.get("tests"), list):
        raise RuntimeError("Scale v1 parser did not return its tests list")
    tests = result["tests"]
    if any(not isinstance(t, dict) or not isinstance(t.get("name"), str) or not isinstance(t.get("status"), str)
           for t in tests):
        raise ValueError("Malformed Scale v1 test result")
    passed = {t["name"] for t in tests if t["status"] == "PASSED"}
    expected = set(names(row["fail_to_pass"])) | set(names(row["pass_to_pass"]))
    return expected <= passed


def grade_pro(bench, row, public, image, patch, folder, state):
    work = state / "pro-workspace"
    work.mkdir()
    work.chmod(0o777)  # The parent is private; permit the image UID to create parser outputs.
    for name, value in bench.pro.grade_files(row, patch).items():
        (work / name).write_bytes(value.encode("utf8", "surrogateescape"))
    cmd = overlay_command(public, image, state, ["/bin/bash", "/workspace/entryscript.sh"],
                          ["--bind", str(work), "/workspace"])
    rc = run_logged(cmd, folder / "driver.log", limit=3600)
    for name in ("stdout.log", "stderr.log", "output.json"):
        src = work / name
        if src.is_symlink() or not src.is_file():
            raise RuntimeError("Missing regular output from Scale v1 verifier: " + name)
        with src.open("rb") as inp, (folder / name).open("wb") as out:
            shutil.copyfileobj(inp, out)
    if rc:
        raise RuntimeError("Scale v1 entryscript/parser exited " + str(rc))
    report = json.loads((folder / "output.json").read_bytes())
    return {"resolved": pro_result(row, report), "grader": "Scale-v1", "report_sha256": sha(folder / "output.json")}


def grade_swe(bench, row, public, image, patch, folder, state):
    from swebench.harness.constants import END_TEST_OUTPUT, START_TEST_OUTPUT
    from swebench.harness.grading import get_eval_report, get_logs_eval
    from swebench.harness.run_evaluation import GIT_APPLY_CMDS

    if not patch.strip():
        return {"resolved": False, "grader": "swebench", "reason": "empty_prediction"}
    patch_data = patch.encode("utf8", "surrogateescape")
    iid = public["instance_id"]
    log = folder / "test_output.txt"
    if image["legacy_site"]:
        for n in ("upper", "work", "merged"):
            (state / n).mkdir()
        base = ["unshare", "-Urnm", "bash", str(ROOT / "scripts/project_shell.sh"),
                ":".join(image["layers"]), str(state)]
        env = dict(os.environ, DS500_INSTANCE=iid, DS500_ORIGINAL_NETNS=os.readlink("/proc/self/ns/net"))
        for key in ("DS500_FIXED_WEB", "DS500_IS_OFFICIAL", "Q3OH_ACTOR"):
            env.pop(key, None)
        # Feed the official patch commands via a file in this disposable checkout for all three attempts.
        applied = run_logged(base + ["-c", "cat > /tmp/q3-model.diff || exit 92\n(" +
                                     " || ".join(c + " /tmp/q3-model.diff" for c in GIT_APPLY_CMDS) +
                                     ") || { echo Q3_APPLY_FAIL; exit 93; }"], folder / "apply.log", patch_data, env, 180)
        output = (folder / "apply.log").read_text(errors="replace")
        if applied == 93 and "Q3_APPLY_FAIL" in output.splitlines() and "No space left on device" not in output:
            return {"resolved": False, "grader": "swebench", "reason": "patch_did_not_apply"}
        if applied:
            raise RuntimeError("Unable to prepare prediction in official sandbox; see apply.log")
        env["DS500_IS_OFFICIAL"] = "1"
        if (LEGACY / "runtime/public_web" / iid / "fixture.json").is_file():
            env["DS500_FIXED_WEB"] = "1"
        run_logged(base + ["-c", "bash -s"], log, row["eval_script"].encode(), env)
    else:
        pf, script = state / "model.patch", state / "official.sh"
        pf.write_bytes(patch_data)
        script.write_text(row["eval_script"])
        driver = "set -u\ncd /testbed || exit 92\n(" + " || ".join(
            c + " /q3.patch" for c in GIT_APPLY_CMDS) + ") || { echo Q3_APPLY_FAIL; exit 93; }\nexec /bin/bash /eval.sh"
        cmd = overlay_command(public, image, state, ["/bin/bash", "-c", driver],
                              ["--ro-bind", str(pf), "/q3.patch", "--ro-bind", str(script), "/eval.sh"])
        rc = run_logged(cmd, log)
        if rc == 93 and "Q3_APPLY_FAIL" in log.read_text(errors="replace").splitlines():
            return {"resolved": False, "grader": "swebench", "reason": "patch_did_not_apply"}
    output = log.read_text(errors="replace")
    before = output.partition(START_TEST_OUTPUT)[0]
    if re.search(r"(?m)^error: (?:patch failed:|.*patch does not apply|.*already exists in working directory)", before):
        return {"resolved": False, "grader": "swebench", "reason": "candidate_conflicts_with_test_patch"}
    if START_TEST_OUTPUT not in output or END_TEST_OUTPUT not in output:
        raise RuntimeError("Official test output incomplete; see " + str(log))
    spec = swe_spec(row)
    parsed, recognized = get_logs_eval(spec, str(log))
    if not recognized or (not parsed and any(s in output for s in (
            "No space left on device", "Temporary failure in name resolution", "unshare: unshare failed", "bwrap: "))):
        raise RuntimeError("Official test runner did not produce a usable log; see " + str(log))
    pred = {"instance_id": iid, "model_name_or_path": "qwen3-downstream", "model_patch": patch}
    report = get_eval_report(spec, pred, str(log), include_tests_status=True)
    atomic(folder / "report.json", report)
    return {"resolved": report[iid]["resolved"], "grader": "swebench", "report_sha256": sha(folder / "report.json")}


def grade(bench, public, image, patch, folder):
    row = bench.rows[public["instance_id"]]
    work = grade_pro if bench.pro else grade_swe
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="judge-") as tmp:
        return work(bench, row, public, image, patch, folder, Path(tmp))
