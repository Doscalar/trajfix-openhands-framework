"""Run the upstream Harbor verifier in a fresh task image; retain its per-test evidence."""
import hashlib
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
from pathlib import Path

from box import sandbox_command, NATIVE_NETWORK_PROFILE
from task import ROOT, RUNTIME, read, save, within
from . import UPSTREAM
from .upstream import log_parsers
from .upstream.task_files import solution_files, verifier_files

# Both scripts below come from the pinned renderer. Apply only the patch supplied for this run.
RUN = """
set -u
head=$(git rev-parse HEAD 2>/dev/null) || head=unavailable
if [ "$head" != "$1" ] || ! git diff --quiet HEAD --; then
    printf 'V21_CHECKOUT declared=%s actual=%s\n' "$1" "$head"
    git status --porcelain --untracked-files=no | head -40
    if git -c core.fileMode=false diff --quiet HEAD --; then echo V21_TRACKED_CONTENT_MATCHES_HEAD; fi
    [ "${3:-strict}" = inspect-unqualified ] || exit 70
fi
if [ "$2" = patch ]; then
    /bin/bash /solution/solve.sh > /logs/verifier/solve.log 2>&1 || exit 71
fi
/bin/bash /tests/test.sh
"""
LOG_FILES = ("driver.log", "solve.log", "test_patch_apply.log", "test_output.log", "reward.txt", "report.json", "test_results.json")


def native_inputs(task, patch):
    p = task.v21
    row = {"workdir": task.workdir, "test_files": p["test_files"], "test_env": p["test_env"],
           "install_config": {"test_cmd": p["test_cmd"], "log_parser": p["log_parser"]},
           "test_patch": task.test_patch, "FAIL_TO_PASS": task.f2p, "PASS_TO_PASS": task.p2p}
    return {**solution_files(row, patch), **verifier_files(row)}


def regular(path):
    if path.is_symlink():
        raise RuntimeError(f"Unexpected link in verifier artifacts: {path.name}")
    if not path.exists():
        return False
    if not stat.S_ISREG(path.stat().st_mode):
        raise RuntimeError(f"Unexpected artifact type: {path.name}")
    return True


def per_test(report, parsed):
    status_sets = {kind: log_parsers._actual_passed_aliases(log_parsers._normalized_passed_names(set(parsed[kind])))
                   for kind in ("FAILED", "ERROR", "SKIPPED")}
    result = {}
    for name, passed in {**report["fail_to_pass"], **report["pass_to_pass"]}.items():
        normalized = log_parsers._normalized_passed_names({name})
        status = "PASSED" if passed and normalized else "MISSING"
        if not passed and normalized:
            selectors = [sel for n in normalized for sel in (log_parsers._split_java_class_selectors(n) or [n])]
            for kind, aliases in status_sets.items():
                if any(log_parsers._expected_selector_satisfied(aliases, sel) for sel in selectors):
                    status = kind
                    break
        result[name] = {"status": status, "code": 0 if status == "PASSED" else 1 if status == "FAILED" else None}
    return result


def evaluate_output(task, logdir, code):
    driver = (logdir / "driver.log").read_text(encoding="utf8", errors="replace")
    if code == 70:
        raise RuntimeError("Native image checkout differs from the declared clean base commit")
    if code == 71:
        return {"passed": False, "reason": "invalid_candidate_patch", "tests": {}}
    if code != 0:
        raise RuntimeError(f"Native sandbox exited {code}: {driver[-900:]}")
    if "TEST_PATCH_APPLY_FAILED" in driver:
        return {"passed": False, "reason": "private_test_patch_does_not_apply", "tests": {}}
    if not all(regular(logdir / name) for name in ("report.json", "test_results.json", "reward.txt", "test_output.log")):
        raise RuntimeError("Native parser produced no complete report: " + driver[-900:])
    report = read(logdir / "report.json")
    parsed = read(logdir / "test_results.json")
    reward = (logdir / "reward.txt").read_text().strip()
    if (reward not in ("0", "1") or (reward == "1") != report["resolved"]
            or report["log_parser"] != task.v21["log_parser"]
            or set(report["fail_to_pass"]) != set(task.f2p) or set(report["pass_to_pass"]) != set(task.p2p)):
        raise RuntimeError("Inconsistent native reward, parser or expected test IDs")
    exit_status = re.findall(r"(?m)^test_cmd exit code: ([0-9]+)$", driver)
    if len(exit_status) != 1:
        raise RuntimeError("Native test command did not report its exit status")
    rc = int(exit_status[0])
    for kind in ("FAILED", "ERROR", "SKIPPED", "PASSED"):
        if not isinstance(parsed.get(kind), list) or len(parsed[kind]) != report["parsed_counts"].get(kind):
            raise RuntimeError("Native report and per-test log results disagree")
    if rc in (124, 137):
        raise TimeoutError(f"Native test runner timed out or was killed (exit {rc})")
    if rc in (126, 127) and not sum(report["parsed_counts"].values()):
        raise RuntimeError(f"Native test runner unavailable (exit {rc})")
    return {"passed": reward == "1", "native_reward": int(reward), "test_command_exit": rc,
            "log_parser": report["log_parser"], "parsed_counts": report["parsed_counts"],
            "fail_to_pass": report["fail_to_pass"], "pass_to_pass": report["pass_to_pass"],
            "tests": per_test(report, parsed)}


def stage_verifier(state, rendered):
    """Prepare the files visible only to the native grading process."""
    logs = state / "verifier"
    logs.mkdir(mode=0o777)
    logs.chmod(0o777)
    for name, content in rendered.items():
        f = state / name
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(content.encode("utf8", errors="surrogateescape"))
        f.chmod(0o755 if f.suffix == ".sh" else 0o644)
    mounts = ["--ro-bind", str(state / "solution"), "/solution", "--ro-bind", str(state / "tests"), "/tests",
              "--dir", "/logs", "--bind", str(logs), "/logs/verifier"]
    return logs, mounts


def grade(task, patch, output=None, *, inspect_unqualified=False):
    rendered = native_inputs(task, patch)
    metadata = {"runtime_profile": NATIVE_NETWORK_PROFILE, "task": task.id, "task_digest": task.identity, "image": task.v21["image_name"],
                "dataset_revision": task.v21.get("revision"), "test_command": task.v21["test_cmd"],
                "verifier_files_sha256": {n: hashlib.sha256(v.encode("utf8", "surrogateescape")).hexdigest()
                                          for n, v in rendered.items() if n.startswith("tests/")},
                "upstream": UPSTREAM, "workdir": task.workdir, "patch_sha256": hashlib.sha256(
                    patch.encode("utf8", errors="surrogateescape")).hexdigest()}
    parent = RUNTIME / "swe_rebench_v21" / "verification"
    parent.mkdir(parents=True, exist_ok=True)
    output = within(ROOT, output) if output else None
    if output is not None and output.exists():
        raise ValueError("Use an unused verification log directory: " + str(output))
    with tempfile.TemporaryDirectory(dir=parent) as td:
        state = Path(td)
        logs, mounts = stage_verifier(state, rendered)
        cmd = sandbox_command(task, state, ["/bin/bash", "-c", RUN, "rebench-verify", task.head,
                                            "patch" if patch.strip() else "empty",
                                            "inspect-unqualified" if inspect_unqualified else "strict"], mounts)
        # The supervisor's transcript stays outside the writable /logs/verifier mount.
        driver = state / "driver.log"
        try:
            with driver.open("wb") as std:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=std, stderr=subprocess.STDOUT,
                                        env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}, start_new_session=True)
                try:
                    code = proc.wait(timeout=2400)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            if (logs / "driver.log").is_symlink() or (logs / "driver.log").exists():
                raise RuntimeError("Native task unexpectedly wrote to reserved supervisor log")
            driver.rename(logs / "driver.log")
            result = {**metadata, **evaluate_output(task, logs, code)}
            head_mismatch = re.search(r"^V21_CHECKOUT declared=(\S+) actual=(\S+)", (logs / "driver.log").read_text(errors="replace"), re.M)
            result["checkout_valid"] = head_mismatch is None
            result["observed_head"] = head_mismatch[2] if head_mismatch else task.head
        finally:
            if output is not None:
                output.mkdir(parents=True, exist_ok=False)
                for name in LOG_FILES:
                    src = driver if name == "driver.log" and driver.is_file() else logs / name
                    if regular(src):
                        shutil.copyfile(src, output / name)
        if output is not None:
            save(output / "outcome.json", result)
        return result
