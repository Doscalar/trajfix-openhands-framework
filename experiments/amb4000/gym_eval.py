"""SWE-Gym official commands & parsers, inside an offline disposable checkout."""
import ast
import hashlib
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from task import RUNTIME, digest, save

COMMIT = "242429c188fcfd06aad13fce9a54d450470bf0ac"
URL = f"https://raw.githubusercontent.com/SWE-Gym/SWE-Bench-Fork/{COMMIT}/swebench/harness/"
HASHES = {
    "constants": "5bd655172c9a9dfcb494d9c52bcbcc0d79a59cd20c39b8bbdc41ab8b0a9baf14",
    "utils": "f7b9d10eab20099977b953cdb5333687455db53002390748a7933209d260293b",
    "test_spec": "94207893a3dc148fc8d010d642bca3e94a6881be4f271265dd0c36fb562da749",
    "log_parsers": "44ce810ca5bc14fb07f5f765cf6955ad9fac9218f1e1f7112914edbd52fc825f",
    "grading": "ce6dbe44af58ec602d5906af14cd08e816500ac13fc9a6d0f88ee79375113619"
}
LIB = RUNTIME / "amb4000" / "gym-harness" / COMMIT


def sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(None)
def library():
    # Import only the pinned recipe and grading functions. Do not import the fork's
    # Docker supervisor or shadow the separate downstream swebench installation.
    ns = {"re": re, "__name__": "gym_recipe"}
    picks = {"utils": {"get_test_directives"}, "test_spec": {"make_test_command"},
             "grading": {"test_passed"}}
    for key, stamp in HASHES.items():
        p = LIB / (key + ".py")
        data = p.read_bytes()
        if sha(data) != stamp:
            raise ValueError("Wrong SWE-Gym evaluator revision")
        tree = ast.parse(data, str(p))
        if key in picks:
            tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in picks[key]]
        elif key == "log_parsers":
            tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom)
                         and n.module and n.module.startswith("swebench."))]
        exec(compile(tree, str(p), "exec"), ns)
    return ns


def recipe(row):
    ns = library()
    repo = row["repo"].lower()
    spec = ns["MAP_REPO_VERSION_TO_SPECS"][repo][str(row["version"])]
    cmd = ns["make_test_command"]({**row, "repo": repo})
    return {"test_cmd": cmd, "setup": list(spec.get("eval_commands", [])),
            "parser": ns["MAP_REPO_TO_PARSER"][repo].__name__, "revision": COMMIT}


def verdict(parsed, targets, regressions):
    passed = library()["test_passed"]
    return [{name: bool(passed(name, parsed)) for name in group} for group in (targets, regressions)]


def grade_gym(task, patch, output):
    from box import sandbox_command
    profile = task.gym
    ns = library()
    if profile["revision"] != COMMIT:
        raise ValueError("Unexpected Gym grader")
    parser = ns["MAP_REPO_TO_PARSER"][task.repo]
    head = task.head
    files = re.findall(r"(?m)^--- a/(.*)$", task.test_patch)
    import shlex
    restore = "git checkout " + head + " -- " + shlex.join(files) if files else ":"
    # The published instance image already contains the testbed environment.
    # Only the verifier sees the test patch. Never run generated commands on the host.
    driver = "\n".join([
        "set -e", "cd /testbed",
        'test "$(git rev-parse HEAD)" = ' + head + " && git diff --quiet HEAD -- || exit 70",
        "git apply --whitespace=nowarn /grading/model.patch || exit 71" if patch.strip() else ":",
        "source /opt/miniconda3/bin/activate", "conda activate testbed",
        *profile["setup"], "cd /testbed", restore,
        "git apply -v --whitespace=nowarn /grading/tests.patch || exit 72",
        "echo AMB_TEST_BEGIN", "set +e", profile["test_cmd"], 'exit "$?"', ""])
    parent = RUNTIME / "amb4000"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as td:
        state = Path(td)
        src = state / "grading"
        src.mkdir()
        for name, text in [("model.patch", patch), ("tests.patch", task.test_patch), ("grade.sh", driver)]:
            (src/name).write_bytes(text.encode("utf8", "surrogateescape"))
        cmd = sandbox_command(task, state, ["/bin/bash", "/grading/grade.sh"],
                              ["--ro-bind", str(src), "/grading"])
        run = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=2400, env={"PATH":os.environ["PATH"]})
    log = run.stdout.decode("utf8", "replace")
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output/"driver.log").write_bytes(run.stdout)
    info = dict(task=task.id, task_digest=task.identity, patch_sha256=sha(patch.encode("utf8","surrogateescape")),
                observed_head=head, checkout_valid=True, image=profile["image_name"], upstream=COMMIT,
                test_command=profile["test_cmd"], log_parser=profile["parser"], test_command_exit=run.returncode,
                verifier_files_sha256=digest([HASHES, task.test_patch, profile]))
    if run.returncode == 71:
        info.update(passed=False, reason="invalid_candidate_patch", tests={})
    else:
        _, mark, body = log.partition("AMB_TEST_BEGIN\n")
        if not mark or run.returncode not in (0, 1):
            raise RuntimeError(f"Gym grading infrastructure error for {task.id}, exit {run.returncode}")
        parsed = parser(body)
        if not (set(task.f2p) | set(task.p2p)).intersection(parsed):
            raise RuntimeError("Gym parser found no expected test IDs: " + task.id)
        a, b = verdict(parsed, task.f2p, task.p2p)
        ok = all(a.values()) and all(b.values())
        info.update(passed=ok, native_reward=int(ok), fail_to_pass=a, pass_to_pass=b,
                    tests={k: {"status": parsed.get(k, "MISSING"), "code": int(not v)}
                           for k, v in {**a, **b}.items()})
        if output:
            save(output/"report.json", {"resolved":ok,"fail_to_pass":a,"pass_to_pass":b})
            (output/"reward.txt").write_text(str(int(ok))+"\n")
    if output:
        save(output/"outcome.json", info)
    return info
