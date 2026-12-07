"""Load frozen public splits and the publishers' evaluator definitions."""
import ast
import importlib.metadata
import re
import sys
import zipfile

import pyarrow.parquet as pq

from assets import DATA, PRO_REV, PRO_ZIP, SOURCES
from eval_common import ROOT, digest, ident, read, sha

PRO_BUNDLE_SHA = "e5329f6a462b951185f3e1f698fb896d34dd90a8e0700608b63fe2f88578b2f8"
SWEBENCH_VERSION = "4.1.0"


def names(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) for x in value):
        raise ValueError("Expected a list of test names")
    return list(value)


def upstream_functions(source, required, namespace):
    # Import only the pure generators. The upstream CLI also imports Modal and reads the host cwd.
    tree = ast.parse(source)
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in required]
    if {x.name for x in tree.body} != set(required):
        raise ValueError("Unexpected pinned Pro v1 harness")
    exec(compile(tree, "scale-v1-" + PRO_REV, "exec"), namespace)
    return namespace


class ProFiles:
    def __init__(self):
        path = DATA / PRO_ZIP
        if sha(path) != PRO_BUNDLE_SHA:
            raise ValueError("Pro v1 harness checksum differs")
        self.archive = zipfile.ZipFile(path)
        self.members = set(self.archive.namelist())
        namespace = {"re": re,
                     "load_base_docker": lambda i: self.text(f"dockerfiles/base_dockerfile/{i}/Dockerfile"),
                     "instance_docker": lambda i: self.text(f"dockerfiles/instance_dockerfile/{i}/Dockerfile")}
        self.fn = upstream_functions(self.text("swe_bench_pro_eval.py"), {"create_entryscript", "strip_binary_hunks"}, namespace)
        self.prompt = upstream_functions(self.text("helper_code/create_problem_statement.py"),
                                         {"create_problem_statement"}, {})["create_problem_statement"]

    def text(self, name):
        return self.archive.read(name).decode("utf8")

    def grade_files(self, row, patch):
        key = row["instance_id"]
        selected = names(row["selected_test_files_to_run"])
        # The upstream command builder calls eval on this field. Supply a validated Python literal.
        entry = self.fn["create_entryscript"]({**row, "selected_test_files_to_run": repr(selected)})
        return {"entryscript.sh": entry, "patch.diff": self.fn["strip_binary_hunks"](patch),
                "run_script.sh": self.text(f"run_scripts/{key}/run_script.sh"),
                "parser.py": self.text(f"run_scripts/{key}/parser.py")}


def swe_spec(row):
    from swebench.harness.constants import FAIL_ONLY_REPOS, MAP_REPO_TO_EXT, MAP_REPO_VERSION_TO_SPECS
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    from swebench.harness.test_spec.test_spec import TestSpec
    repo = row["repo"]
    if repo not in MAP_REPO_TO_PARSER or row["version"] not in MAP_REPO_VERSION_TO_SPECS.get(repo, {}):
        raise ValueError("No official evaluator for " + row["instance_id"])
    parser = MAP_REPO_TO_PARSER[repo]
    declared = row["log_parser"]
    if declared != parser.__name__ and getattr(sys.modules[parser.__module__], declared, None) is not parser:
        raise ValueError("Published log parser differs from the installed official harness")
    if row["eval_type"] != ("fail_only" if repo in FAIL_ONLY_REPOS else "pass_and_fail"):
        raise ValueError("Published scoring mode differs from the installed official harness")
    return TestSpec(instance_id=row["instance_id"], repo=repo, version=row["version"], repo_script_list=[],
                    env_script_list=[], eval_script_list=[], arch="x86_64", FAIL_TO_PASS=names(row["FAIL_TO_PASS"]),
                    PASS_TO_PASS=names(row["PASS_TO_PASS"]), language=MAP_REPO_TO_EXT[repo], docker_specs={}, namespace="swebench")


class Benchmark:
    def __init__(self, suite):
        self.suite = suite
        repo, revision, part, expected, n = SOURCES[suite]
        source = DATA / (suite + ".parquet")
        if sha(source) != expected:
            raise ValueError("Benchmark parquet checksum differs: " + suite)
        original = read(ROOT / "scripts/openhands_teacher/rebench_v21/exclusions.json")["sources"][suite]
        if (repo, revision, n) != (original["dataset"], original["revision"], original["tasks"]):
            raise ValueError("Benchmark differs from frozen training exclusions")
        if importlib.metadata.version("swebench") != SWEBENCH_VERSION:
            raise ValueError("Expected the project's pinned swebench " + SWEBENCH_VERSION)
        rows = pq.read_table(source).to_pylist()
        self.rows = {ident(r["instance_id"]): r for r in rows}
        if len(self.rows) != n or len(rows) != n:
            raise ValueError("Benchmark size or unique IDs differ")
        self.pro = ProFiles() if suite == "pro" else None
        self.signature = digest([repo, revision, part, expected, PRO_BUNDLE_SHA if self.pro else SWEBENCH_VERSION])

    def public(self, key):
        row = self.rows[key]
        issue = self.pro.prompt(row) if self.pro else row["problem_statement"]
        image = "jefzda/sweap-images:" + row["dockerhub_tag"] if self.pro else row["image"]
        if not re.fullmatch(r"[\w./:-]+", image) or not re.fullmatch(r"[0-9a-f]{40}", row["base_commit"]):
            raise ValueError("Invalid published image or commit")
        return {"instance_id": key, "issue": issue, "base_commit": row["base_commit"], "image": "docker.io/" + image,
                "workdir": "/app" if self.pro else "/testbed", "suite": self.suite}

    def check(self):
        for key, row in self.rows.items():
            public = self.public(key)
            if not public["issue"].strip():
                raise ValueError("Missing task prompt")
            if self.pro:
                self.pro.grade_files(row, "")
                if not names(row["fail_to_pass"]):
                    raise ValueError("Pro task without target tests")
            else:
                spec = swe_spec(row)
                if not row["eval_script"].strip() or row["image"] != spec.instance_image_key:
                    raise ValueError("SWE-bench evaluator/image mismatch: " + key)
        return {"suite": self.suite, "tasks": len(self.rows), "trials": len(self.rows) * 4, "signature": self.signature}
