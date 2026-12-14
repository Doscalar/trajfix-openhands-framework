"""Adapt a single pinned public row; the teacher receives only the public issue and workspace."""
import re
from pathlib import PurePosixPath

from task import ROOT, identifier, read, repository, save, within
from . import DATASET, REVISION, UPSTREAM
from .images import BASE, image_ref, materialize
from .pool import check_repo
from .identity import github_identity
from .upstream.task_files import grader_source


def path_in_image(name, *, absolute):
    if not isinstance(name, str) or not name or any(c in name for c in "\x00\r\n"):
        raise ValueError("Invalid task path")
    p = PurePosixPath(name)
    if p.is_absolute() != absolute or ".." in p.parts or ".git" in p.parts or str(p) in (".", "/"):
        raise ValueError("Expected a path within the task checkout")
    return name


def env_pairs(items):
    if not isinstance(items, list):
        raise ValueError("Expected an environment variable list")
    out = {}
    for item in items:
        name, value = item["name"], item["value"]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) or not isinstance(value, str) or "\0" in value:
            raise ValueError("Invalid task environment variable")
        out[name] = value
    return out


def validate(row):
    p = row["rebench_v21"]
    if (p["dataset"], p["revision"], p["upstream"]) != (DATASET, REVISION, UPSTREAM):
        raise ValueError("Unexpected V2.1 dataset or verifier revision")
    path_in_image(p["workdir"], absolute=True)
    if not isinstance(p["test_files"], list):
        raise ValueError("Expected a list of protected test paths")
    for name in p["test_files"]:
        path_in_image(name, absolute=False)
    env_pairs(p["env"])
    env_pairs(p["test_env"])
    if not isinstance(p["test_cmd"], str) or not p["test_cmd"].strip() or "\0" in p["test_cmd"]:
        raise ValueError("Missing native test command")
    if not isinstance(p["log_parser"], str) or not re.fullmatch(r"parse_[A-Za-z0-9_]+", p["log_parser"]):
        raise ValueError("Invalid native log parser")
    grader_source(p["log_parser"])  # Resolves dependencies against pinned upstream definitions.
    target, regression = row["fail_to_pass"], row["pass_to_pass"]
    if not all(isinstance(a, list) and all(isinstance(k, str) and k for k in a) for a in (target, regression)):
        raise ValueError("V2.1 test groups must contain test IDs")
    if not target or set(target) & set(regression):
        raise ValueError("Missing or conflicting V2.1 target tests")
    _, stamp = image_ref(p["image_name"])
    if stamp != row["image_digest"]:
        raise ValueError("Row digest and image reference disagree")
    return p


def load_config(row, excluded, *, image_cache=None):
    p = validate(row)
    check_repo(row["repo"], p["repo_identity"], excluded)
    stamp = row["image_digest"]
    if image_cache is not None:
        directory = image_cache / stamp[7:]
        receipt = directory / "image.json"
        if within(image_cache, receipt) != receipt:
            raise ValueError("Unexpected link in the image receipt")
        info = read(receipt)
        expected = f".runtime/swe_rebench_v21/images/{stamp[7:]}/rootfs"
        if (row["lowerdirs"] != [expected] or info["rootfs"] != expected or
                info["pinned_digest"] != stamp or not (directory / "rootfs").is_dir()):
            raise ValueError("Invalid external V2.1 image receipt")
        return p, info
    directory = BASE / "images" / stamp[7:]
    info = read(directory / "image.json")
    if (info["pinned_digest"] != stamp or row["lowerdirs"] != [info["rootfs"]]
            or within(ROOT, info["rootfs"]) != (directory / "rootfs").resolve()):
        raise ValueError("V2.1 checkout must use its verified image receipt")
    return p, info


def task_definition(row, who):
    """Construct the frozen V2.1 task fields without requiring a locally unpacked image."""
    from task import digest
    name, repo = identifier(row["instance_id"]), repository(row["repo"])
    who = check_repo(repo, who)
    profile = {"dataset": DATASET, "revision": REVISION, "upstream": UPSTREAM, "row_sha256": digest(row),
               "workdir": row["workdir"], "image_name": row["image_name"], "language": row["language"],
               "env": row.get("env") or [], "test_env": row.get("test_env") or [], "test_files": row["test_files"],
               "test_cmd": row["install_config"]["test_cmd"], "log_parser": row["install_config"]["log_parser"],
               "quality_flags": row.get("quality_flags") or [], "repo_identity": who}
    task = {"id": name, "repo": repo, "base_commit": row["base_commit"], "problem_statement": row["problem_statement"],
            "gold_patch": row["patch"], "test_patch": row["test_patch"], "image_digest": image_ref(row["image_name"])[1],
            "fail_to_pass": row["FAIL_TO_PASS"], "pass_to_pass": row["PASS_TO_PASS"], "rebench_v21": profile}
    validate(task)
    return task


def prepare(source, identity_file, layout, output):
    from task import Task
    row = read(within(ROOT, source))
    who = read(within(ROOT, identity_file)) if identity_file else github_identity(repository(row["repo"]))
    task = task_definition(row, who)
    name = task["id"]
    image = materialize(row["image_name"], layout)
    task["lowerdirs"] = [image["rootfs"]]
    dest = within(ROOT, output) if output else within(ROOT, "data/swe_rebench_v21/prepared/" + name + ".json")
    import fcntl
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_name(dest.name+".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists() and read(dest) != task:
            raise ValueError("Output already describes a different task or revision")
        Task.from_dict(task, set())
        save(dest, task)
    return {"task": str(dest), "issue": name, "image_digest": task["image_digest"],
            "parser": task["rebench_v21"]["log_parser"]}
