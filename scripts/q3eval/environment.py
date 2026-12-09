"""Immutable image selection. Each OpenHands episode and each grade gets a fresh overlay."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace

from eval_common import CACHE, ROOT, atomic, lock, private_path, read

TEACHER = ROOT / "scripts/openhands_teacher"
sys.path.append(str(TEACHER))
from rebench_v21.images import local_env, materialize, tool

LEGACY = ROOT / "results/verified500_deepseek_flash_20261202"
PIN = re.compile(r"sha256:[0-9a-f]{64}")


def historical(task):
    if task["suite"] != "verified":
        return None
    key = task["instance_id"]
    p = LEGACY / "cases" / key
    if not (p / "image.json").is_file():
        return None
    env = read(p / "image.json")
    origin = read(LEGACY / "images" / (key + ".json"))
    if (origin["image"].removeprefix("docker.io/") != task["image"].removeprefix("docker.io/")
            or env["base_commit"] != task["base_commit"] or env["manifest_digest"] != origin["manifest_digest"]):
        raise ValueError("Verified image provenance mismatch: " + key)
    path = private_path(ROOT / env["path"])
    if not (path / "rootfs/.ready").is_file():
        return None
    conf = path / "lowerdirs.json"
    paths = env.get("lowerdirs") or (read(conf)["lowerdirs"] if conf.is_file() else [str(path / "rootfs")])
    layers = [private_path(ROOT / x) for x in paths]
    if not all(p.is_dir() and p.is_relative_to(ROOT / ".runtime") for p in layers):
        return None
    return {"digest": env["manifest_digest"], "layers": [str(p) for p in layers], "head": env["checkout_head"],
            "legacy_site": str(p), "static": bool(read(p / "case.json").get("static_defensive")),
            "config": {"image_env": ["PATH=/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin",
                                    "LANG=C.UTF-8", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1"]}}


def image_state(task):
    cached = historical(task)
    if cached:
        return {"image": task["image"], "digest": cached["digest"], "ready": True}
    saved = CACHE / "pins" / task["suite"] / (task["instance_id"] + ".json")
    pin = read(saved) if saved.exists() else {}
    if pin and pin["image"] != task["image"]:
        raise ValueError("Image pin belongs to another official tag")
    stamp = pin.get("digest")
    layout = (ROOT / pin["layout"]) if pin.get("layout") else None
    if stamp and layout is None:
        layout = ROOT / ".runtime/swe_rebench_v21/incoming" / stamp[7:]
    return {"image": task["image"], "digest": stamp, "ready": bool(layout and (layout / "index.json").is_file())}


def pinned(task, supplied=None, layout=None):
    dest = CACHE / "pins" / task["suite"] / (task["instance_id"] + ".json")
    with lock(dest.with_suffix(".lock")):
        info = read(dest) if dest.exists() else {}
        if info and (info["image"] != task["image"] or supplied and info["digest"] != supplied):
            raise ValueError("Previously bound official image differs")
        stamp = info.get("digest") or supplied
        if not stamp:
            with tempfile.TemporaryDirectory(dir=CACHE) as td:
                cmd = [tool("skopeo"), "inspect", "--raw", "docker://" + task["image"]]
                raw = subprocess.check_output(cmd, env=local_env(Path(td)), timeout=120)
                stamp = "sha256:" + hashlib.sha256(raw).hexdigest()
        if not PIN.fullmatch(stamp):
            raise ValueError("Invalid image digest")
        info.update(image=task["image"], digest=stamp)
        if layout:
            src = private_path(layout)
            index = src / "index.json"
            blob = src / "blobs/sha256" / stamp[7:]
            if not (src / "oci-layout").is_file() or not index.is_file():
                raise ValueError("Missing project-local OCI layout")
            def matches(p):
                return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == stamp[7:]
            if not (matches(index) or matches(blob)):
                raise ValueError("Imported OCI layout does not contain the declared manifest")
            info["layout"] = str(src.relative_to(ROOT))
        atomic(dest, info)
    return info


@contextmanager
def image_for(task):
    existing = historical(task)
    if existing is not None:
        yield existing
        return
    pin = pinned(task)
    layout = pin.get("layout")
    if not layout:
        conventional = ROOT / ".runtime/swe_rebench_v21/incoming" / pin["digest"][7:]
        layout = conventional if (conventional / "index.json").is_file() else None
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="task-image-") as td:
        item = materialize(task["image"] + "@" + pin["digest"], layout, cache_dir=Path(td) / "images")
        yield {"digest": pin["digest"], "layers": [str(private_path(ROOT / item["rootfs"]))], "head": "",
               "legacy_site": None, "static": False, "config": item}


def box_task(public, image):
    # Docker exec overrides the image entrypoint. Pro v1 explicitly runs bash in /app.
    return SimpleNamespace(workdir=public["workdir"], layers=[private_path(x) for x in image["layers"]],
                           v21={"env": []}, image_config={"image_env": [], **image["config"], "entrypoint": []})


def overlay_command(public, image, state, argv, mounts=(), *, actor_runtime=False):
    # Import by path to avoid the historical evaluation module with the same basename.
    import importlib.util
    spec = importlib.util.spec_from_file_location("downstream_container", TEACHER / "box.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.sandbox_command(box_task(public, image), state, argv, mounts, actor_runtime=actor_runtime)
