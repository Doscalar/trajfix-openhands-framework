"""Content-addressed inputs and test-qualified substitutions for external4000_v1."""
import csv
import gzip
import hashlib
import json
import os
import functools
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from plan import HERE, ROOT
from task import RUNTIME, Task, digest, exclusions, identifier, read, save
from inputs import freeze
from rebench_v21.pool import check_repo
from rebench_v21.images import BASE, image_ref, local_env, materialize, tool

LIST = HERE/"external4000_v1"
SEAL = "b9e2563aa8c9772e029f0beca4337400ae16fb2210b26f02cbba5b37fdd3a257"
CACHE = RUNTIME/"amb4000"
SOURCES = read(LIST/"sources.json")
EXCLUDED = exclusions(LIST/"exclusions.json")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def source(r):
    return "gym" if r["dataset"] == "SWE-Gym/SWE-Gym" else "rebench"


def roster():
    seal = LIST/"SHA256SUMS"
    if sha(seal.read_bytes()) != SEAL:
        raise ValueError("Unexpected roster seal")
    for line in seal.read_text().splitlines():
        stamp, name = line.split()
        if sha((LIST/name).read_bytes()) != stamp:
            raise ValueError("Changed roster file " + name)
    rows = [json.loads(line) for f in ("swe_rebench_v21_3000.jsonl", "swe_gym_1000.jsonl")
            for line in (LIST/f).read_bytes().splitlines()]
    if (len(rows) != 4000 or len({(r["github_id"], r["pr"]) for r in rows}) != 4000 or
            len({identifier(r["instance_id"]) for r in rows}) != 4000 or
            [r["sequence"] for r in rows] != list(range(1,4001))):
        raise ValueError("Bad 4000-task roster")
    with gzip.open(LIST/"reserves.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        reserve = list(csv.DictReader(f))
    for r in reserve:
        for k in ("github_id", "pr", "order"):
            r[k] = int(r[k])
    return rows, reserve


def identity(r):
    return check_repo(r["repo"], dict(requested=r["repo"], canonical=r["canonical_repo"],
                                     github_id=r["github_id"]), EXCLUDED)


def download(path, url, expected):
    if not path.exists():
        import requests
        path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(url, timeout=(25, 300)) as res:
            res.raise_for_status()
            if sha(res.content) != expected:
                raise ValueError(f"Bad upstream bytes for {path.name}")
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                f.write(res.content)
            os.replace(f.name, path)
    if sha(path.read_bytes()) != expected:
        raise ValueError(f"Corrupt cache file {path}")


def fetch():
    import gym_eval
    for name, stamp in gym_eval.HASHES.items():
        download(gym_eval.LIB/(name+".py"), gym_eval.URL+name+".py", stamp)
    gym_eval.library()
    for kind, spec in SOURCES.items():
        files = spec.get("files") or [(spec["filename"], 0, spec["sha256"])]
        for part, _, stamp in files:
            url = "https://huggingface.co/datasets/{}/resolve/{}/{}".format(
                spec["dataset"], spec["revision"], part)
            download(CACHE/kind/part, url, stamp)


def index(rows, reserve):
    """Keep a compact offset index. Cache only the row groups needed for this run."""
    import pyarrow.parquet as pq
    want = {(source(r),r["instance_id"]) for r in rows+reserve}
    lookup = {}
    for kind, spec in SOURCES.items():
        offset = 0
        for part, _, _ in spec.get("files") or [(spec["filename"], 0, spec["sha256"])]:
            fp = CACHE/kind/part
            pf = pq.ParquetFile(fp)
            for g in range(pf.num_row_groups):
                ids = pf.read_row_group(g, columns=["instance_id"]).column(0).to_pylist()
                for i, iid in enumerate(ids):
                    key = (kind, iid)
                    if key in want:
                        if key in lookup:
                            raise ValueError(f"Duplicate upstream task {iid}")
                        lookup[key] = (fp,g,i,offset+i)
                offset += len(ids)
    return lookup


@functools.lru_cache(maxsize=3)
def _table(file, group):
    import pyarrow.parquet as pq
    return pq.ParquetFile(file).read_row_group(group)


def raw_row(r, lookup):
    kind = source(r)
    file, g, i, idx = lookup[kind, r["instance_id"]]
    if "source_index" in r and r["source_index"] != idx:
        raise ValueError("Wrong Gym shard index")
    x = _table(file,g).slice(i,1).to_pylist()[0]
    for k in ("repo","instance_id","base_commit"):
        if x[k] != r[k]:
            raise ValueError(f"Source mismatch {k} {r['instance_id']}")
    for field, key in (("patch","patch_sha256"),("test_patch","test_patch_sha256"),
                       ("problem_statement","problem_sha256")):
        if key in r and sha(x[field].encode()) != r[key]:
            raise ValueError(f"Source text mismatch {field} {r['instance_id']}")
    for k in ("FAIL_TO_PASS","PASS_TO_PASS"):
        if isinstance(x[k],str):
            x[k] = json.loads(x[k])
    if kind == "rebench" and (x["language"] != r["language"] or x["image_name"] != r.get("image_name",x["image_name"])):
        raise ValueError("Language/image mismatch")
    return x


def manifest(ref):
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        b = subprocess.check_output([tool("skopeo"), "inspect", "--raw", "docker://"+ref],
                                    env=local_env(Path(td)), timeout=180)
    return json.loads(b), "sha256:"+sha(b)


def gym_image(iid, folder):
    path = folder/"image-pin.json"
    name = "docker.io/xingyaoww/sweb.eval.x86_64."+identifier(iid).lower().replace("__","_s_")+":latest"
    if not path.exists():
        obj, stamp = manifest(name)
        if "manifests" in obj:
            stamp = next(d["digest"] for d in obj["manifests"] if d.get("platform",{}).get("os")=="linux"
                         and d["platform"].get("architecture")=="amd64")
        freeze(path, {"image":name,"digest":stamp})
    pin = read(path)
    if pin["image"] != name:
        raise ValueError("Wrong image tag")
    return name+"@"+pin["digest"]


def prepare_row(r, lookup, folder):
    from rebench_v21.profile import task_definition
    import gym_eval
    x = raw_row(r, lookup)
    who = identity(r)
    if source(r) == "rebench":
        obj = task_definition(x, who)
    else:
        ref = gym_image(x["instance_id"], folder)
        recipe = gym_eval.recipe(x)
        obj = dict(id=x["instance_id"],repo=x["repo"],base_commit=x["base_commit"],
                   problem_statement=x["problem_statement"],gold_patch=x["patch"],test_patch=x["test_patch"],
                   fail_to_pass=x["FAIL_TO_PASS"],pass_to_pass=x["PASS_TO_PASS"],image_digest=image_ref(ref)[1],
                   gym={**recipe,"image_name":ref,"identity":who,"source_revision":SOURCES["gym"]["revision"]})
    obj["lowerdirs"] = [".runtime/swe_rebench_v21/images/"+obj["image_digest"][7:]+"/rootfs"]
    freeze(folder/"task.json",obj)
    return obj


def image_name(row):
    return (row.get("gym") or row["rebench_v21"])["image_name"]


def layout_for(row):
    # Docker schema-2 payloads must not be transparently converted to OCI before hashing.
    import fcntl
    import requests
    sys.path.append(str(HERE.parent/"rebench400"))
    from fetch import DockerHub
    ref, stamp = image_ref(image_name(row))
    layout = BASE/"incoming"/stamp[7:]
    layout.parent.mkdir(exist_ok=True, parents=True)
    with (layout.parent/(stamp[7:]+".lock")).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if not (layout/"oci-layout").is_file():
            obj, actual = manifest(ref)
            if actual != stamp:
                raise ValueError("Image hash mismatch")
            if "manifests" in obj or not ref.startswith("docker.io/"):
                return None  # materialize verifies the index and linux/amd64 child
            with requests.Session() as http:
                DockerHub(http).image({"image_name":ref, "oci_layout":str(layout.relative_to(ROOT)),
                    "platform":"linux/amd64","selected_manifest_digest":stamp,
                    "image_config_digest":obj["config"]["digest"]})
    return layout


@contextmanager
def open_task(row):
    """Retain compressed layers for retries, release only this job's temporary unpack."""
    stamp = row["image_digest"]
    permanent = BASE/"images"/stamp[7:]
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="run-") as td:
        if (permanent/"image.json").exists():
            info = materialize(image_name(row))
        else:
            info = materialize(image_name(row), layout_for(row), cache_dir=Path(td)/"images")
        layer = ROOT / info["rootfs"]
        if not layer.is_dir() or info["pinned_digest"] != stamp or layer.name != "rootfs":
            raise ValueError("Invalid image receipt")
        if "gym" in row:
            from gym_eval import grade_gym
            if (not row["fail_to_pass"] or set(row["fail_to_pass"]) & set(row["pass_to_pass"])
                    or not re.fullmatch("[0-9a-f]{40}",row["base_commit"])):
                raise ValueError("Invalid SWE-Gym contract")
            task = Task(identifier(row["id"]),row["repo"].lower(),row["base_commit"],row["problem_statement"],
                        [layer],row["gold_patch"],row["test_patch"],row["fail_to_pass"],row["pass_to_pass"],digest(row))
            task.gym = row["gym"]
            task.gym_grade = grade_gym
        else:
            from rebench_v21.profile import validate
            profile = validate(row)
            check_repo(row["repo"],profile["repo_identity"],EXCLUDED)
            task = Task(identifier(row["id"]),row["repo"].lower(),row["base_commit"],row["problem_statement"],
                        [layer],row["gold_patch"],row["test_patch"],row["fail_to_pass"],row["pass_to_pass"],
                        digest(row),profile,info)
        yield task
