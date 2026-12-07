"""Pinned public test inputs. This module never loads a model or runs a test."""
import hashlib
import io
import os
from pathlib import Path
import re
import tarfile
import tempfile
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/qwen3_downstream_v1"
PRO_REV = "66f92766bba642462d4bbe5479e83f91f9211862"
# dataset, revision from the training exclusion list, parquet path, LFS SHA-256, test split size
SOURCES = {
    "verified": ("SWE-bench/SWE-bench_Verified", "78f471bf655a3137b2e8a75af1501690ec009ec3",
                 "data/test-00000-of-00001.parquet", "030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25", 500),
    "multilingual": ("SWE-bench/SWE-bench_Multilingual", "846e647b9f33c0b51b739d005d13d85493c9af09",
                     "data/test-00000-of-00001.parquet", "92abca7cb527b41a9f66d03a26ce441ff7319e3a49f985998fd56be4bb9b08b2", 300),
    "pro": ("ScaleAI/SWE-bench_Pro", "2d52cb3df914a3fcf80c7f66738b3a88ae37fc50",
            "data/v1/test-00000-of-00001.parquet", "c8cd7115496ad4e9a8b21d088cef576a65bf821bb542b24336f13f714cef13f8", 731),
}
PRO_ZIP = "scale-v1-" + PRO_REV + ".zip"


def upstream_bundle():
    url = "https://codeload.github.com/scaleapi/SWE-bench_Pro-os/tar.gz/" + PRO_REV
    selected = {}
    required = {"LICENSE", "swe_bench_pro_eval.py", "helper_code/create_problem_statement.py", "helper_code/image_uri.py"}
    pattern = re.compile(r"(?:run_scripts/[\w.-]+/(?:parser\.py|run_script\.sh)|dockerfiles/(?:base|instance)_dockerfile/[\w.-]+/Dockerfile)")
    with requests.get(url, stream=True, timeout=(25, 150)) as reply:
        reply.raise_for_status()
        with tarfile.open(fileobj=reply.raw, mode="r|gz") as archive:
            for member in archive:
                name = member.name.partition("/")[2]
                if name.startswith(("traj/", "v2/")) and required <= selected.keys():
                    break
                if not member.isfile() or not (name in required or pattern.fullmatch(name)):
                    continue
                if name in selected or member.size > 4_000_000:
                    raise ValueError("Invalid upstream asset " + name)
                selected[name] = archive.extractfile(member).read()
    if not required <= selected.keys():
        raise ValueError("Incomplete upstream Pro v1 harness")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as output:
        for name, data in sorted(selected.items()):
            output.writestr(zipfile.ZipInfo(name), data)
    return stream.getvalue()


def download(name):
    if name == PRO_ZIP:
        return upstream_bundle()
    suite = name.removesuffix(".parquet")
    repo, rev, part, expected, _ = SOURCES[suite]
    response = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{part}", timeout=(25, 150))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != expected:
        raise ValueError("Published parquet digest differs for " + suite)
    return response.content


def sync():
    DATA.mkdir(parents=True, exist_ok=True)
    for name in [s + ".parquet" for s in SOURCES] + [PRO_ZIP]:
        content = download(name)
        dest = DATA / name
        if dest.exists():
            if dest.read_bytes() != content:
                raise ValueError("Existing assets differ: " + str(dest))
            continue
        with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as tmp:
            tmp.write(content)
        os.replace(tmp.name, dest)


if __name__ == "__main__":
    sync()
