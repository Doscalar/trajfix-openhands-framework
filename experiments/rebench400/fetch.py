"""Restore the frozen 400-task cohort from public sources. Run from any working directory."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

META = Path(__file__).resolve().parent
ROOT = META.parents[1]
sys.path.insert(0, str(ROOT / "scripts/openhands_teacher"))

from rebench_v21 import DATASET, REVISION
from rebench_v21.images import BASE, image_ref, materialize
from rebench_v21.pool import CATALOG
from rebench_v21.profile import task_definition
from task import identifier, read, within

FROZEN = ROOT / "data/swe_rebench_v21/draw400_v1/frozen"
MANIFEST_HASH = "cebab24af2dd753b8cbebcf8df897df3dfcdde4bf28fdb9cd1307bd64935b27a"
MEDIA = ", ".join(("application/vnd.oci.image.manifest.v1+json",
                   "application/vnd.docker.distribution.manifest.v2+json",
                   "application/vnd.oci.image.index.v1+json",
                   "application/vnd.docker.distribution.manifest.list.v2+json"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n").encode()


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            out.write(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def frozen_file(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Public source differs from the frozen input: {path}")
    if path.exists():
        if sha(path) != expected:
            raise ValueError(f"Existing frozen file differs: {path}")
    else:
        atomic_bytes(path, data)


def metadata():
    cert = read(META / "certificate.json")
    spec = read(META / "source.json")
    if (cert["manifest_sha256"] != MANIFEST_HASH or sha(META / "manifest.jsonl") != MANIFEST_HASH
            or sha(CATALOG) != cert["exclusions_sha256"]
            or (cert["dataset"], cert["revision"]) != (DATASET, REVISION)
            or (spec["dataset"], spec["revision"]) != (DATASET, REVISION)):
        raise ValueError("Frozen manifest, dataset revision or exclusion catalogue mismatch")
    rows = [json.loads(line) for line in (META / "manifest.jsonl").read_bytes().splitlines()]
    if len(rows) != 400 or len({r["instance_id"] for r in rows}) != 400:
        raise ValueError("Expected 400 unique frozen tasks")
    return rows, spec


def download(path, expected, size, get_response):
    """Publish only complete, verified downloads. A restart reuses each finished object."""
    if path.is_file() and (size is None or path.stat().st_size == size) and sha(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        tmp = None
        try:
            with get_response() as response:
                if response.status_code == 429:
                    wait = response.headers.get("Retry-After", "the registry's quota reset")
                    raise RuntimeError(f"Download rate limit. Resume after {wait}. Verified files are cached.")
                if response.status_code == 408 or response.status_code >= 500:
                    raise IOError(f"Server returned HTTP {response.status_code} for {path.name}")
                if not response.ok:
                    raise RuntimeError(f"Download returned HTTP {response.status_code} for {path.name}")
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                    tmp = Path(out.name)
                    h = hashlib.sha256()
                    for chunk in response.iter_content(1024 * 1024):
                        h.update(chunk)
                        out.write(chunk)
                    if (size is not None and out.tell() != size) or h.hexdigest() != expected:
                        raise IOError(f"Incomplete download or digest mismatch for {path.name}")
            os.replace(tmp, path)
            return
        except (requests.RequestException, IOError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def restore_tasks(rows, spec, http):
    import pyarrow.parquet as pq

    for src in (META / "certificate.json", META / "source.json", META / "manifest.jsonl", CATALOG):
        frozen_file(FROZEN / src.name, src.read_bytes(), sha(src))
    wanted = {r["instance_id"]: r for r in rows}
    identities = read(META / "repositories.json")
    cache = BASE / "source" / REVISION
    matched = set()
    for filename, size, expected in spec["files"]:
        path = cache / Path(filename).name
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{filename}"
        download(path, expected, size, lambda: http.get(url, stream=True, timeout=(15, 120)))
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            for row in batch.to_pylist():
                key = row["instance_id"]
                if key not in wanted:
                    continue
                if key in matched:
                    raise ValueError(f"Duplicate upstream task {key}")
                record = wanted[key]
                if (row["base_commit"], row["image_name"]) != (record["base_commit"], record["image_name"]):
                    raise ValueError(f"Base commit or image mismatch for {key}")
                who = identities[record["identity_file_sha256"]]
                task = task_definition(row, who)
                task["lowerdirs"] = [f".runtime/swe_rebench_v21/images/{record['image_digest'][7:]}/rootfs"]
                for field, checksum, value in (("source_row", "row_file_sha256", row),
                                               ("identity_file", "identity_file_sha256", who),
                                               ("task_file", "task_file_sha256", task)):
                    frozen_file(within(FROZEN, record[field]), json_bytes(value), record[checksum])
                matched.add(key)
    if matched != set(wanted):
        raise ValueError(f"Missing frozen IDs: {sorted(set(wanted) - matched)}")
    print(f"Verified {len(matched)} tasks (source rows, identities and task JSONs).", flush=True)


class DockerHub:
    """Fetch the original manifest and layers verbatim, including Docker schema-2 manifests."""
    def __init__(self, session):
        self.http = session
        self.verified = set()
        self.auth = None
        user, password = os.getenv("DOCKERHUB_USER"), os.getenv("DOCKERHUB_TOKEN")
        if user or password:
            if not (user and password):
                raise ValueError("Provide both DOCKERHUB_USER and DOCKERHUB_TOKEN, or neither.")
            self.auth = (user, password)

    def image(self, record):
        ref, stamp = image_ref(record["image_name"])
        host, repository = ref.split("@")[0].split("/", 1)
        if host != "docker.io" or record["selected_manifest_digest"] != stamp or record["platform"] != "linux/amd64":
            raise ValueError("Expected the frozen Docker Hub linux/amd64 image")
        layout = within(ROOT, record["oci_layout"])
        links = layout / "blobs/sha256"
        links.mkdir(parents=True, exist_ok=True)
        token = None
        expires = 0

        def get(kind, digest):
            nonlocal token, expires
            if not token or time.monotonic() >= expires:
                with self.http.get("https://auth.docker.io/token", auth=self.auth, timeout=(15, 45),
                                   params={"service": "registry.docker.io", "scope": f"repository:{repository}:pull"}) as response:
                    response.raise_for_status()
                    answer = response.json()
                token = answer["token"]
                expires = time.monotonic() + max(1, int(answer.get("expires_in", 300)) - 30)
            return self.http.get(f"https://registry-1.docker.io/v2/{repository}/{kind}/{digest}", stream=True,
                                 headers={"Authorization": f"Bearer {token}", "Accept": MEDIA}, timeout=(15, 180))

        def object_path(kind, digest, size=None):
            if len(digest) != 71 or not digest.startswith("sha256:") or any(c not in "0123456789abcdef" for c in digest[7:]):
                raise ValueError("Invalid image object digest")
            key = digest[7:]
            path = BASE / "blobs/sha256" / key
            if digest not in self.verified:
                download(path, key, size, lambda: get(kind, digest))
                self.verified.add(digest)
            if size is not None and path.stat().st_size != size:
                raise ValueError(f"OCI descriptor size mismatch for {digest}")
            link = links / key
            try:
                os.link(path, link)
            except FileExistsError:
                if not os.path.samefile(path, link) and sha(link) != key:
                    raise ValueError(f"Existing OCI object has wrong digest: {link}")
            return path

        manifest = object_path("manifests", stamp)
        obj = read(manifest)
        config = obj["config"]
        if config["digest"] != record["image_config_digest"] or not obj["layers"]:
            raise ValueError("Image configuration differs from freeze")
        cfg = read(object_path("blobs", config["digest"], config["size"]))
        if (cfg["os"], cfg["architecture"]) != ("linux", "amd64"):
            raise ValueError("Wrong image platform")
        for layer in obj["layers"]:
            object_path("blobs", layer["digest"], layer["size"])
        desc = {"digest": stamp, "size": manifest.stat().st_size,
                "mediaType": obj.get("mediaType") or "application/vnd.docker.distribution.manifest.v2+json",
                "annotations": {"org.opencontainers.image.ref.name": "instance"}}
        atomic_bytes(layout / "index.json", json_bytes({"schemaVersion": 2, "manifests": [desc]}))
        atomic_bytes(layout / "oci-layout", b'{"imageLayoutVersion":"1.0.0"}\n')
        return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("info", "tasks", "images", "collect"))
    parser.add_argument("--id", help="one instance_id; default: all 400 in frozen order")
    parser.add_argument("--run", help="collection batch name, required for collect")
    parser.add_argument("--unpack", action="store_true", help="also materialize the downloaded OCI images on Linux")
    args = parser.parse_args()
    rows, spec = metadata()
    if args.id:
        rows = [r for r in rows if r["instance_id"] == args.id]
        if not rows:
            parser.error("ID not found in frozen manifest")
    if args.action == "collect":
        if not args.run:
            parser.error("collect requires --run")
        identifier(args.run)
    elif args.run:
        parser.error("--run applies to collect only")
    if args.unpack and args.action != "images":
        parser.error("--unpack applies to images only")
    if args.action == "info":
        print(json.dumps({"tasks": len(rows), "dataset": DATASET, "revision": REVISION,
                          "manifest_sha256": MANIFEST_HASH, "source_bytes": sum(f[1] for f in spec["files"])}, indent=2))
        return
    with requests.Session() as http:
        http.headers.update({"User-Agent": "trajfix-frozen400/1", "Accept-Encoding": "identity"})
        if args.action == "tasks":
            restore_tasks(rows, spec, http)
            return
        hub = DockerHub(http)
        for i, record in enumerate(rows, 1):
            print(f"[{i}/{len(rows)}] {record['instance_id']}", flush=True)
            if args.action == "images":
                layout = hub.image(record)
                if not args.unpack:
                    continue
            else:
                task = within(FROZEN, record["task_file"])
                if not task.is_file() or sha(task) != record["task_file_sha256"]:
                    raise ValueError(f"Missing or incorrect task. Run 'tasks' first: {task}")
                unpacked = BASE / "images" / record["image_digest"][7:] / "image.json"
                layout = within(ROOT, record["oci_layout"])
                if not unpacked.is_file() and not (layout / "oci-layout").is_file():
                    layout = hub.image(record)
            image = materialize(record["image_name"], layout)
            if image["selected_digest"] != record["selected_manifest_digest"] or image["config_digest"] != record["image_config_digest"]:
                raise ValueError("Materialized image differs from freeze")
            if args.action == "collect":
                subprocess.run(["bash", "scripts/openhands_teacher.sh", "collect", "--method", "paper",
                                "--task", str(task), "--excluded-repos", str(FROZEN / "exclusions.json"),
                                "--run", args.run], cwd=ROOT, check=True)
        print(f"Completed {args.action} for {len(rows)} frozen task(s).", flush=True)


if __name__ == "__main__":
    main()
