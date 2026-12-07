"""Project-local admission and independent byte verification for compressed evaluation images."""
import argparse
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import time

from environment import pinned
from eval_common import CACHE, ROOT, atomic, digest, ident, read

WORK = CACHE / "bulk-cache-v1"
POOL = ROOT / ".runtime/swe_rebench_v21/blobs/sha256"
INCOMING = ROOT / ".runtime/swe_rebench_v21/incoming"
LEGACY = ROOT / ".runtime/verified500_blobs"
FINAL = ROOT / "results/qwen3_downstream_image_cache_v1"
COUNTS = {"multilingual": 300, "pro": 731}


def hexpart(h):
    if not isinstance(h, str) or len(h) != 71 or not h.startswith("sha256:") or any(c not in "0123456789abcdef" for c in h[7:]):
        raise ValueError("Invalid OCI digest")
    return h[7:]


def filehash(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(8 * 2**20), b""):
            h.update(b)
    return h.hexdigest()


def init():
    from benchmarks import Benchmark
    benches = [Benchmark(s) for s in COUNTS]
    rows = [{"suite": b.suite, "id": i, "image": b.public(i)["image"]} for b in benches for i in sorted(b.rows)]
    doc = {"suites": {b.suite: b.signature for b in benches}, "tasks": rows, "sha256": digest(rows)}
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "targets.json"
    if path.is_file():
        if read(path) != doc:
            raise ValueError("Existing two-split source list differs")
    else:
        atomic(path, doc)
    targets()
    return {"tasks": len(rows), "target_sha256": doc["sha256"]}


def targets():
    d = read(WORK / "targets.json")
    if digest(d["tasks"]) != d["sha256"]:
        raise ValueError("Task source checksum mismatch")
    rows = {(r["suite"], ident(r["id"])): r for r in d["tasks"]}
    if len(rows) != len(d["tasks"]) or collections.Counter(k for k, v in rows) != COUNTS:
        raise ValueError("Task source differs from the two fixed splits")
    return d, rows


def inventory():
    p = WORK / "inventory.json"
    return read(p) if p.is_file() else {"rows": {}, "retry": {}, "complete": False}


def inspect_file(p, n):
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode) or (n is not None and s.st_size != n):
        raise ValueError("Missing or wrong-sized immutable blob: " + str(p))
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


class Hashes:
    def __init__(self, path=None):
        self.values = {}
        self.db = sqlite3.connect(path, timeout=90) if path else None
        if self.db:
            self.db.execute("pragma journal_mode=wal")
            self.db.execute("create table if not exists verified(h text primary key, dev integer, ino integer, len integer, mt integer)")
            self.db.commit()

    def check(self, p, h, size=None):
        hx = hexpart(h)
        stamp = inspect_file(p, size)
        if self.values.get(hx) == stamp:
            return
        cached = self.db.execute("select dev,ino,len,mt from verified where h=?", (hx,)).fetchone() if self.db else None
        if cached != stamp:
            if filehash(p) != hx or inspect_file(p, size) != stamp:
                raise ValueError("Blob checksum or file changed: " + h)
            if self.db:
                self.db.execute("insert or replace into verified values(?,?,?,?,?)", (hx, *stamp))
                self.db.commit()
        self.values[hx] = stamp


def verify(meta, hashes):
    stamp = meta["digest"]
    base = INCOMING / hexpart(stamp)
    if base.resolve() != base or read(base / "oci-layout").get("imageLayoutVersion") != "1.0.0":
        raise ValueError("Missing independent OCI layout: " + str(base))
    index = read(base / "index.json")
    chosen = [d for d in index.get("manifests", []) if d.get("annotations", {}).get("org.opencontainers.image.ref.name") == "instance"]
    if len(chosen) != 1 or chosen[0]["digest"] != stamp:
        raise ValueError("OCI entry does not select the pinned platform manifest")
    def checked(d):
        h, n = d["digest"], d["size"]
        p = base / "blobs/sha256" / hexpart(h)
        hashes.check(p, h, n)
        if not p.samefile(POOL / hexpart(h)):
            raise ValueError("Layout is not backed by the verified content pool")
        return p
    manifest = read(checked(chosen[0]))
    if manifest.get("schemaVersion") != 2 or not manifest.get("layers"):
        raise ValueError("Invalid OCI platform manifest")
    cfg = read(checked(manifest["config"]))
    layers = manifest["layers"]
    if (cfg.get("os"), cfg.get("architecture")) != ("linux", "amd64") or len(cfg["rootfs"]["diff_ids"]) != len(layers):
        raise ValueError("Unexpected OCI platform or layer count")
    for d in layers:
        checked(d)
    advertised = dict(meta["layers"])
    official = {d["digest"]: d["size"] for d in layers}
    # The registry's content-addressed manifest is authoritative; Hub history can include empty history entries.
    return {"suite": meta["suite"], "id": meta["id"], "image": meta["image"], "digest": stamp,
            "platform": "linux/amd64", "layout": str(base.relative_to(ROOT)), "config": manifest["config"]["digest"],
            "layers": len(layers), "compressed_layer_bytes": sum(d["size"] for d in layers),
            "catalog_layers_match_registry": advertised == official}


def accept(suite, iid):
    doc, rows = targets()
    record = rows[suite, iid]
    inv = inventory()
    if inv["target_sha256"] != doc["sha256"]:
        raise ValueError("Wrong discovery inventory")
    meta = inv["rows"][suite + "/" + iid]
    if any(meta[k] != record[k] for k in ("suite", "id", "image")):
        raise ValueError("Image source changed")
    receipt = verify(meta, Hashes(WORK / "verified-blobs.sqlite"))
    pin = pinned({"suite": suite, "instance_id": iid, "image": meta["image"]}, meta["digest"], ROOT / receipt["layout"])
    if pin["digest"] != meta["digest"]:
        raise ValueError("Downstream evaluator pin differs")
    atomic(WORK / "receipts" / suite / (iid + ".json"), receipt)
    return {"suite": suite, "id": iid, "digest": meta["digest"]}


def capacity(link=False):
    inv = inventory()
    sizes = {}
    for row in inv["rows"].values():
        for h, n in row["layers"]:
            if h in sizes and sizes[h] != n:
                raise ValueError("Conflicting layer size")
            sizes[h] = n
    reused = missing = linked = 0
    hashes = Hashes(WORK / "verified-blobs.sqlite") if link else None
    for h, n in sizes.items():
        hx = hexpart(h)
        p = POOL / hx
        old = (LEGACY / (hx + ".tgz")).resolve()
        usable_old = old.is_relative_to(ROOT / ".runtime") and old.is_file() and old.stat().st_size == n
        if not p.exists() and usable_old and link:
            hashes.check(old, h, n)
            try:
                os.link(old, p)
                linked += n
            except FileExistsError:
                pass
        if (p.is_file() and p.stat().st_size == n) or usable_old:
            reused += n
        else:
            missing += n
    return {"described": len(inv["rows"]), "inventory_complete": inv["complete"], "unique_layers": len(sizes),
            "layer_bytes": sum(sizes.values()), "reusable_or_cached_bytes": reused, "missing_layer_bytes": missing,
            "newly_hardlinked_bytes": linked, "free_bytes": shutil.disk_usage(ROOT).free}


def status():
    inv = inventory()
    result = {"time": time.time(), "inventory": len(inv["rows"]), "inventory_retry": len(inv.get("retry", {})),
              "ready": {s: len(list((WORK / "receipts" / s).glob("*.json"))) for s in COUNTS},
              "disk_free_gib": int(shutil.disk_usage(ROOT).free/2**30)}
    for n in ("transfer_status", "catalog_service", "bulk_service", "first_transfer_service", "audit_progress"):
        p = WORK / (n + ".json")
        if p.is_file():
            data = read(p)
            result[n] = {k:v for k,v in data.items() if k not in ("jobs","recent")}
            result[n]["age_s"] = round(time.time() - p.stat().st_mtime)
    return result


def audit():
    doc, rows = targets()
    inv = inventory()
    if not inv["complete"] or inv["target_sha256"] != doc["sha256"]:
        raise ValueError("Official image metadata is incomplete")
    hashes = Hashes()  # Independent pass, never imports previous content-hash receipts.
    passes = []
    errors = []
    for (suite, iid), row in rows.items():
        try:
            meta = inv["rows"][suite + "/" + iid]
            if meta["image"] != row["image"]:
                raise ValueError("Wrong source tag")
            r = verify(meta, hashes)
            if r != read(WORK / "receipts" / suite / (iid + ".json")):
                raise ValueError("Transfer receipt differs")
            pin = read(CACHE / "pins" / suite / (iid + ".json"))
            if any(r[k] != pin.get(k) for k in ("image", "digest", "layout")):
                raise ValueError("Evaluator image binding differs")
            passes.append(r)
        except Exception as exc:
            errors.append({"suite":suite, "id":iid, "reason":str(exc)[:220]})
        if (len(passes) + len(errors)) % 8 == 0:
            atomic(WORK / "audit_progress.json", {"checked":len(passes)+len(errors),"errors":len(errors),"updated":time.time()})
    counts = dict(collections.Counter(r["suite"] for r in passes))
    res = {"passed": not errors and counts == COUNTS, "ready": counts, "target_sha256": doc["sha256"],
           "verified_unique_oci_objects": len(hashes.values), "verified_unique_bytes": sum(x[2] for x in hashes.values.values()),
           "errors": errors, "completed_utc_epoch": time.time()}
    FINAL.mkdir(parents=True, exist_ok=True)
    if res["passed"]:
        listing = FINAL / "images.jsonl"
        tmp = listing.with_suffix(".writing")
        tmp.write_text("".join(json.dumps(r, separators=(",", ":"))+"\n" for r in passes))
        tmp.replace(listing)
        res["listing_sha256"] = filehash(listing)
    atomic(FINAL / "audit.json", res)
    atomic(WORK / "audit_progress.json", {"checked":len(passes)+len(errors),"errors":len(errors),"finished":True})
    return res

def wait_audit():
    with (WORK / "final_audit.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not all(len(list((WORK / "receipts" / s).glob("*.json"))) == n for s,n in COUNTS.items()):
            time.sleep(15)
        old = FINAL / "audit.json"
        if old.is_file() and read(old).get("passed") and read(old).get("target_sha256") == targets()[0]["sha256"]:
            return read(old)
        return audit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="op", required=True)
    admit = options.add_parser("accept")
    admit.add_argument("suite", choices=list(COUNTS))
    admit.add_argument("issue", type=ident)
    cap = options.add_parser("capacity")
    cap.add_argument("--link", action="store_true")
    options.add_parser("init")
    options.add_parser("wait-audit")
    options.add_parser("status")
    options.add_parser("audit")
    a = parser.parse_args()
    if a.op == "accept":
        value = accept(a.suite, a.issue)
    elif a.op == "capacity":
        value = capacity(a.link)
    else:
        value = {"init": init, "status": status, "audit": audit, "wait-audit": wait_audit}[a.op]()
    print(json.dumps(value))
