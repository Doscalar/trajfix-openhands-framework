"""Collect published Linux/amd64 layer descriptors for capacity planning. Never pulls image layers."""
import concurrent.futures as cf
import email.utils
import hashlib
import io
import json
import threading
import time
import uuid
from urllib.parse import quote

import requests

ROOT = "/data0/luyz/TRAJFIX"
WORK = ROOT + "/.runtime/qwen3_downstream_v1/bulk-cache-v1"
LOCAL = threading.local()


def load(sf, p, default=None):
    try:
        with sf.open(p, "rb") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def store(sf, p, data):
    encoded = (json.dumps(data, ensure_ascii=True, separators=(",", ":")) + "\n").encode()
    tmp = p + "." + uuid.uuid4().hex + ".tmp"
    try:
        sf.putfo(io.BytesIO(encoded), tmp, file_size=len(encoded), confirm=True)
        sf.posix_rename(tmp, p)
    finally:
        try:
            sf.remove(tmp)
        except FileNotFoundError:
            pass


def retry_after(response, default):
    v = response.headers.get("Retry-After", "") if response is not None else ""
    if v.isdigit():
        return max(1, int(v))
    if v:
        try:
            return max(1, int(email.utils.parsedate_to_datetime(v).timestamp() - time.time()) + 1)
        except (TypeError, ValueError, OverflowError):
            pass
    return default


def http():
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
    return LOCAL.http


def inspect(row):
    repo, tag = row["image"].removeprefix("docker.io/").split(":")
    url = "https://hub.docker.com/v2/repositories/" + repo + "/tags/" + quote(tag, safe="") + "/images"
    r = http().get(url, timeout=(15, 50))
    r.raise_for_status()
    platforms = [x for x in r.json() if x.get("os") == "linux" and x.get("architecture") == "amd64"]
    if len(platforms) != 1:
        raise ValueError("No unique published Linux/amd64 descriptor")
    p = platforms[0]
    layers = [[v["digest"], int(v["size"])] for v in p["layers"] if v.get("digest")]
    if not layers or any((not h.startswith("sha256:") or len(h) != 71 or n < 0) for h, n in layers):
        raise ValueError("Malformed layer metadata")
    return {**row, "digest": p["digest"], "layers": layers, "published_size": p["size"],
            "platform": "linux/amd64", "observed": time.time()}


def run(ssh, workers=8):
    with ssh.open_sftp() as sf:
        target = load(sf, WORK + "/targets.json")
        dest = WORK + "/inventory.json"
        prior = load(sf, dest, {})
        if prior and prior["target_sha256"] != target["sha256"]:
            raise ValueError("Inventory task list changed")
        rows = prior.get("rows", {})
        retry = prior.get("retry", {})
        active = {}
        now = time.time()
        gate = prior.get("cooldown", 0)
        saved = now
        def snapshot():
            store(sf, dest, {"target_sha256": target["sha256"], "rows": rows, "retry": retry,
                             "cooldown": gate, "updated": time.time(), "complete": len(rows) == len(target["tasks"])})
        src = target["tasks"]
        # Alternate suites while discovering metadata; neither queue depends on the other.
        by = {k: [r for r in src if r["suite"] == k] for k in ("multilingual", "pro")}
        ordered = [v for i in range(max(map(len, by.values()))) for seq in by.values() for v in seq[i:i+1]]
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            while len(rows) < len(src):
                now = time.time()
                for future, row in list(active.items()):
                    if not future.done():
                        continue
                    del active[future]
                    key = row["suite"] + "/" + row["id"]
                    try:
                        rows[key] = future.result()
                        retry.pop(key, None)
                    except Exception as exc:
                        response = getattr(exc, "response", None)
                        status = getattr(response, "status_code", None)
                        n = retry.get(key, {}).get("attempts", 0) + 1
                        delay = retry_after(response, 90) if status == 429 else min(300, 5 * 2**min(n, 6))
                        if status == 429:
                            gate = max(gate, now + delay)
                        retry[key] = {"attempts": n, "status": status, "error": type(exc).__name__, "after": now + delay}
                if now >= gate:
                    busy = {x["suite"] + "/" + x["id"] for x in active.values()}
                    for row in ordered:
                        if len(active) >= workers:
                            break
                        key = row["suite"] + "/" + row["id"]
                        if key not in rows and key not in busy and retry.get(key, {}).get("after", 0) <= now:
                            active[pool.submit(inspect, row)] = row
                if now - saved > 6:
                    snapshot()
                    saved = now
                if len(rows) < len(src):
                    time.sleep(.4)
        snapshot()
        print("Published image metadata", len(rows), flush=True)
