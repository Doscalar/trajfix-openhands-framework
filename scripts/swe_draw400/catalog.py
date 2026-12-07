"""Enumerate the immutable official input before looking at any control outcome."""
import collections
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/openhands_teacher"))
from rebench_v21 import CALIBRATION, DATASET, REVISION
from rebench_v21.pool import PAPER, allocation, catalogue
from task import save

DATA = ROOT / "data/swe_rebench_v21/draw400_v1"
EVIDENCE = ROOT / "results/swe_rebench_v21_draw400_v1"
WORK = ROOT / ".runtime/swe_rebench_v21/draw400_v1"
SOURCE = ROOT / ".runtime/swe_rebench_v21/source" / REVISION
DB = WORK / "catalog.sqlite"
LANGS = ["cpp", "c", "php", "ts", "java", "rust", "js", "go", "python"]


def write_catalog():
    import pyarrow.parquet as pq
    spec = json.loads((SOURCE / "source.json").read_text())
    if spec["dataset"] != DATASET or spec["revision"] != REVISION:
        raise ValueError("Wrong source snapshot")
    (DATA / "inputs").mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    cat = catalogue()
    excluded = set(cat["repositories"]) | set(cat["aliases"]) | {x["canonical"] for x in cat["repositories"].values()}
    counts, langs = collections.Counter(), collections.Counter()
    byrepo = collections.defaultdict(set)
    total = 0
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        conn = sqlite3.connect(Path(tmp)/"catalog.sqlite")
        conn.execute("create table rows(id text primary key,repo text,lang text,pr integer,base text,image text,metadata_reason text,payload blob)")
        for filename, size, sha in spec["files"]:
            path = SOURCE / Path(filename).name
            with path.open("rb") as f:
                verified = hashlib.sha256()
                for part in iter(lambda: f.read(2**20), b""):
                    verified.update(part)
            if path.stat().st_size != size or verified.hexdigest() != sha:
                raise ValueError("Source shard changed: " + filename)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                records = []
                for row in batch.to_pylist():
                    total += 1
                    name, repo, lang = row["instance_id"], row["repo"].casefold(), row["language"]
                    number = name.rpartition("-")[2]
                    pr = int(number) if number.isdecimal() else 0
                    why = ""
                    if repo in excluded: why = "benchmark_name_or_alias"
                    elif name == CALIBRATION: why = "calibration"
                    elif lang not in LANGS: why = "outside_language_design"
                    elif "weak_f2p" in (row.get("quality_flags") or []): why = "weak_f2p"
                    elif not (pr and all(row.get(f) for f in ("problem_statement","patch","test_patch","base_commit","image_name","FAIL_TO_PASS"))
                            and re.fullmatch(r"[a-f0-9]{40}", row["base_commit"]) and re.search(r"@sha256:[a-f0-9]{64}$",row["image_name"])
                            and (row.get("install_config") or {}).get("test_cmd") and row["install_config"].get("log_parser")):
                        why = "missing_required_metadata"
                    if not why:
                        byrepo[repo].add(lang)
                        langs[lang] += 1
                    counts[why or "pending_identity"] += 1
                    raw = json.dumps(row,ensure_ascii=True,separators=(",",":")).encode()
                    records.append((name,repo,lang,pr,row["base_commit"],row["image_name"],why,zlib.compress(raw,1)))
                conn.executemany("insert into rows values(?,?,?,?,?,?,?,?)", records)
        conn.execute("create index by_repo on rows(repo)")
        conn.commit()
        conn.close()
        if total != 21272:
            raise ValueError(f"Incomplete snapshot ({total})")
        os.replace(Path(tmp)/"catalog.sqlite", DB)
    names = sorted(byrepo,key=lambda name:(min(LANGS.index(k) for k in byrepo[name]),name))
    save(DATA/"inputs/repositories.json", names)
    save(DATA/"inputs/source.json", spec)
    save(DATA/"inputs/plan.json", allocation())
    save(DATA/"inputs/metadata_counts.json", {"total":total,"categories":dict(counts),"eligible_by_language_before_id":dict(langs),"repositories_to_resolve":len(names)})
    print(json.dumps({"source_rows":total,"metadata":dict(counts),"languages":dict(langs),"repository_count":len(names)}),flush=True)


if __name__ == "__main__":
    write_catalog()
