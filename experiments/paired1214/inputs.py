"""Streaming local input adapters. No baked-in cohort, network lookup or paid calls."""
import json
import tarfile
from pathlib import Path

from task import Task, digest, exclusions, identifier, read, save
from rebench_v21.pool import CATALOG
from rebench_v21.profile import task_definition


def stream(path):
    if path.is_dir():
        root = path/"tasks" if (path/"tasks").is_dir() else path
        files = sorted(root.glob("*/task.json"))
        if not files:
            shards = sorted(root.glob("*.parquet"))
            if not shards:
                raise ValueError("Expected tasks/<ID>/task.json, a task.json file, JSONL or Parquet")
            for shard in shards:
                yield from stream(shard)
            return
        for p in files:
            yield read(p), p.parent
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                yield row, path.parent
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as fp:
            for line in fp:
                if line.strip():
                    yield json.loads(line), path.parent
    else:
        yield read(path), path.parent


def normalise(raw, parent, identities):
    linked = raw.get("base_file")
    if "task_file" in raw:
        task = read(parent/raw["task_file"])
        if raw.get("instance_id", task["id"]) != task["id"]:
            raise ValueError("Manifest and task ID differ")
    elif "instance_id" in raw and "install_config" in raw:
        name = raw["repo"].casefold()
        if name not in identities:
            raise ValueError("Supply --identities with a verified GitHub identity for " + name)
        task = task_definition(raw, identities[name])
        task["lowerdirs"] = [".runtime/swe_rebench_v21/images/" + task["image_digest"][7:] + "/rootfs"]
    else:
        task = raw
    identifier(task["id"])
    return task, parent/linked if linked else None


def find_base(root, name):
    files = [root/"cases"/name/"base.json", root/name/"base.json", root/(name+".json"), root/(name+".tar.xz")]
    hits = [p for p in files if p.is_file()]
    if len(hits) != 1:
        raise ValueError(f"Expected one base for {name} in {root}, found {len(hits)}")
    return hits[0]


def read_base(path, name):
    if not path.name.endswith(".tar.xz"):
        return read(path)
    expected = ("cases/"+name+"/base.json", "run/cases/"+name+"/base.json")
    found = None
    with tarfile.open(path, "r|xz") as archive:
        for member in archive:
            if member.name.removeprefix("./") in expected:
                if not member.isfile() or found is not None:
                    raise ValueError("Invalid or duplicate base entry in " + path.name)
                found = json.load(archive.extractfile(member))
    if found is None:
        raise ValueError("Archive missing base for " + name)
    return found


def load_task(row, cache=None, pull=False):
    if "rebench_v21" in row and pull:
        from rebench_v21.images import materialize
        materialize(row["rebench_v21"]["image_name"])
    return Task.from_dict(row, exclusions(CATALOG), image_cache=cache)


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen input differs at {path}. Choose a fresh run ID.")
    else:
        save(path, value)


def prepare(args, out, validate, controls):
    if args.images and args.pull_images:
        raise ValueError("Choose an existing external cache or pull into this checkout")
    identities = {}
    if args.identities:
        source = read(args.identities)
        for obj in source.values() if isinstance(source, dict) else source:
            key = obj["requested"].casefold()
            if key in identities and identities[key]["github_id"] != obj["github_id"]:
                raise ValueError("Ambiguous repository identity " + key)
            identities[key] = obj
    cache = args.images.resolve() if args.images else None
    previous = {}
    if (out/"inputs.json").exists():
        previous = {r["id"]:r for r in read(out/"inputs.json")["tasks"]}
    seen, records = set(), []
    for raw, parent in stream(args.dataset.resolve()):
        row, linked = normalise(raw, parent, identities)
        name = row["id"]
        if name in seen:
            raise ValueError("Duplicate task " + name)
        seen.add(name)
        if args.bases and linked:
            raise ValueError("Use either --bases or manifest base_file")
        path = find_base(args.bases, name) if args.bases else linked
        if previous and (name not in previous or (previous[name]["base_sha"] is not None) != bool(path)):
            raise ValueError("Input collection changed. Choose a fresh run ID.")
        case = out/"cases"/name
        task = load_task(row, cache, args.pull_images)
        stamp = {"id": name, "language": (task.v21 or {}).get("language") or "unknown",
                 "task_sha": task.identity, "image_sha": digest(task.image_config), "base_sha": None}
        freeze(case/"task.json", row)
        if path:
            base = read_base(path, name)
            validate(task, base)
            stamp["base_sha"] = digest(base)
            freeze(case/"archive.json", base)
        if args.controls:
            controls(task, case/"controls")
        records.append(stamp)
        if args.limit and len(records) >= args.limit:
            break
    if not records:
        raise ValueError("Empty dataset")
    manifest = {"images": str(cache) if cache else None, "tasks": sorted(records, key=lambda r:r["id"])}
    freeze(out/"inputs.json", manifest)
    return manifest


def restore(out, manifest, record):
    case = out/"cases"/record["id"]
    cache = Path(manifest["images"]) if manifest["images"] else None
    task = load_task(read(case/"task.json"), cache)
    if (task.id != record["id"] or task.identity != record["task_sha"] or
            digest(task.image_config) != record["image_sha"]):
        raise ValueError("Prepared task or image changed")
    if (case/"archive.json").exists() != (record["base_sha"] is not None):
        raise ValueError("Unexpected or missing original trace")
    if record["base_sha"] is not None and digest(read(case/"archive.json")) != record["base_sha"]:
        raise ValueError("Original trace changed")
    return task
