"""Shared paths, checkpoint identity, four-trial accounting and atomic state."""
import fcntl
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q3 = ROOT / "scripts/q3add36"
sys.path.append(str(Q3))
from common500 import atomic, digest, read, sha
from sft_manifest import ARMS, arm_for, load_manifest, project_path

DATA = ROOT / "data/qwen3_downstream_v1"
CACHE = ROOT / ".runtime/qwen3_downstream_v1"
OUT = ROOT / "results/qwen3_downstream_v1"
BASE = ROOT / ".runtime/qwen3_8b_lora/model"
GGUF = ROOT / ".runtime/qwen3_trajfix_add36/models/base-f16.gguf"
POLICY_PY = ROOT / ".runtime/qwen3_8b_lora/venv/bin/python"
OH_PY = ROOT / ".runtime/qwen3_trajfix_add36/ohvenv/bin/python"
TRIALS = (1, 2, 3, 4)
LIMIT = 300
CONTEXT = 131072
PROTOCOL = "openhands-qwen3-downstream-v1"
BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
TRAIN_SEAL = ROOT / "data/swe_rebench_v21/draw400_v1/frozen/manifest.jsonl"
TRAIN_SHA = "cebab24af2dd753b8cbebcf8df897df3dfcdde4bf28fdb9cd1307bd64935b27a"


def ident(value):
    if not re.fullmatch(r"[A-Za-z0-9][\w.+-]{0,239}", value, re.ASCII):
        raise ValueError("Invalid identifier")
    return value


def weights(manifest, arm):
    source = project_path(Path(manifest))
    source, m = load_manifest(source)
    name = arm_for(arm, m) if arm != "A" else "A"
    cohort_hash = TRAIN_SHA
    if "amb_group" in m:
        import hashlib
        root = source.parents[3]
        if (root.parent != ROOT/"results/amb4000" or
                source != root/"students"/ident(m["amb_group"])/"data/train.json"):
            raise ValueError("Invalid AMB student path")
        accepted = read(root/"accepted.json")
        cohort_hash = hashlib.sha256(json.dumps(accepted,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
        protocol = read(root/"protocol.json")
        if (len(accepted)!=4000 or cohort_hash!=protocol["accepted"] or cohort_hash!=m["amb_accepted"]
                or sha(root/"export/selections.json")!=m["amb_export_sha"]
                or protocol["selection"]!=sha(ROOT/"experiments/amb4000/external4000_v1/SHA256SUMS")):
            raise ValueError("Changed AMB training population")
        eligible = {item["id"] for item in accepted}
        if len(eligible)!=4000:
            raise ValueError("Duplicate AMB instance")
    else:
        if sha(TRAIN_SEAL) != TRAIN_SHA:
            raise ValueError("Frozen external training manifest has changed")
        eligible = {json.loads(line)["instance_id"] for line in TRAIN_SEAL.read_text().splitlines()}
    outside = {row["instance_id"] for row in m["rows"].values()} - eligible
    if outside:
        raise ValueError("Training manifest contains tasks outside the frozen cohort")
    binding = {"arm": name, "manifest_sha256": sha(source), "training_pool_sha256": cohort_hash,
               "base_revision": BASE_REVISION}
    if "amb_group" in m:
        binding["amb_group"] = m["amb_group"]
    if name == "A":
        return binding, None
    folder = source.parent.parent / "training" / name
    done = read(folder / "done.json")
    trained = read(folder / "config.json")
    if (trained.get("base_revision"), trained.get("input_sha256"), trained.get("arm")) != (
            BASE_REVISION, binding["manifest_sha256"], name):
        raise ValueError("Training configuration belongs to another base, manifest or group")
    if done.get("input_sha256") != binding["manifest_sha256"]:
        raise ValueError("Training checkpoint belongs to a different manifest")
    ck = project_path(ROOT / done["checkpoint"])
    if ck.parent != folder.resolve():
        raise ValueError("Checkpoint is outside the selected training group")
    adapter = ck / "adapter_model.safetensors"
    if sha(adapter) != done["sha256"]:
        raise ValueError("Adapter checksum differs from training completion record")
    cfg = read(ck / "adapter_config.json")
    if cfg.get("peft_type") != "LORA":
        raise ValueError("Expected a PEFT LoRA adapter")
    binding.update(adapter_sha256=done["sha256"], adapter_config_sha256=sha(ck / "adapter_config.json"))
    return binding, ck


def seed(suite, issue, trial, call):
    if trial not in TRIALS or not 1 <= call <= LIMIT:
        raise ValueError("Invalid trial or call")
    return int(digest([PROTOCOL, suite, issue, trial, call])[:8], 16) & 0x7fffffff


@contextmanager
def lock(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fp:
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(fp, flags)
        except BlockingIOError:
            yield False
            return
        yield True


def private_path(path):
    p = Path(path).resolve()
    if not p.is_relative_to(ROOT) or p == ROOT:
        raise ValueError("Expected a path in the project")
    return p


def summarize(ids, records):
    expected = set(ids)
    if len(expected) != len(ids) or not expected:
        raise ValueError("Invalid benchmark population")
    by_id = {}
    for row in records:
        key = row["instance_id"], row["trial"]
        if key[0] not in expected or type(key[1]) != int or key[1] not in TRIALS or key in by_id:
            raise ValueError("Duplicate or unexpected trial " + str(key))
        if type(row["resolved"]) is not bool:
            raise ValueError("A final trial requires an official boolean verdict")
        by_id[key] = row["resolved"]
    n = len(expected)
    total = n * len(TRIALS)
    hits = sum(by_id.values())
    any_hit = len({i for (i, _), hit in by_id.items() if hit})
    complete = len(by_id) == total
    return {"tasks": n, "expected_trials": total, "scored_trials": len(by_id),
            "pending_trials": total - len(by_id), "resolved_trials": hits, "tasks_with_any_pass": any_hit,
            "complete": complete, "pass_at_1_pct": 100 * sum(hit for (_,trial),hit in by_id.items() if trial==1) / n if complete else None,
            "avg_at_4_pct": 100 * hits / total if complete else None,
            "pass_at_4_pct": 100 * any_hit / n if complete else None}
