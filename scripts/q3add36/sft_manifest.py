"""Training manifest shared by Qwen's offline data check and the two-rank LoRA runner."""
import argparse
import hashlib
import json
from pathlib import Path

from common500 import ROOT, STUDY, read, sha

FORMAT = "qwen3-openhands-trajectories-v1"
CLASSES = ("Solved", "Recovered", "Unrepaired", "Resampled")
ARMS = {"Solved": ("Solved",), **{"Solved+" + name: ("Solved", name) for name in CLASSES[1:]}}
ALIASES = {"B": "Solved", "C": "Solved+Recovered"}


def project_path(path):
    result = (ROOT / path).resolve()
    if not result.is_relative_to(ROOT) or result == ROOT:
        raise ValueError(f"Path must be inside {ROOT}: {path}")
    return result


def sample_id(issue, group, trace, paired=None):
    # The collector's identifiers never contain '/'. Repeated failures have distinct recovery partners.
    parts = (issue, group, trace) if paired is None else (issue, group, trace, "for", paired)
    if any(not isinstance(x, str) or not x or "/" in x or x in (".", "..") for x in parts):
        raise ValueError("Invalid trajectory or pairing identifier")
    return "/".join(parts)


def arm_for(name, manifest):
    if manifest is None:
        if name not in ("B", "C"):
            raise ValueError("The legacy experiment accepts B or C")
        return name
    name = ALIASES.get(name, name)
    if name not in ARMS:
        raise ValueError(f"Unknown paper arm {name!r}; choose from {list(ARMS)}")
    return name


def paper_index(rows):
    classes = {name: [] for name in CLASSES}
    recovered, unrepaired, originals = {}, {}, {}
    direct, failed = set(), set()
    for key, row in sorted(rows.items()):
        group, issue, trace = row["class"], row["instance_id"], row["trajectory_id"]
        partner, parent = row["paired_recovery"], row["initial_failure_id"]
        if group not in classes or sample_id(issue, group, trace, partner) != key:
            raise ValueError(f"Invalid sample key {key!r}")
        if group != "Unrepaired" and partner is not None:
            raise ValueError(f"Unexpected paired_recovery on {key}")
        if group == "Solved":
            if parent is not None or issue in direct:
                raise ValueError(f"Conflicting initial success for {issue}")
            direct.add(issue)
        else:
            if not isinstance(parent, str) or not parent:
                raise ValueError(f"Missing initial failure on {key}")
            failed.add(issue)
        if group == "Recovered":
            recovered[issue, trace] = key
        if group == "Unrepaired":
            if trace != parent or not isinstance(partner, str) or not partner:
                raise ValueError(f"Invalid original failure on {key}")
            if (issue, partner) in unrepaired:
                raise ValueError(f"Two failed slots assigned to the same recovery {issue}/{partner}")
            unrepaired[issue, partner] = key
            signature = row["conversation_sha256"], row["stop"]
            if originals.setdefault((issue, trace), signature) != signature:
                raise ValueError(f"Different copies of the original failure {issue}/{trace}")
        classes[group].append(key)
    if direct & failed:
        raise ValueError(f"Initial success also labeled as an initial failure: {min(direct & failed)}")
    if recovered.keys() != unrepaired.keys():
        missing = min(recovered.keys() ^ unrepaired.keys())
        raise ValueError(f"Missing counterpart for {missing[0]}/{missing[1]}")
    pairs = []
    for pair in sorted(recovered):
        win, loss = recovered[pair], unrepaired[pair]
        if rows[win]["initial_failure_id"] != rows[loss]["trajectory_id"]:
            raise ValueError(f"Recovery {win} belongs to a different original failure")
        pairs.append({"recovered": win, "unrepaired": loss})
    groups = {arm: [key for group in members for key in classes[group]] for arm, members in ARMS.items()}
    return classes, groups, pairs


def statistics(rows, keys):
    return {"trajectories": len(keys), "issues": len({rows[k]["instance_id"] for k in keys}),
            "assistant_targets": sum(rows[k]["targets"] for k in keys),
            "full_tokens": sum(rows[k]["full_tokens"] for k in keys),
            "multiwindow_trajectories": sum(len(rows[k]["chunks"]) > 1 for k in keys)}


def load_manifest(value):
    path = project_path(value)
    if path.name != "train.json" or path.parent.name != "data":
        raise ValueError("Expected a prepared data/train.json")
    data = read(path)
    if data.get("format") != FORMAT:
        raise ValueError("Expected the OpenHands JSONL training format")
    rows = data["rows"]
    classes, groups, pairs = paper_index(rows)
    if data["classes"] != classes or data["groups"] != groups or data["pairs"] != pairs:
        raise ValueError("Stored training groups or recovery pairs disagree with the individual records")
    if data["stats"] != {arm: statistics(rows, keys) for arm, keys in groups.items()}:
        raise ValueError("Stored trajectory or target-token counts disagree with the groups")
    return path, data


def training_input(arm, manifest):
    arm = arm_for(arm, manifest)
    if manifest is None:
        path = STUDY / "data/train.json"
        data = read(path)
        if len(data["groups"][arm]) != {"B": 278, "C": 314}[arm]:
            raise ValueError("The legacy experiment manifest has changed")
    else:
        path, data = load_manifest(manifest)
    if not data["groups"][arm]:
        raise ValueError(f"No training samples in {arm}")
    return arm, path, data


def epoch_batches(keys, epoch, seed, batch_size, paired_slots=None):
    # A failed-control occurrence occupies its recovery partner's shuffle slot.
    slots = paired_slots or {}
    order = sorted(keys, key=lambda k: hashlib.sha256(f"{seed}|{epoch}|{slots.get(k, k)}".encode()).digest())
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def rank_lanes(rows, picks, world):
    lanes, loads = [[] for _ in range(world)], [0] * world
    def length(key):
        return sum(chunk["tokens"] for chunk in rows[key]["chunks"])
    for key in sorted(picks, key=length, reverse=True):
        lane = min(range(world), key=loads.__getitem__)
        lanes[lane].append(key)
        loads[lane] += length(key)
    return lanes


def validate_arrays(path, data, keys):
    import numpy as np

    root = (path.parent / "tokens").resolve()
    seen = {}
    for key in keys:
        row = data["rows"][key]
        total, previous = 0, -1
        for chunk in row["chunks"]:
            file = project_path(chunk["path"])
            if not file.is_relative_to(root):
                raise ValueError(f"Token file outside this dataset: {file}")
            identity = (chunk["sha256"], chunk["tokens"], chunk["targets"])
            if file not in seen:
                if sha(file) != identity[0]:
                    raise ValueError(f"Token file checksum mismatch: {file}")
                with np.load(file, allow_pickle=False) as part:
                    ids, pos = part["ids"], part["pos"]
                if (ids.ndim != 1 or pos.ndim != 1 or ids.dtype.kind not in "iu" or pos.dtype.kind not in "iu"
                        or len(ids) != identity[1] or len(pos) != identity[2] or len(ids) > data["context"]
                        or not len(pos) or pos[0] < 1 or pos[-1] >= len(ids) or not (pos[1:] > pos[:-1]).all()):
                    raise ValueError(f"Invalid input tokens or assistant mask for {key}")
                seen[file] = identity, int(pos[0]), int(pos[-1])
            known, first, last = seen[file]
            start = chunk["start"]
            if known != identity or start < 0 or start + chunk["tokens"] > row["full_tokens"] or start + first <= previous:
                raise ValueError(f"Invalid or overlapping target positions for {key}")
            previous = start + last
            total += chunk["targets"]
        if total == 0 or total != row["targets"]:
            raise ValueError(f"Target count mismatch on {key}")


def check(manifest, selected=None):
    path, data = load_manifest(manifest)
    groups = [arm_for(selected, manifest)] if selected else list(ARMS)
    keys = sorted({k for arm in groups for k in data["groups"][arm]})
    validate_arrays(path, data, keys)
    return {"manifest": str(path), "class_counts": {k: len(v) for k, v in data["classes"].items()},
            "recovery_pairs": len(data["pairs"]), "arms": {a: data["stats"][a] for a in groups}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "locate"))
    cli.add_argument("manifest")
    cli.add_argument("arm", nargs="?")
    args = cli.parse_args()
    if args.action == "check":
        print(json.dumps(check(args.manifest, args.arm), indent=2))
    else:
        arm, path, data = training_input(args.arm, args.manifest)
        validate_arrays(path, data, data["groups"][arm])
        folder = project_path(path.parent.parent / "training" / arm)
        for f in (folder / "config.json", folder / "resume.json", folder / "done.json"):
            if f.exists() and read(f).get("input_sha256") != sha(path):
                raise ValueError(f"Checkpoint belongs to a different input manifest: {f}")
        print(folder)
