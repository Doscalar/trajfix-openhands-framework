"""Frozen experimental design. No model, dataset or OpenHands imports."""
import hashlib
import json
import random
from collections import defaultdict


def seed_for(seed, *parts):
    payload = json.dumps([seed, *parts], separators=(",", ":"), ensure_ascii=True)
    return int(hashlib.sha256(payload.encode()).hexdigest(), 16)


def stratified(records, size, seed):
    """Largest remainder with a stable draw independent of completion order."""
    buckets = defaultdict(list)
    for record in records:
        buckets[record["language"]].append(record["id"])
    total = sum(map(len, buckets.values()))
    if not total:
        return []
    size = min(size, total)
    quota = {k: size * len(v) // total for k, v in buckets.items()}
    order = sorted(buckets, key=lambda k: (-(size * len(buckets[k]) % total), k))
    for k in order[:size - sum(quota.values())]:
        quota[k] += 1
    return sorted(n for k, ids in buckets.items()
                  for n in sorted(ids, key=lambda x: seed_for(seed, "subset", k, x))[:quota[k]])


def starts(anchors, name, seed, gap):
    """1-based indices of the first tool to discard. Never reset HJK to step 1."""
    h, j, k = (anchors[a]["step"] for a in "hjk")
    if not 1 < h <= j <= k:
        raise ValueError("Invalid anchor order")
    rng = random.Random(seed_for(seed, "random", name))
    pool = list(range(2, k))
    # Degenerate k=2 has no strictly earlier non-initial position.
    choices = rng.sample(pool, 3) if len(pool) >= 3 else rng.choices(pool or [k], k=3)
    return {"hjk": [h, j, k], "h_only": [h]*3, "j_only": [j]*3, "k_only": [k]*3,
            "random": choices, "fixed": [max(2, k-gap)]*3}


def eligible(stage):
    return stage["stop"] == "finish" and stage["passed"] is False


def success(stage):
    return stage["stop"] == "finish" and stage["passed"] is True


def execute(engine, folder, base, mode, start=None):
    """One independent branch. Mode 'old' also uses this unconditioned T0 repair path."""
    first = None
    rounds = []
    source = base
    if mode != "trajfix":
        first = engine.rollout(folder/"auto", None if mode == "resample" else base, start)
        source = first
    if mode != "resample" and eligible(source):
        previous = None
        for i in (1, 2):
            stage = engine.repair(folder/("fix" + str(i)), source, previous)
            rounds.append(stage)
            if stage["state"] != "failed" or not eligible(stage):
                break
            source = previous = stage
    last = rounds[-1] if rounds else first
    if last is None:
        raise ValueError("TrajFix requires a submitted unsuccessful base")
    return {"mode": mode, "start": start, "first": first, "rounds": rounds,
            "success": success(last), "winner": last["phase"] if success(last) else None,
            "status": last["state"]}


def matched(engine, folder, base, main):
    """Only T1 failures are eligible for an additional, independent T0 repair."""
    first = main["first"]
    if not eligible(first):
        return None
    if not main["rounds"] or main["rounds"][0]["source_sha"] != first["trace_sha"]:
        raise ValueError("Unpaired T1 correction")
    old = execute(engine, folder, base, "trajfix")
    if old["rounds"][0]["source_sha"] != base["trace_sha"]:
        raise ValueError("Unpaired T0 correction")
    return {"t0_sha": base["trace_sha"], "t1_sha": first["trace_sha"],
            "old": old, "new": main}
