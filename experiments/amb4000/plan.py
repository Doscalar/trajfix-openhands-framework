"""Frozen design. All routing is a function of the original diagnosis, never of scores."""
from collections import defaultdict
import itertools
import random
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "paired1214"))
sys.path.insert(0, str(ROOT / "scripts/openhands_teacher"))
from design import seed_for, stratified, eligible, success

SEED = 1214
THRESHOLD = 3
EXPERIMENTS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12)
MAIN = ("resample", "trajfix", "hhh", "hjk", "amb", "restart_fix")
EXTRA = ("jjj", "kkk", "random", "fixed", "relative", "distance")
SLOTS = ("h1", "h2", "h3", "j1", "k1")
BUDGET_ARMS = ("trajfix", "restart_fix", "hhh", "hjk", "amb")
LEVELS = (50, 100, 150)


def route(h, threshold=THRESHOLD):
    if type(h) is not int or h < 2:
        raise ValueError("Missing/invalid h is not an early anchor")
    return "hhh" if h <= threshold else "hjk"


def branches(method, h=None):
    if method == "amb":
        if h is None:
            return ["h1", "j1", "k1"]  # all are recorded as no_anchor
        method = route(h)
    if method == "hhh":
        return ["h1", "h2", "h3"]
    if method == "hjk":
        return ["h1", "j1", "k1"]
    if method not in (*EXTRA, "resample", "trajfix", "restart_fix"):
        raise ValueError(method)
    return [method + str(i) for i in range(1, 4)]


def positions(anchors, name):
    if not anchors:
        return {}
    h, j, k = [anchors[x]["step"] for x in "hjk"]
    if not 2 <= h <= j <= k:
        raise ValueError("Nonmonotone anchors")
    from design import starts
    common = starts(anchors, name, SEED, 5)
    rng = random.Random(seed_for(SEED, "distance", name))
    pool = list(range(2, k + 1))
    near = []
    for p in (h, j, k):
        # Same distance band (+/- 10% of k). Avoid the selected semantic step.
        choices = [a for a in pool if a != p and abs(p - a) <= max(1, round(.1 * k))]
        near.append(rng.choice(choices or [p]))
    controls = {"jjj": [j]*3, "kkk": [k]*3, "random": common["random"],
                "fixed": common["fixed"], "relative": [max(2, round(x*k/4)) for x in (1, 2, 3)],
                "distance": near}
    return {**dict(zip(SLOTS, [h, h, h, j, k])),
            **{slot: x for m, vals in controls.items() for slot, x in zip(branches(m), vals)}}


def select(records, count=240):
    # Primary inference uses new issues. Never pad a shortfall with development cases.
    pool = [{**r, "language": r["source"] + "/" + r["language"]} for r in records
            if r["cohort"] != "retained_400"]
    return stratified(pool, count, SEED)


def repeat_sample(pairs, per_route=60):
    """One pair per task. Match HJK slots to distinct tasks by augmenting paths."""
    groups = defaultdict(list)
    for p in pairs:
        groups[p["route"], p["slot"][0]].append(p)
    selected = []
    for policy, kinds in (("hhh", "h"), ("hjk", "hjk")):
        pools = {k: sorted(groups[policy, k], key=lambda p: seed_for(SEED, "repeat", p["id"], p["slot"]))
                 for k in kinds}
        taken = {}
        def place(k, seen):
            for p in pools[k]:
                n = p["id"]
                if n in seen:
                    continue
                seen.add(n)
                if n not in taken or place(taken[n]["slot"][0], seen):
                    taken[n] = p
                    return True
            return False
        for i in range(per_route):
            if not place(kinds[i % len(kinds)], set()):
                if not any(place(k, set()) for k in kinds):
                    break
        selected.extend(taken.values())
    return sorted(selected, key=lambda p: p["id"])


def offline(positions_by_id, shuffled=100):
    """Yield method -> physical slots. Preserve the number of HHH assignments per shuffle."""
    by_h = {n: p.get("h1") for n, p in positions_by_id.items()}
    ids = sorted(n for n, h in by_h.items() if h is not None)
    for t in (2, 3, 4, 5, 10):
        yield "threshold_" + str(t), {n: branches(route(h, t)) if h else branches("amb") for n, h in by_h.items()}
    yield "reverse", {n: branches("hjk" if h and h <= THRESHOLD else "hhh") for n, h in by_h.items()}
    early = sum(by_h[n] <= THRESHOLD for n in ids)
    for i in range(shuffled):
        chosen = set(random.Random(seed_for(SEED, "gate", i)).sample(ids, early))
        yield f"shuffle_{i:03}", {n: branches("hhh" if n in chosen else "hjk") for n in by_h}


def combinations():
    pool = {"h": ["h1", "h2", "h3"], "j": ["j1", "jjj1", "jjj2", "jjj3"],
            "k": ["k1", "kkk1", "kkk2", "kkk3"]}
    for label in ("h", "j", "k", "hh", "hj", "hk", "jk", "hhh", "hhj", "hhk", "hjj", "hjk", "jjj", "kkk"):
        choices = [list(itertools.combinations(slots, label.count(k))) for k, slots in pool.items()]
        yield label, [sum(p, ()) for p in itertools.product(*choices)]
