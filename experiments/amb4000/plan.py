"""Experiment 1 collects physical trajectories. No score or position selects an arm."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "paired1214"))
sys.path.insert(0, str(ROOT / "scripts/openhands_teacher"))
from design import seed_for, stratified, eligible, success

SEED = 1214
EXPERIMENTS = (0, 1)
DIRECT = "trajfix1"  # TrajFix-A is one progressive chain, with no independent B draw.
SLOTS = ("h1", "h2", "j1", "j2")
ROUNDS = {DIRECT: 4, **{slot: 2 for slot in SLOTS}}
MAX_SUBMISSIONS = sum(ROUNDS.values()) + len(SLOTS)
E1 = dict(version="five-branches-v1", rounds=ROUNDS, forks=list(SLOTS),
          order=list(ROUNDS), max_submissions=MAX_SUBMISSIONS,
          cross_branch_early_stop=False, resamples=0, anchors=["h", "j", "k"])


def positions(anchors, name=None):
    """k remains in locator/anchors.json. Only h and j start autonomous rollouts."""
    if not anchors:
        return {}
    h, j, k = (anchors[key]["step"] for key in "hjk")
    if any(type(i) is not int for i in (h, j, k)) or not 2 <= h <= j <= k:
        raise ValueError("Invalid rollback positions")
    return {"h1": h, "h2": h, "j1": j, "j2": j}


def select(records, count=240):
    # Primary inference uses new issues. Never pad a shortfall with development cases.
    pool = [{**r, "language": r["source"] + "/" + r["language"]} for r in records
            if r["cohort"] != "retained_400"]
    return stratified(pool, count, SEED)
