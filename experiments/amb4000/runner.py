"""Physical trials. Nothing in this module selects a branch by its score."""
import os
from collections import Counter
from contextlib import contextmanager

from plan import DIRECT, ROUNDS, eligible, positions, success
from task import read, save
from inputs import freeze


def model_config():
    request = os.environ.get("TRAJFIX_TEACHER_MODEL", "deepseekv4.1-1214")
    expected = os.environ.get("AMB_RESPONSE_MODEL", request)
    if "1214" not in (request+expected):
        raise ValueError("Specify the gateway's 1214 model ID or its pinned AMB_RESPONSE_MODEL")
    if not request or not expected:
        raise ValueError("Empty model")
    os.environ["TRAJFIX_TEACHER_MODEL"] = os.environ["TRAJFIX_AUDITOR_MODEL"] = request
    for k in ("BASE_URL","API_KEY"):
        if "TRAJFIX_TEACHER_"+k in os.environ:
            os.environ["TRAJFIX_AUDITOR_"+k] = os.environ["TRAJFIX_TEACHER_"+k]
    return {"requested": request, "expected": expected}


def tokens(rec):
    u = rec["usage"]
    if type(u.get("total_tokens")) is not int or u["total_tokens"] <= 0:
        raise ValueError("Cannot account for missing token usage")
    return u["total_tokens"]


def usage(path):
    total = Counter(calls=0, tokens=0, output=0, input=0)
    for f in path.glob("**/private/requests/*.json"):
        rec = read(f)
        total.update(calls=1, tokens=tokens(rec), output=rec["usage"]["completion_tokens"],
                     input=rec["usage"]["prompt_tokens"])
    return dict(total)


class Guard:
    def __init__(self, cfg):
        self.cfg = cfg

    def validate(self, rec):
        if rec["requested"] != self.cfg["requested"] or rec["model"] != self.cfg["expected"]:
            raise RuntimeError(f"Model drift: requested {rec['requested']}, received {rec['model']}")
        tokens(rec)

    def before(self, history, tools):
        pass

    def after(self, rec):
        self.validate(rec)


@contextmanager
def governed(guard):
    from paper_models import request_guard
    key = request_guard.set(guard)
    try:
        yield
    finally:
        request_guard.reset(key)


def recorded(path, fn):
    if not path.is_file():
        save(path, fn())
    return read(path)


def branch_spec(base, mode, start, rounds, first=None):
    return dict(base=base["trace_sha"], mode=mode, start=start, rounds=rounds,
                first=first and first["trace_sha"], previous=[])


def branch(engine, folder, base, mode, start=None, *, first=None, rounds=2):
    """Only the designated direct branch has a four-round budget."""
    spec = branch_spec(base, mode, start, rounds, first)
    freeze(folder/"branch.json", spec)
    result = folder/"result.json"
    if result.exists():
        return read(result)
    if first is None and mode in ("sample","fork") and (mode!="fork" or start is not None):
        first = recorded(folder/"auto"/"phase.json",
                         lambda: engine.rollout(folder/"auto", base if start else None, start))
    passes = []
    if mode == "fork" and first is None:
        state, won = "no_anchor", None
    else:
        current = first or base
        while mode != "sample" and eligible(current) and len(passes) < rounds:
            if passes and current["state"] != "failed":
                break
            d = folder/("fix"+str(len(passes)+1))
            current = recorded(d/"phase.json", lambda: engine.repair(d, current, passes[-1] if passes else None))
            passes.append(current)
        won = current["phase"] if success(current) else None
        state = current["state"]
    record = dict(mode=mode, start=start, first=first, rounds=passes, success=bool(won),
                  winner=won, status=state, usage=usage(folder))
    save(result, record)
    return record


def load(case, slot):
    return read(case/"trials"/slot/"result.json")


def trial(engine, case, base, slot, pos):
    folder = case/"trials"/slot
    mode = "direct" if slot == DIRECT else "fork"
    return branch(engine, folder, base, mode, pos.get(slot), rounds=ROUNDS[slot])


def legacy_trial(engine, case, base, slot, pos):
    folder = case/"trials"/slot
    if slot.startswith("trajfix"):
        return branch(engine, folder, base, "direct")
    if slot.startswith("resample"):
        return branch(engine, folder, base, "sample")
    if slot.startswith("restart_fix"):
        auto = load(case,"resample"+slot[-1])["first"]
        return branch(engine, folder, base, "extend", first=auto)
    return branch(engine, folder, base, "fork", pos.get(slot))


def trials(engine, case, base, stage, cfg, item, repeat=None):
    if stage == 5:
        raise ValueError("E5 is offline. Use run.sh budget.")
    if stage == 1:
        if not eligible(base):
            raise ValueError("E1 requires a submitted, officially failed T0")
        from engine import locate
        anchors = locate(engine.task,engine.trace(base),case/"locator")
        pos = positions(anchors,item["id"])
        freeze(case/"positions.json",pos)
        # A replay mismatch should not prevent other independent branches running.
        from paper_repair import PrefixMismatch
        blocked = {}
        for slot in ROUNDS:
            try:
                trial(engine, case, base, slot, pos)
            except PrefixMismatch as exc:
                blocked[slot] = exc.detail
                save(case/"trials"/slot/"blocked.json", exc.detail)
        if blocked:
            raise PrefixMismatch({"reason": "blocked_branches", "branches": blocked})
        return
    from legacy_plan import branches, EXTRA
    pos = read(case/"positions.json")
    if stage == 2:
        for slot in branches("restart_fix"):
            legacy_trial(engine,case,base,slot,pos)
    elif stage == 3:
        for method in EXTRA:
            for slot in branches(method):
                legacy_trial(engine,case,base,slot,pos)
    elif stage == 4:
        for slot in branches("amb",pos.get("h1")):
            auto = load(case,slot)["first"]
            if auto and eligible(auto):
                d = case/"pairs"/slot
                freeze(d/"pair.json",dict(t0=base["trace_sha"], t1=auto["trace_sha"], slot=slot))
                branch(engine,d,base,"direct")
    elif stage == 6:
        slot = repeat["slot"]
        first = load(case,slot)["first"]
        if not eligible(first):
            raise ValueError("Not a failed T1")
        # The original pairing is draw 1. Four new draws per side.
        for i in range(2,6):
            for side, origin in (("T0",base),("T1",first)):
                branch(engine,case/"repeats"/slot/side/str(i),origin,"direct")
    else:
        raise ValueError(stage)
