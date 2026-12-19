"""Physical trials. Nothing in this module selects a branch by its score."""
import json
import os
from collections import Counter
from contextlib import contextmanager

from plan import BUDGET_ARMS, EXTRA, LEVELS, branches, eligible, success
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


class Exhausted(RuntimeError):
    pass


class Guard:
    def __init__(self, cfg, cap=None, spent=0):
        self.cfg, self.cap, self.spent = cfg, cap, spent

    def validate(self, rec):
        if rec["requested"] != self.cfg["requested"] or rec["model"] != self.cfg["expected"]:
            raise RuntimeError(f"Model drift: requested {rec['requested']}, received {rec['model']}")
        tokens(rec)

    def before(self, history, tools):
        if self.cap is None:
            return
        # Conservative byte reservation for the prompt, native-tool envelope and full output.
        size = len(json.dumps([history,tools], ensure_ascii=False).encode())
        if self.spent + size + 128*len(history) + 4096 + 32768 > self.cap:
            raise Exhausted("Insufficient budget for another complete request")

    def after(self, rec):
        self.validate(rec)
        self.spent += tokens(rec)
        if self.cap is not None and self.spent > self.cap:
            raise RuntimeError("Provider usage exceeded reservation; invalidate this cell")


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


def branch(engine, folder, base, mode, start=None, *, first=None, prior=(), rounds=2):
    """Reuse a fresh submission in E2, or append fix3 in E5 without replaying paid samples."""
    spec = dict(base=base["trace_sha"], mode=mode, start=start, rounds=rounds,
                first=first and first["trace_sha"], previous=[q.get("trace_sha") for q in prior])
    freeze(folder/"branch.json", spec)
    result = folder/"result.json"
    if result.exists():
        return read(result)
    if first is None and mode in ("sample","fresh_fix","fork") and (mode!="fork" or start is not None):
        first = recorded(folder/"auto"/"phase.json",
                         lambda: engine.rollout(folder/"auto", base if start else None, start))
    passes = list(prior)
    if mode == "fork" and first is None:
        state, won = "no_anchor", None
    else:
        current = passes[-1] if passes else first or base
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
    if slot.startswith("trajfix"):
        return branch(engine, folder, base, "direct")
    if slot.startswith("resample"):
        return branch(engine, folder, base, "sample")
    if slot.startswith("restart_fix"):
        auto = load(case,"resample"+slot[-1])["first"]
        return branch(engine, folder, base, "extend", first=auto)
    return branch(engine, folder, base, "fork", pos.get(slot))


def trials(engine, case, base, stage, cfg, item, repeat=None):
    if stage == 1:
        from engine import locate
        anchors = locate(engine.task,engine.trace(base),case/"locator")
        pos = positions(anchors,item["id"])
        freeze(case/"positions.json",pos)
        for slot in (*branches("resample"),*branches("trajfix"),*SLOTS):
            trial(engine,case,base,slot,pos)
        return
    pos = read(case/"positions.json")
    if stage == 2:
        for slot in branches("restart_fix"):
            trial(engine,case,base,slot,pos)
    elif stage == 3:
        for method in EXTRA:
            for slot in branches(method):
                trial(engine,case,base,slot,pos)
    elif stage == 4:
        for slot in branches("amb",pos.get("h1")):
            auto = load(case,slot)["first"]
            if auto and eligible(auto):
                d = case/"pairs"/slot
                freeze(d/"pair.json",dict(t0=base["trace_sha"], t1=auto["trace_sha"], slot=slot))
                branch(engine,d,base,"direct")
    elif stage == 5:
        for original in branches("trajfix"):
            b = load(case,original)
            if len(b["rounds"]) == 2 and eligible(b["rounds"][-1]):
                branch(engine,case/"third"/original,base,"direct",prior=b["rounds"],rounds=3)
        for method in BUDGET_ARMS:
            for level in LEVELS:
                capped(engine,case,base,method,pos,cfg,level)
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


def capped(engine, case, base, method, pos, cfg, level):
    d = case/"budget"/method/str(level)
    limit = cfg["budget"]*level//100
    locator = usage(case/"locator")["tokens"] if method in ("hhh","hjk","amb") else 0
    freeze(d/"budget.json",dict(cap=limit,locator=locator))
    if (d/"outcome.json").is_file():
        return
    guard = Guard(cfg["model"],limit,locator+usage(d)["tokens"])
    if guard.spent > limit:
        if locator <= limit:
            raise RuntimeError("Invalid budget ledger")
        save(d/"outcome.json",dict(cap=limit,spent=0,completed=0,passes=0,status="locator_exceeds_cap"))
        return
    starts = [pos.get(k) for k in branches(method,pos.get("h1"))]
    mode = "direct" if method=="trajfix" else "fresh_fix" if method=="restart_fix" else "fork"
    done = passed = 0
    with governed(guard):
        try:
            if mode=="fork" and not pos:
                raise Exhausted()
            while True:
                start = starts[done%3]
                trial_dir = d/str(done+1)
                # New fresh draws and subsequent repairs share this cap.
                data = branch(engine,trial_dir,base,"fork" if mode=="fork" else mode,start)
                if not data["usage"]["calls"]:
                    raise RuntimeError("No budget progress")
                done += 1
                passed += int(data["success"])
        except Exhausted:
            pass
    freeze(d/"outcome.json",dict(cap=limit, spent=guard.spent, completed=done, passes=passed,
                                status="capped" if pos or mode!="fork" else "no_anchor"))
