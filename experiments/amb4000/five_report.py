"""Verify and index physical E1 records. Never run the teacher or select a strategy."""
from collections import Counter
from pathlib import Path

from analysis import describe, failed_kind, phases, table, verify_branch, verify_phase
from plan import DIRECT, E1, ROUNDS, eligible, positions, success
from runner import Guard, branch_spec, load, usage
from task import digest, read, save


def verify_inputs(out, items, cfg):
    """Preflight all T0s and the failure cohort before spending on the first repair."""
    if cfg.get("e1") != E1 or cfg["accepted"] != digest(items):
        raise ValueError("Changed E1 plan or accepted task list")
    guard = Guard(cfg["model"])
    failed = []
    for item in items:
        case = out/"cases"/item["id"]
        if (case/"archive.json").exists():
            raise ValueError("Archived first run in E0: "+item["id"])
        if read(case/"done0.json") != dict(stage=0, id=item["id"]):
            raise ValueError("Wrong E0 checkpoint: "+item["id"])
        b = read(case/"initial.json")
        if Path(b.get("trace") or "") != Path("base/trajectory.json") or b["phase"] != "base" or b.get("source_sha"):
            raise ValueError("Wrong T0 source: "+item["id"])
        verify_phase(case, b)
        if eligible(b):
            failed.append(item["id"])
            outcome = read(case/"base/official/outcome.json")
            if outcome["task_digest"] != item["task_sha"]:
                raise ValueError("Changed E0 task identity: "+item["id"])
            for key in ("fail_to_pass", "pass_to_pass"):
                tests = outcome.get(key)
                if isinstance(tests, dict) and b.get(key) != [sum(tests.values()), len(tests)]:
                    raise ValueError("Changed E0 test totals: "+item["id"])
        receipts = list((case/"base/private/requests").glob("*.json"))
        if not receipts:
            raise ValueError("Missing E0 model receipts: "+item["id"])
        for f in receipts:
            guard.validate(read(f))
    if failed != read(out/"cohort.json")["failed"]:
        raise ValueError("E0 failed-task cohort changed")


def verify_trial(case, base, slot, pos):
    folder = case/"trials"/slot
    mode = "direct" if slot == DIRECT else "fork"
    start = pos.get(slot)
    limit = ROUNDS[slot]
    expected = branch_spec(base, mode, start, limit)
    if read(folder/"branch.json") != expected:
        raise ValueError("Incorrect E1 branch identity: "+str(folder))
    b = load(case, slot)
    if (b["mode"] != mode or b["start"] != start or len(b["rounds"]) > limit or
            bool(b["first"]) != (slot != DIRECT and start is not None)):
        raise ValueError("Wrong E1 trial layout: "+str(folder))
    verify_branch(case, base, b)
    seq = phases(b)
    expected_phases = (["auto"] if b["first"] else []) + [
        f"fix{i+1}" for i in range(len(b["rounds"]))]
    if [p["phase"] for p in seq] != expected_phases:
        raise ValueError("Unordered E1 phases: "+str(folder))
    prior_step = 0
    for p in seq:
        w = folder/p["phase"]
        if read(w/"phase.json") != p or (p.get("trace") and
                Path(p["trace"]) != (w/"trajectory.json").relative_to(case)):
            raise ValueError("Mismatched phase receipt: "+str(w))
        if p["phase"].startswith("fix") and p.get("error_step") is not None:
            if p["error_step"] <= prior_step:
                raise ValueError("Non-progressive E1 correction: "+str(w))
            prior_step = p["error_step"]
    if seq and (b["status"] != seq[-1]["state"] or (
            eligible(seq[-1]) and seq[-1]["state"] == "failed" and len(b["rounds"]) < limit)):
        raise ValueError("Incomplete E1 branch: "+str(folder))
    if not seq and (slot == DIRECT or start is not None):
        raise ValueError("Missing E1 branch: "+str(folder))
    return b


def generate_five(out):
    """Report complete and partial cases without inventing missing trajectories."""
    cfg_file = out/"protocol.e1.json"
    cfg = read(cfg_file if cfg_file.exists() else out/"protocol.json")
    tasks = read(out/"accepted.json")
    if cfg["accepted"] != digest(tasks) or cfg["e1"] != E1:
        raise ValueError("Wrong cohort or five-branch design")
    guard = Guard(cfg["model"])
    status = Counter()
    models = Counter()
    initial, cases, branches, attempts, blocked = [], [], [], [], []
    finished = {}
    totals = Counter()
    for item in tasks:
        n = item["id"]
        c = out/"cases"/n
        for f in c.glob("**/private/requests/*.json"):
            rec = read(f)
            guard.validate(rec)
            models[rec["model"]] += 1
        for stage in (0, 1):
            if (c/f"blocked{stage}.json").exists() and not (c/f"done{stage}.json").exists():
                blocked.append(dict(id=n, **read(c/f"blocked{stage}.json")))
        if not (c/"initial.json").is_file():
            continue
        b = read(c/"initial.json")
        verify_phase(c, b)
        label = "solved" if success(b) else "eligible" if eligible(b) else b["stop"]
        status[label] += 1
        initial.append(dict(**item, initial=label, steps=b["steps"], **usage(c/"base")))
        if not eligible(b):
            continue
        complete = (c/"done1.json").is_file()
        if not (c/"positions.json").is_file() and not complete:
            continue
        anchors = read(c/"locator/anchors.json")
        pos = positions(anchors)
        if read(c/"positions.json") != pos:
            raise ValueError("Changed anchors: "+n)
        if any(p.name not in ROUNDS for p in (c/"trials").glob("*") if p.is_dir()):
            raise ValueError("Mixed E1 designs: "+n)
        loc = usage(c/"locator")
        kind = failed_kind(b)
        info = dict(id=n, cohort=item["cohort"], source=item["source"], language=item["language"],
                    kind=kind, t0_sha=b["trace_sha"], t0_trace=b["trace"],
                    h=pos.get("h1"), j=pos.get("j1"), k=anchors["k"]["step"] if anchors else None,
                    locator_calls=loc["calls"], locator_tokens=loc["tokens"], complete=complete)
        results = {}
        for slot in ROUNDS:
            folder = c/"trials"/slot
            if not complete and not (folder/"result.json").is_file():
                continue
            trial = verify_trial(c, b, slot, pos)
            seq = phases(trial)
            charged = Counter(calls=0, tokens=0, input=0, output=0)
            for phase in seq:
                root = folder/phase["phase"]
                cost = usage(root)
                charged.update(cost)
                tests = {k: phase.get(k) for k in ("fail_to_pass","pass_to_pass")}
                attempts.append(dict(id=n, slot=slot, phase=phase["phase"], kind=kind,
                    t0_sha=b["trace_sha"], source_sha=phase["source_sha"], start=trial["start"],
                    steps=phase.get("steps"), error_step=phase.get("error_step"),
                    proposals=phase.get("proposals"), stop=phase["stop"], state=phase["state"],
                    submitted=phase["stop"]=="finish", passed=phase["passed"],
                    trace=phase.get("trace"), trace_sha=phase.get("trace_sha"),
                    patch_sha=phase.get("patch_sha"), **tests, **cost))
            if charged != trial["usage"]:
                raise ValueError("E1 request totals changed: "+str(folder))
            results[slot] = trial
            info[slot] = trial["status"]
            branches.append(dict(id=n, slot=slot, start=trial["start"], kind=kind,
                t0_sha=b["trace_sha"], state=trial["status"], winner=trial["winner"],
                success=trial["success"], rounds=len(trial["rounds"]),
                submissions=sum(p["stop"]=="finish" for p in seq),
                trace=seq[-1].get("trace") if seq else None, **trial["usage"]))
        cases.append(info)
        if complete:
            finished[n] = results
            totals.update(loc)
            for result in results.values():
                totals.update(result["usage"])
    cohort_file = out/"cohort.json"
    if cohort_file.exists():
        failed = read(cohort_file)["failed"]
        if [x["id"] for x in initial if x["initial"]=="eligible"] != failed:
            raise ValueError("Changed T0 failure set")
        if (out/"stage1.json").exists() and (
                read(out/"stage1.json")["tasks"] != failed or set(finished) != set(failed)):
            raise ValueError("Inconsistent E1 completion markers")
    summaries = []
    for label, ids in (("E1",list(finished)),
                       ("E1new",[m["id"] for m in tasks if m["id"] in finished and m["cohort"]!="retained_400"])):
        for slot in ROUNDS:
            values = [[finished[n][slot]] for n in ids]
            summary = describe(slot, values)
            summary["fix4_wins"] = sum(b[0]["winner"]=="fix4" for b in values)
            costs = Counter(calls=0, tokens=0, input=0, output=0)
            for b in values:
                costs.update(b[0]["usage"])
            summaries.append(dict(view=label, **summary, **costs))
    rp = out/"report"
    rp.mkdir(exist_ok=True)
    for name, data in (("initial", initial), ("tasks", cases), ("branches", branches),
                       ("phases", attempts), ("summary", summaries)):
        table(rp/(name+".csv"), data)
    save(rp/"blocked.json", blocked)
    save(rp/"summary.json", dict(design=E1, initial=dict(status), model_receipts=dict(models),
        eligible=status["eligible"], complete_cases=len(finished), complete_case_usage=dict(totals),
        stage_complete={str(i):(out/f"stage{i}.json").is_file() for i in (0,1)}))
    print("E1 verified", len(finished), "/", status["eligible"], "failed cases,", len(branches), "stored branches")
