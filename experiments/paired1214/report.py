"""Derive all three comparisons from physical attempts. No model or sandbox calls."""
import csv
import json
import hashlib
import math
import random
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from design import eligible, success
from task import digest, read, save, within

MAIN = ("resample", "trajfix", "hjk")
ABLATIONS = ("h_only", "j_only", "k_only", "random", "fixed")
LABELS = ("auto_only", "repair_T0", "repair_T1")


def status(out):
    cases = out/"cases"
    print("tasks", len(list(cases.glob("*/task.json"))), "initial", len(list(cases.glob("*/initial.json"))))
    print("branches", dict(Counter(p.parent.parent.name for p in cases.glob("*/*/*/result.json"))))
    print("complete stages", [s for s in (1, 2, 3) if (out/f"stage{s}.json").is_file()])


def ratio(a, b):
    return round(a/b, 6) if b else None


def bootstrap_counts(rng, keys, weights, n):
    # Draw the same multinomial distribution without allocating one entry per issue.
    if not hasattr(rng, "binomialvariate"):
        return Counter(rng.choices(keys, weights, k=n))
    left = n
    counts = {}
    for key, weight in zip(keys, weights):
        count = rng.binomialvariate(n, weight/left) if n and weight < left else n
        counts[key] = count
        n -= count
        left -= weight
    return counts


def compare(a, b, seed):
    """Paired differences, resampling whole issues rather than individual branches."""
    if a.keys() != b.keys():
        raise ValueError("Paired denominators differ")
    groups = defaultdict(list)
    both = neither = left = right = 0
    for n in sorted(a):
        if len(a[n]) != len(b[n]):
            raise ValueError("Branch denominators differ")
        x, y = sum(a[n]), sum(b[n])
        groups[(y-x, len(a[n]))].append(n)
        if x and y:
            both += 1
        elif x:
            left += 1
        elif y:
            right += 1
        else:
            neither += 1
    n = left + right
    # Exact two-sided McNemar p-value, at task level.
    p = min(1, 2*sum(math.exp(math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)-n*math.log(2))
                     for i in range(min(left, right)+1))) if n else 1.0
    rng = random.Random(seed)
    draws = []
    keys, weights = list(groups), [len(v) for v in groups.values()]
    if keys:
        for _ in range(1000):
            counts = bootstrap_counts(rng, keys, weights, len(a))
            draws.append(sum(k[0]*v for k,v in counts.items()) / sum(k[1]*v for k,v in counts.items()))
        draws.sort()
    return dict(issues=len(a), both=both, neither=neither, first_only=left, second_only=right,
                first_only_ids=sorted(k for k in a if any(a[k]) and not any(b[k])),
                second_only_ids=sorted(k for k in a if any(b[k]) and not any(a[k])),
                mcnemar_exact_p=p if a else None,
                second_minus_first_branch_rate=ratio(sum(k[0]*w for k,w in zip(keys,weights)),
                                                    sum(k[1]*w for k,w in zip(keys,weights))),
                paired_issue_bootstrap_95=[draws[24],draws[974]] if draws else None)


def stats(data, counts):
    n, done = len(data), sum(any(v) for v in data.values())
    branches = sum(map(len, data.values()))
    passed = sum(sum(v) for v in data.values())
    result = dict(issues=n, solved=done, solved_rate=ratio(done,n), branches=branches,
                  successes=passed, branch_rate=ratio(passed,branches))
    for key in ("auto", "fix1", "fix2"):
        entries = counts[key+"_entered"]
        result.update({key+"_entered":entries, key+"_passed":counts[key],
                       key+"_rate":ratio(counts[key],entries)})
    for key in ("format_limit", "step_limit", "no_anchor", "no_admissible_step", "invalid_diagnosis"):
        result[key] = counts[key]
    return result


def phases(branch):
    return ([branch["first"]] if branch["first"] else []) + branch["rounds"]


def add(data, counts, name, branch):
    steps = phases(branch)
    ok = bool(steps and success(steps[-1]))
    if branch["success"] != ok or len(branch["rounds"]) > 2:
        raise ValueError("Invalid branch outcome")
    data[name].append(ok)
    if not steps:
        counts["no_anchor"] += 1
    for q in steps:
        k = q["phase"]
        counts[k+"_entered"] += 1
        counts[k] += int(success(q))
        if q["stop"] in ("format_limit", "step_limit"):
            counts[q["stop"]] += 1
        elif q["state"] in ("no_admissible_step", "invalid_diagnosis"):
            counts[q["state"]] += 1


def verify(case, q):
    if not q.get("trace"):
        if q["passed"] is not None or q["stop"] is not None:
            raise ValueError("Scored phase missing a trajectory")
        return
    fp = within(case, q["trace"])
    if hashlib.sha256(fp.read_bytes()).hexdigest() != q["trace_sha"]:
        raise ValueError("Trajectory hash mismatch at " + str(fp))
    patch = fp.parent/"candidate.patch"
    if hashlib.sha256(patch.read_bytes()).hexdigest() != q["patch_sha"]:
        raise ValueError("Patch hash mismatch at " + str(fp))
    if q["stop"] == "finish":
        s = read(fp.parent/"official/outcome.json")
        if (q["passed"] is not s["passed"] or s.get("patch_sha256", q["patch_sha"]) != q["patch_sha"]
                or s.get("task", case.name) != case.name):
            raise ValueError("Score mismatch at " + str(fp))
        if success(q):
            tr = read(fp)
            if (tr["stop"] != "finish" or tr.get("public_notices") or tr["score"] != s or
                    tr["steps"][-1]["action"]["tool_calls"][0]["function"]["name"] != "finish"
                    or tr["patch"].encode("utf8","surrogateescape") != patch.read_bytes()):
                raise ValueError("Invalid winning trace at " + str(fp))


def chain(branch, base, method):
    source = base["trace_sha"]
    if method == "resample":
        source = None
    previous = base
    for pos, stage in enumerate(phases(branch)):
        if stage["source_sha"] != source:
            raise ValueError("Mismatched source hash")
        if stage["phase"].startswith("fix"):
            if not eligible(previous) or method == "resample":
                raise ValueError("Correction on a successful or unsubmitted attempt")
            if stage["phase"] == "fix2" and previous["state"] != "failed":
                raise ValueError("Unjustified second correction")
        source = stage.get("trace_sha")
        previous = stage


def generate(out):
    manifest, cohort, cfg = (read(out/n) for n in ("inputs.json","cohort.json","protocol.json"))
    if digest(manifest) != cfg["manifest"]:
        raise ValueError("Changed cohort inputs")
    failures, subset = set(cohort["failures"]), set(cohort["subset"])
    if not failures.issuperset(subset):
        raise ValueError("Subset contains ineligible issues")
    done = {i for i in (1,2,3) if (out/f"stage{i}.json").exists()}
    if 1 not in done:
        raise ValueError("Complete experiment 1 first. Use status for a partial run.")
    for i in done:
        if set(read(out/f"stage{i}.json")["tasks"]) != (failures if i==1 else subset):
            raise ValueError("Stage membership mismatch")
    tables = {1:MAIN}
    if 2 in done:
        tables[2] = ("trajfix", *ABLATIONS, "hjk")
    if 3 in done:
        tables[3] = LABELS
    groups = {(j,m):defaultdict(list) for j,methods in tables.items() for m in methods}
    counts = defaultdict(Counter)
    pairs = [defaultdict(list), defaultdict(list)]
    paired_counts, initial = Counter(), Counter()
    dest = out/"report"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        with ExitStack() as stack:
            def writer(name, head):
                f = stack.enter_context((work/name).open("w",encoding="utf-8-sig",newline=""))
                w = csv.writer(f)
                w.writerow(head)
                return w.writerow
            case_row = writer("cases.csv", ["id","language","base","subset","h","j","k",
                                            "random","fixed","degenerate_random","overlap",
                                            *MAIN,*ABLATIONS,*LABELS])
            branch_row = writer("branches.csv", ["id","method","branch","start","status","passed",
                                                "winner","rounds","base_sha","trace_path"])
            attempt = writer("attempts.csv", ["id","method","branch","phase","stop","state","steps",
                             "passed","reason","target","regression","error_step","proposals",
                             "files","source_sha","trace_sha","patch_sha","trace_path"])
            pair_row = writer("pairs.csv", ["id","branch","t0_sha","t1_sha","old_passed","new_passed",
                                           "old_status","new_status","old_result","new_result"])
            def log_stage(case, m, i, q):
                verify(case, q)
                attempt([case.name,m,i,q["phase"],q["stop"],q["state"],q.get("steps"),q["passed"],
                         q.get("reason"),q.get("fail_to_pass"),q.get("pass_to_pass"),q.get("error_step"),
                         q.get("proposals"),json.dumps(q.get("files"),ensure_ascii=False),
                         q.get("source_sha"),q.get("trace_sha"),q.get("patch_sha"),q.get("trace")])
            def log_branch(case, m, i, r, base):
                chain(r, base, m)
                for q in phases(r):
                    log_stage(case, m, i, q)
                last = phases(r)[-1] if phases(r) else {}
                branch_row([case.name,m,i,r["start"],r["status"],r["success"],r["winner"],
                            len(r["rounds"]),base["trace_sha"],last.get("trace")])
            for row in manifest["tasks"]:
                name = row["id"]
                case = out/"cases"/name
                base = read(case/"initial.json")
                log_stage(case, "initial", 0, base)
                label = ("eligible" if eligible(base) else "solved" if success(base) else base["stop"])
                initial[label] += 1
                if (name in failures) != eligible(base):
                    raise ValueError("Changed eligibility: " + name)
                results = {}
                positions = {}
                if eligible(base):
                    positions = read(case/"positions.json")
                    methods = MAIN + (ABLATIONS if 2 in done and name in subset else ())
                    for method in methods:
                        arr = []
                        for i in range(1,4):
                            path = case/method/str(i)/"result.json"
                            branch = read(path)
                            if (branch["mode"] != method or
                                    branch["start"] != positions.get(method, [None]*3)[i-1]):
                                raise ValueError("Arm mismatch: " + str(path))
                            log_branch(case, method, i, branch, base)
                            arr.append(branch)
                        results[method] = arr
                    if 3 in done and name in subset:
                        for m in LABELS:
                            results[m] = []
                        for i, r in enumerate(results["hjk"], 1):
                            first = r["first"]
                            auto = dict(r, rounds=[], success=bool(first and success(first)))
                            results["auto_only"].append(auto)
                            results["repair_T1"].append(r)
                            if not first or not eligible(first):
                                results["repair_T0"].append(auto)
                                continue
                            path = case/"paired_old"/str(i)/"result.json"
                            rec = read(path)
                            old = rec["old"]
                            if (rec["new"] != r or rec["t0_sha"] != base["trace_sha"]
                                    or rec["t1_sha"] != first["trace_sha"] or not r["rounds"]):
                                raise ValueError("Unmatched experiment 3 comparison: " + name)
                            log_branch(case, "paired_old", i, old, base)
                            results["repair_T0"].append(dict(old,first=first))
                            x,y = old["success"],r["success"]
                            pairs[0][name].append(x)
                            pairs[1][name].append(y)
                            paired_counts["both" if x and y else "old_only" if x else "new_only" if y else "neither"] += 1
                            pair_row([name,i,rec["t0_sha"],rec["t1_sha"],x,y,old["status"],r["status"],
                                      path.relative_to(out),(case/"hjk"/str(i)/"result.json").relative_to(out)])
                    for (j,m), data in groups.items():
                        if j == 1 or name in subset:
                            for branch in results[m]:
                                add(data, counts[j,m], name, branch)
                anchors = positions.get("hjk", [None]*3)
                case_row([name,row["language"],label,name in subset,*anchors,positions.get("random"),
                          positions.get("fixed"),anchors[2] == 2 if positions else None,
                          len(set(anchors)) < 3 if positions else None,
                          *[sum(r["success"] for r in results[m]) if m in results else None
                            for m in (*MAIN,*ABLATIONS,*LABELS)]])
            if sum(initial.values()) != len(manifest["tasks"]) or initial["eligible"] != len(failures):
                raise ValueError("Unexpected cohort size")
            summary = {}
            for (j,m), data in groups.items():
                if set(data) != (failures if j==1 else subset) or any(len(v)!=3 for v in data.values()):
                    raise ValueError("Incomplete branch set")
                summary.setdefault(str(j), {})[m] = stats(data, counts[j,m])
            sample = summary["1"]["trajfix"]
            summary_row = writer("summary.csv", ["experiment","method",*sample])
            for j,methods in summary.items():
                for m, metrics in methods.items():
                    summary_row([j,m,*metrics.values()])
            comparisons = {}
            for j, methods in tables.items():
                target = "repair_T1" if j == 3 else "hjk"
                for method in methods:
                    if method != target:
                        comparisons[f"{j}:{method}->{target}"] = compare(groups[j,method],groups[j,target],cfg["seed"])
            if 3 in done:
                comparison = compare(*pairs, cfg["seed"])
                size = sum(paired_counts.values())
                comparison.update(eligible_T1=size,
                    counts={k:paired_counts[k] for k in ("both","old_only","new_only","neither")},
                    old_rate=ratio(paired_counts["old_only"]+paired_counts["both"],size),
                    new_rate=ratio(paired_counts["new_only"]+paired_counts["both"],size))
                comparisons["3:conditional_T0->T1"] = comparison
            save(work/"summary.json", dict(initial=dict(initial), experiments=summary, comparisons=comparisons))
        for path in work.iterdir():
            path.replace(dest/path.name)
    print("Verified", dest/"summary.json")
    for j, methods in summary.items():
        for m, v in methods.items():
            print(j,m,"issues",v["solved"],"/",v["issues"],"branches",v["successes"],"/",v["branches"])
