"""Read-only verification of stored outcomes, plus local CSV/JSON tables. No inference."""
import csv
import json
from collections import Counter, defaultdict
from statistics import mean
from plan import (BUDGET_ARMS, EXTRA, LEVELS, MAIN, branches, combinations, eligible, offline,
                  route, success)
from task import digest, read, save, within
from runner import Guard, load, usage


def table(path, rows):
    data = list(rows)
    fields = list(dict.fromkeys(key for row in data for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def phases(b):
    return ([b["first"]] if b.get("first") else []) + b["rounds"]


def verify_phase(case, p):
    from report import verify
    verify(case,p)
    if not p.get("trace"):
        return
    w = within(case,p["trace"]).parent
    tr = read(w/"trajectory.json")
    if tr["stop"]!=p["stop"] or len(tr["steps"])!=p["steps"] or tr.get("public_notices"):
        raise ValueError("Unexpected public trajectory")
    if p["stop"]=="finish":
        s = read(w/"official/outcome.json")
        if (not s["checkout_valid"] or s["task_digest"]!=read(case/"control.json")["task_sha"]
                or s["patch_sha256"]!=p["patch_sha"] or s!=tr["score"]):
            raise ValueError("Unbound submitted patch")
    if p["phase"].startswith("fix"):
        r = read(w/"round.json")
        scope = r["correction_scope"]
        if (not scope["ok"] or scope["file_count"]>1 or scope["function_count"]>1
                or scope["tool_status"]["tool_error"] or r["audit"][-1]["verdict"]!="NATURAL"
                or scope["proposal_sha256"]!=digest(r["accepted"])
                or tr["steps"][p["error_step"]-1]["action"]!=r["accepted"]):
            raise ValueError("Unverified correction")


def verify_branch(case,base,b):
    prior = None if b["mode"] in ("sample","extend","fresh_fix") else base["trace_sha"]
    last = None
    for p in phases(b):
        if p.get("source_sha")!=prior:
            raise ValueError("Broken source link")
        if last and not eligible(last):
            raise ValueError("Unjustified extra attempt")
        verify_phase(case,p)
        last, prior = p,p.get("trace_sha")
    if bool(last and success(last))!=b["success"] or b["winner"]!=(last["phase"] if b["success"] else None):
        raise ValueError("Wrong branch result")
    if last is None and b["status"]!="no_anchor":
        raise ValueError("Missing trial")


def failed_kind(base):
    if "fail_to_pass" not in base or "pass_to_pass" not in base:
        return "unscored_tests"
    a,b = (base[k][0]<base[k][1] for k in ("fail_to_pass","pass_to_pass"))
    return ("mixed" if a else "regression") if b else ("target" if a else "other")


def describe(name, samples):
    stages = [p for triple in samples for b in triple for p in phases(b)]
    wins = [b for triple in samples for b in triple if b["success"]]
    solved = sum(any(b["success"] for b in triple) for triple in samples)
    den = sum(map(len,samples))
    return dict(method=name, tasks=len(samples),solved=solved,branches=den,wins=len(wins),
                task_rate=solved/len(samples) if samples else None, branch_rate=len(wins)/den if den else None,
                distinct_task_patches=len({(i,phases(b)[-1]["patch_sha"]) for i,tr in enumerate(samples)
                                            for b in tr if b["success"]}),
                submissions=sum(p["stop"]=="finish" for p in stages),
                autonomous=sum(b["winner"]=="auto" for b in wins),
                **{f"{k}_wins":sum(b["winner"]==k for b in wins) for k in ("fix1","fix2","fix3")},
                **{k:sum(b["status"]==k for tr in samples for b in tr)
                   for k in ("format_limit","step_limit","no_admissible_step","no_anchor","invalid_diagnosis")})


def measures(case,rec):
    tr = read(case/rec["trace"])
    a = tr["steps"]
    actions = [digest(s["action"]["tool_calls"][0]["function"]) for s in a]
    edited = [j+1 for j in range(1,len(a)) if a[j-1]["tree"]!=a[j]["tree"]]
    score = tr["score"]
    return dict(steps=len(a), first_edit=edited[0] if edited else None,edits=len(edited),
                files=sum(l.startswith("diff --git ") for l in tr["patch"].splitlines()),
                repeated=len(a)-len(set(actions)), failure_ids=digest({kind:sorted(
                k for k,v in score.get(kind,{}).items() if not v) for kind in ("fail_to_pass","pass_to_pass")}))


def generate(out):
    rp = out/"report"
    rp.mkdir(exist_ok=True)
    cfg = read(out/"protocol.json")
    tasks = read(out/"accepted.json")
    if digest(tasks)!=cfg["accepted"]:
        raise ValueError("Training cohort changed")
    guard = Guard(cfg["model"])
    by_id = {m["id"]:m for m in tasks}
    phase0, blocked, details, pairs, rep, budget, ctx = [],[],[],[],[],[],[]
    slots, pos, loc, failures = {},{}, {},{}
    base_counts = Counter()
    repeat = {x["id"]:x for x in read(out/"repeats.json")} if (out/"repeats.json").exists() else {}
    contexts = {x["id"]:x for x in read(out/"contexts.json")} if (out/"contexts.json").exists() else {}
    for n,item in by_id.items():
        c = out/"cases"/n
        for p in c.glob("blocked*.json"):
            if not (c/p.name.replace("blocked","done")).exists():
                blocked.append(dict(id=n,**read(p)))
        if not (c/"initial.json").exists():
            continue
        b = read(c/"initial.json")
        verify_phase(c,b)
        label = "solved" if success(b) else "eligible" if eligible(b) else b["stop"]
        base_counts[label] += 1
        phase0.append(dict(**item,initial=label,steps=b["steps"],**usage(c/"base")))
        if not eligible(b):
            continue
        failures[n] = failed_kind(b)
        if not (c/"done1.json").exists():
            continue
        pos[n] = read(c/"positions.json")
        slots[n] = {}
        loc[n] = usage(c/"locator")
        for f in sorted(c.glob("trials/*/result.json")):
            slot = f.parent.name
            trial = read(f)
            if trial["start"]!=pos[n].get(slot):
                raise ValueError("Wrong starting position: "+str(f))
            verify_branch(c,b,trial)
            if usage(f.parent)!=trial["usage"]:
                raise ValueError("Request ledger changed")
            slots[n][slot] = trial
            details.append(dict(id=n,slot=slot,start=trial["start"],state=trial["status"],
                winner=trial["winner"],**trial["usage"],**{p["phase"]+"_step":p.get("error_step")
                for p in trial["rounds"]},trace=phases(trial)[-1].get("trace") if phases(trial) else None))
        for f in c.glob("third/*/result.json"):
            verify_branch(c,b,read(f))
        for f in sorted(c.glob("pairs/*/result.json")):
            slot = f.parent.name
            if slot not in branches("amb",pos[n].get("h1")):
                raise ValueError("Non-AMB pair")
            old,new = read(f),slots[n][slot]
            verify_branch(c,b,old)
            t1 = new["first"]
            if not eligible(t1) or read(f.parent/"pair.json")!={"slot":slot,"t0":b["trace_sha"],"t1":t1["trace_sha"]}:
                raise ValueError("Unmatched E4 trial")
            pairs.append(dict(id=n,slot=slot,route=route(pos[n]["h1"]),kind=failures[n],
                         t0=b["trace_sha"],t1=t1["trace_sha"],old=old["success"],new=new["success"],
                         old_state=old["status"],new_state=new["status"],old_step=old["rounds"][0]["error_step"],
                         new_step=new["rounds"][0]["error_step"],old_tokens=old["usage"]["tokens"],
                         new_tokens=new["usage"]["tokens"]-usage(c/"trials"/slot/"auto")["tokens"]))
            if n in repeat and repeat[n]["slot"]==slot and (c/"done6.json").exists():
                for side,source,first in [("T0",b,old),("T1",t1,new)]:
                    items = [first]+[read(c/"repeats"/slot/side/str(i)/"result.json") for i in range(2,6)]
                    for more in items[1:]:
                        verify_branch(c,source,more)
                    steps = [z["rounds"][0]["error_step"] for z in items]
                    reversals = []
                    for z in items:
                        p = z["rounds"][0]
                        if not p.get("trace"):
                            continue
                        tr = read(c/p["trace"])
                        idx = p["error_step"]-1
                        if idx and tr["steps"][idx]["tree"]!=tr["steps"][idx-1]["tree"]:
                            reversals.append(any(q["tree"]==tr["steps"][idx-1]["tree"] for q in tr["steps"][idx+1:]))
                    rep.append(dict(id=n,slot=slot,source=side,rate=mean(int(z["success"]) for z in items),
                               diagnoses=steps,exact_tree_reverts=sum(reversals),editable=len(reversals),
                               **measures(c,source)))
        if (c/"done5.json").exists():
            for method in BUDGET_ARMS:
                for lev in LEVELS:
                    d = c/"budget"/method/str(lev)
                    q = read(d/"outcome.json")
                    for z in d.glob("*/result.json"):
                        verify_branch(c,b,read(z))
                    charge = usage(d)["tokens"]+read(d/"budget.json")["locator"]
                    if (q["spent"]>q["cap"] or (q["status"]!="locator_exceeds_cap" and q["spent"]!=charge)):
                        raise ValueError("Invalid budget charge")
                    budget.append(dict(id=n,method=method,level=lev,solved=q["passes"]>0,**q))
        if n in contexts and (c/"done7.json").is_file():
            pair = contexts[n]
            for side in ("T0","T1"):
                for trial in range(1,6):
                    p = read(c/"context"/pair["slot"]/side/str(trial)/"phase.json")
                    verify_phase(c,p)
                    if p["source_sha"]!=pair[side]["trace_sha"]:
                        raise ValueError("E7 prefix drift")
                    ctx.append(dict(id=n,side=side,trial=trial,passed=success(p),action=pair["action"]))
    # Validate the ledger even for unfinished arms. A model substitution invalidates the batch.
    models = Counter()
    for path in (out/"cases").glob("**/private/requests/*.json"):
        r = read(path)
        guard.validate(r)
        models[r["model"]] += 1
    table(rp/"initial.csv",phase0)
    table(rp/"branches.csv",details)
    table(rp/"pairs.csv",pairs)
    table(rp/"repeats.csv",rep)
    table(rp/"context.csv",ctx)
    table(rp/"budget.csv",budget)
    save(rp/"blocked.json",blocked)
    summarize(out,rp,slots,pos,loc,by_id,failures,base_counts,pairs,budget,rep,ctx,models)


def summarize(out,rp,slots,pos,loc,by_id,failures,base_counts,pairs,budget,rep,ctx,models):
    from report import compare
    from plan import SEED
    def complete(n,s):
        return (out/"cases"/n/f"done{s}.json").exists()
    main = sorted(n for n in slots if complete(n,2))
    sub = sorted(n for n in main if complete(n,3))
    rows, summaries, comparisons, routing, combos = [],[],{},[],[]
    def take(n,name):
        return [slots[n][k] for k in branches(name,pos[n].get("h1"))]
    def cost(n,name):
        val = Counter()
        if name not in ("resample","trajfix","restart_fix"):
            val.update(loc[n])
        for b in take(n,name):
            val.update(b["usage"])
        if name=="restart_fix":
            val.update(cost(n,"resample"))
        return val
    def suite(label,group,methods):
        values = {}
        for m in methods:
            triples = [take(n,m) for n in group]
            val = describe(m,triples)
            u = sum((cost(n,m) for n in group),Counter())
            summaries.append(dict(view=label,**val,**u,per_solved=u["tokens"]/val["solved"] if val["solved"] else None,
                                  per_win=u["tokens"]/val["wins"] if val["wins"] else None))
            values[m]={n:[b["success"] for b in a] for n,a in zip(group,triples)}
        if group:
            for m in methods:
                if m!="amb":
                    comparisons[label+"/"+m] = compare(values[m],values["amb"],SEED)
    # E1 remains reportable before any E2/E3 calls.
    for label,group in [("E1",sorted(slots)),("E1new",sorted(n for n in slots if by_id[n]["cohort"]!="retained_400"))]:
        suite(label,group,MAIN[:-1])
    suite("E2",main,MAIN)
    suite("E3",sub,(*MAIN,*EXTRA))
    independent = [n for n in main if by_id[n]["cohort"]!="retained_400"]
    for label,ids in [("all",main),("new",independent),("unseen_repo",[n for n in independent if not by_id[n]["seen_repo"]]),
                      ("dev",[n for n in main if n not in independent])]:
        suite(label,ids,MAIN)
        for gate,plan in offline({n:pos[n] for n in ids}):
            trials = [[slots[n][s] for s in plan[n]] for n in ids]
            routing.append(dict(view=label,**describe(gate,trials)))
    for label,selector in [("source",lambda n:by_id[n]["source"]),("failure",lambda n:failures[n]),
                           ("route",lambda n:route(pos[n]["h1"]) if pos[n] else "no_anchor")]:
        for key in sorted(set(map(selector,independent))):
            suite(label+"/"+key,[n for n in independent if selector(n)==key],MAIN)
    for n in main:
        rows.append(dict(id=n,cohort=by_id[n]["cohort"],source=by_id[n]["source"],language=by_id[n]["language"],
                  kind=failures[n],h=pos[n].get("h1"),j=pos[n].get("j1"),k=pos[n].get("k1"),
                  route=route(pos[n]["h1"]) if pos[n] else "no_anchor",
                  **{m:sum(b["success"] for b in take(n,m)) for m in MAIN}))
    for m,sets in combinations():
        if sub:
            vals = [describe(m,[[slots[n][s] for s in group] for n in sub]) for group in sets]
            combos.append(dict(method=m,sets=len(sets),tasks=len(sub),
                               mean_solved=mean(x["solved"] for x in vals),mean_wins=mean(x["wins"] for x in vals)))
    if sub:
        combos.append(describe("amb",[take(n,"amb") for n in sub]))
    def clip(n,m,cap):
        picks = []
        for slot,br in zip(branches(m,pos[n].get("h1")),take(n,m)):
            third = out/"cases"/n/"third"/slot/"result.json"
            if cap==3 and third.is_file():
                br=read(third)
            limited = phases(br)[:cap]
            final = limited[-1] if limited else None
            ok = bool(final and success(final))
            picks.append(dict(br,rounds=limited[int(bool(br["first"])):],success=ok,
                              winner=final["phase"] if ok else None,status=final["state"] if final else br["status"]))
        return picks
    bg = sorted(n for n in independent if complete(n,5))
    for m in BUDGET_ARMS:
        for cap in (2,3):
            summaries.append(dict(view=f"E5_max_{cap}",**describe(m,[clip(n,m,cap)for n in bg])))
        for lev in LEVELS:
            a=[x for x in budget if x["level"]==lev and x["method"]==m]
            summaries.append(dict(view=f"E5_tokens_{lev}",method=m,tasks=len(a),solved=sum(x["solved"]for x in a),
                            tokens=sum(x["spent"]for x in a),wins=sum(x["passes"]for x in a)))
    paired = [n for n in main if complete(n,4)]
    old = {n:[]for n in paired}
    new = {n:[]for n in paired}
    auto = {n:[]for n in paired}
    cond_old,cond_new = defaultdict(list),defaultdict(list)
    for n in paired:
        for slot in branches("amb",pos[n].get("h1")):
            z = slots[n][slot]
            first = z["first"]
            y = x = bool(first and success(first))
            auto[n].append(x)
            if first and eligible(first):
                x = read(out/"cases"/n/"pairs"/slot/"result.json")["success"]
                y = z["success"]
                cond_old[n].append(x)
                cond_new[n].append(y)
            old[n].append(x)
            new[n].append(y)
    for label,values in [("auto",auto),("repair_T0",old),("repair_T1",new),
                         ("conditional_T0",cond_old),("conditional_T1",cond_new)]:
        summaries.append(dict(view="E4",method=label,tasks=len(values),solved=sum(map(any,values.values())),
                              branches=sum(map(len,values.values())),wins=sum(map(sum,values.values()))))
    for label,x,y in (("E4",old,new),("E4_conditional",cond_old,cond_new)):
        if x:
            comparisons[label] = compare(x,y,SEED)
    counts = Counter(("both" if p["old"] else "new_only") if p["new"] else
                     ("old_only" if p["old"] else "neither") for p in pairs if p["id"] in paired)
    for side in ("T0","T1"):
        for label,group,field in (("E6",[r for r in rep if r["source"]==side],"rate"),
                                  ("E7",[r for r in ctx if r["side"]==side],"passed")):
            summaries.append(dict(view=label,method=side,tasks=len({r["id"] for r in group}),
                                  branch_rate=mean(r[field] for r in group) if group else None))
    table(rp/"tasks.csv",rows)
    table(rp/"summary.csv",summaries)
    table(rp/"routing.csv",routing)
    table(rp/"combinations.csv",combos)
    summary=dict(initial=base_counts,model_receipts=models,eligible=len(failures),paired=counts,comparisons=comparisons,
                 stage_complete={str(i):(out/f"stage{i}.json").exists() for i in range(8)})
    save(rp/"summary.json",summary)
    print("Verified",len(slots),"main cases,",len(paired),"complete paired tasks,",len(sub),"ablations.",rp)
