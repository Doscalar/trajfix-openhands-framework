"""E5: deterministic offline truncation of recorded E1/E2 phases. No inference clients."""
import csv
import itertools
import os
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import NamedTuple

from legacy_plan import BUDGET_ARMS, LEVELS, branches, eligible, success
from task import digest, identifier, read, save
from runner import Guard, load

# Price inputs are CNY per million tokens, with four decimal places.
PRICE_SCALE = 10_000
YUAN = PRICE_SCALE * 1_000_000
DEFAULT_PRICES = (200, 10000, 40000)  # standardized hit / miss / completion
ORDERS = tuple(itertools.permutations(range(3)))
VERSION = "offline-phase-prefix-v1"


class Event(NamedTuple):
    slot: str
    phase: str
    tokens: int
    units: int
    submitted: bool = False
    passed: bool = False
    missing_cache: int = 0


def fixed(number, scale, allow_zero=False):
    v = Decimal(str(number)) * scale
    if not v.is_finite() or v < 0 or (not allow_zero and v == 0) or v != v.to_integral_value():
        raise ValueError("Price/budget is invalid or has too many decimal places")
    return int(v)


def prices(values):
    if not values:
        return DEFAULT_PRICES
    rates = tuple(fixed(x, PRICE_SCALE, True) for x in values)
    if len(rates) != 3 or not rates[1] or not rates[2]:
        raise ValueError("Expected hit, nonzero miss, nonzero output prices")
    return rates


def charge(usage, rates):
    prompt, out = usage["prompt_tokens"], usage["completion_tokens"]
    hit = usage.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if hit is None and usage.get("prompt_cache_miss_tokens") is not None:
        hit = prompt - usage["prompt_cache_miss_tokens"]
    missing = hit is None
    if missing:
        hit = 0
    if (not all(type(x) is int and x >= 0 for x in (prompt, out, hit))
            or hit > prompt or usage["total_tokens"] != prompt + out
            or usage.get("prompt_cache_miss_tokens", prompt-hit) != prompt-hit):
        raise ValueError("Inconsistent token counters in E5 receipt")
    return hit*rates[0]+(prompt-hit)*rates[1]+out*rates[2], int(missing)


def ledger(path, guard, rates):
    counts = Counter(calls=0,tokens=0,input=0,output=0)
    amount = unknown = 0
    for file in (path/"private"/"requests").glob("*.json"):
        r = read(file)
        guard.validate(r)
        u = r["usage"]
        fee, missing = charge(u,rates)
        amount += fee
        unknown += missing
        counts.update(calls=1,tokens=u["total_tokens"],input=u["prompt_tokens"],output=u["completion_tokens"])
    return counts, amount, unknown


def schedules(case, guard, rates):
    """Verify each physical slot once. E2 extensions point back to E1's exact fresh sample."""
    from analysis import verify_branch, verify_phase
    base = read(case/"initial.json")
    if not eligible(base):
        raise ValueError("E5 expected a submitted T0 failure")
    verify_phase(case,base)
    pos = read(case/"positions.json")
    h = pos.get("h1")
    counts, fee, missing = ledger(case/"locator",guard,rates)
    if h is not None and not counts["calls"]:
        raise ValueError("Missing shared locator usage for "+case.name)
    if h is not None and not (2 <= h == pos["h2"] == pos["h3"] <= pos["j1"] <= pos["k1"]):
        raise ValueError("Inconsistent HHH/HJK restart points")
    locator = Event("locator","anchors",counts["tokens"],fee,missing_cache=missing)
    history, streams = {}, {}
    for method in ("resample","trajfix","restart_fix","hhh","hjk"):
        for slot in branches(method,h):
            if slot in history:
                continue
            folder = case/"trials"/slot
            trial = load(case,slot)
            mode = {"resample":"sample","trajfix":"direct","restart_fix":"extend"}.get(method,"fork")
            if trial["mode"]!=mode or (trial["status"]=="no_anchor") != (mode=="fork" and not pos):
                raise ValueError("Inconsistent trial type "+slot)
            if trial["start"] != pos.get(slot):
                raise ValueError("Incorrect restart position "+slot)
            verify_branch(case,base,trial)
            stream = []
            paid = Counter()
            if method == "restart_fix":
                original = "resample"+slot[-1]
                if trial["first"] != history[original]["first"]:
                    raise ValueError("E2 is missing its matching E1 submission")
                stream.extend(streams[original])
            elif trial["first"]:
                if method == "trajfix":
                    raise ValueError("TrajFix cannot start with an autonomous draw")
            elif method != "trajfix" and trial["status"] != "no_anchor":
                raise ValueError("Missing autonomous phase")
            stages = ([] if method=="restart_fix" or not trial["first"] else [trial["first"]]) + trial["rounds"]
            expected = ([] if method=="restart_fix" or not trial["first"] else ["auto"]) + [
                "fix"+str(i+1) for i in range(len(trial["rounds"]))]
            if len(trial["rounds"])>2 or [p["phase"] for p in stages] != expected:
                raise ValueError("Unexpected E5 source schedule")
            if method=="resample" and trial["rounds"]:
                raise ValueError("Fresh sample unexpectedly includes repairs")
            for p in stages:
                path = folder/p["phase"]
                if (read(path/"phase.json") != p or
                        (p.get("trace") and (case/p["trace"]).resolve()!=(path/"trajectory.json").resolve())):
                    raise ValueError("Phase metadata changed "+str(path))
                counts, fee, missing = ledger(path,guard,rates)
                if not counts["calls"]:
                    raise ValueError("Missing E5 phase receipts "+str(path))
                paid.update(counts)
                stream.append(Event(slot,p["phase"],counts["tokens"],fee,p["stop"]=="finish",success(p),missing))
            if any(trial["usage"][k]!=paid[k] for k in ("calls","tokens","input","output")):
                raise ValueError("Phase usage disagrees with branch total "+str(folder))
            history[slot],streams[slot] = trial,stream
    return {method: (locator if method in ("hhh","hjk","amb") else None,
                     [streams[s] for s in branches(method,h)]) for method in BUDGET_ARMS}


def truncate(schedule, order, axis, limit):
    """Finish is observable only after its full phase. A cut never skips to a cheaper branch."""
    locator, streams = schedule
    tokens = units = submissions = wins = completed = 0
    blocked = ""
    local_cuts = []
    for i in (-1,*order):
        events = ([locator] if locator else []) if i==-1 else streams[i]
        local_submits = 0
        for e in events:
            if axis == "per_branch" and local_submits >= limit:
                local_cuts.append(e.slot+"/"+e.phase)
                break
            if ((axis == "tokens" and tokens+e.tokens > limit) or
                    (axis == "fee" and units+e.units > limit) or
                    (axis == "submissions" and submissions >= limit)):
                blocked = e.slot+"/"+e.phase
                break
            tokens += e.tokens
            units += e.units
            submissions += int(e.submitted)
            local_submits += int(e.submitted)
            wins += int(e.submitted and e.passed)
            completed += int(e.slot!="locator")
        if blocked:
            break
    if local_cuts:
        blocked = local_cuts[0]
    return dict(solved=int(wins>0),wins=wins,submissions=submissions,completed=completed,
                tokens=tokens,yuan=units/YUAN,cut=int(bool(blocked)),first_excluded=blocked)


def budgets(config):
    yield "full",100,None
    for k in (2,3):
        yield "per_branch",k,k
    for k in range(1,10):
        yield "submissions",k,k
    for k in LEVELS:
        yield "tokens",k,config["tokens"]*k//100
        yield "fee",k,config["units"]*k//100


def view(axis, level):
    return "E5_"+("max" if axis=="per_branch" else axis)+("" if axis=="full" else "_"+str(level))


def evaluate(scheduled, records, config, writer):
    """Per-issue averages over all six orders, then aggregate across issues."""
    details = []
    totals = defaultdict(Counter)
    for iid, policies in scheduled.items():
        item = records[iid]
        for method,(locator,streams) in policies.items():
            order_names = branches(method, item["h"])
            unknown = sum(ev.missing_cache for stream in streams for ev in stream)
            unknown += locator.missing_cache if locator else 0
            for axis,level,limit in budgets(config):
                v = view(axis,level)
                common = dict(id=iid,method=method,view=v,axis=axis,level=level,
                              cap=limit/YUAN if axis=="fee" else limit)
                counts = Counter()
                for order in ORDERS:
                    x = truncate((locator,streams),order,axis,limit)
                    writer.writerow({**common,"order":" ".join(order_names[i] for i in order),**x})
                    counts.update({k:w for k,w in x.items() if k!="first_excluded"})
                means = {k:w/len(ORDERS) for k,w in counts.items()}
                details.append(dict(**common,cohort=item["cohort"],**means,
                                    locator_tokens=locator.tokens if locator else 0,missing_cache=unknown))
                for population in ("all","dev" if item["cohort"]=="retained_400" else "new"):
                    totals[population,v,method].update(tasks=1,**means)
    summary = []
    for (pop,v,m),t in sorted(totals.items()):
        label = v if pop=="all" else v.replace("E5_","E5_"+pop+"_")
        summary.append(dict(view=label,method=m,**t,branches=3*t["tasks"],
                            task_rate=t["solved"]/t["tasks"],branch_rate=t["wins"]/(3*t["tasks"]),
                            tokens_per_solved=t["tokens"]/t["solved"] if t["solved"] else None,
                            tokens_per_win=t["tokens"]/t["wins"] if t["wins"] else None,
                            yuan_per_solved=t["yuan"]/t["solved"] if t["solved"] else None,
                            yuan_per_win=t["yuan"]/t["wins"] if t["wins"] else None))
    return details,summary


def calibration(out, cases, records, token_base=None, fee_base=None, rate_args=None):
    from inputs import freeze
    dest = out/"offline5_config.json"
    previous = read(dest) if dest.is_file() else {}
    rates = prices(rate_args) if rate_args else tuple(previous.get("prices", DEFAULT_PRICES))
    if previous:
        if (tuple(previous["prices"])!=rates or previous["version"]!=VERSION or
                (token_base is not None and previous["tokens"]!=token_base) or
                (fee_base is not None and previous["units"]!=fixed(fee_base,YUAN))):
            raise ValueError("E5 calibration already frozen; reuse the same prices and budgets")
        return previous
    dev = [n for n in cases if records[n]["cohort"]=="retained_400"]
    def base(key):
        return int(median(sum(getattr(e,key) for stream in cases[n]["trajfix"][1] for e in stream)
                          for n in dev))
    legacy = out/"calibration.json"
    if legacy.is_file() and token_base is None:
        token_base = read(legacy)["budget"] or None
        origin = "prior-development-budget"
    else:
        origin = "explicit" if token_base else "dev-median"
    if not dev and not token_base:
        raise ValueError("No matched development tasks. Specify a predeclared --budget for offline E5.")
    token_base = token_base or base("tokens")
    units = fixed(fee_base,YUAN) if fee_base is not None else (base("units") if dev else token_base*rates[1])
    config = dict(version=VERSION,tokens=token_base,units=units,prices=list(rates),price_scale=PRICE_SCALE,
                  yuan=units/YUAN,token_source=origin,development_tasks=dev,
                  fee_source="explicit" if fee_base is not None else ("dev-median" if dev else "uncached-input-equivalent"))
    freeze(dest,config)
    return config


def existing(out, names):
    marker = out/"stage5-offline.json"
    if not marker.is_file():
        return None
    meta = read(marker)
    if (meta["version"]!=VERSION or meta["tasks"]!=sorted(names) or
            meta["config"]!=read(out/"offline5_config.json")):
        return None
    return meta


def curves(summary):
    """One dependency-free chart from the all-task six-order means."""
    series = {("tokens","Tokens / B"): LEVELS, ("fee","Estimated fee / C"): LEVELS,
              ("submissions","Submissions per task"): range(1,10)}
    lookup = {(x["view"],x["method"]):x for x in summary}
    colors = ("#164b79","#b65e12","#814ba3","#327679","#bf244e")
    labels = ("TrajFix","Fresh + repair","HHH","HJK","AMB")
    n = summary[0]["tasks"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 348">',
           '<rect width="1080" height="348" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#233849">',
           f'<text x="24" y="30" font-weight="bold" font-size="18">Offline task coverage | {n} tasks | mean across six orders</text>']
    for i,(color,name) in enumerate(zip(colors,labels)):
        svg.append(f'<text x="{24+i*180}" y="61" fill="{color}" font-weight="bold">{name}</text>')
    for col,((axis,label),levels) in enumerate(series.items()):
        left = 60+col*355
        svg.append(f'<text x="{left+128}" y="329" text-anchor="middle">{label}</text>')
        for pct in range(0,101,25):
            y = 280-1.9*pct
            svg.append(f'<text x="{left-9}" y="{y+4}" text-anchor="end">{pct}%</text>')
            svg.append(f'<path d="M{left},{y}h256" stroke="#dce5e9"/>')
        for j,k in enumerate(levels):
            x = left+256*j/(len(levels)-1)
            tick = k if axis=="submissions" else k/100
            svg.append(f'<text x="{x}" y="301" text-anchor="middle">{tick}</text>')
        for i,method in enumerate(BUDGET_ARMS):
            pts = []
            for j,k in enumerate(levels):
                rate = lookup[view(axis,k),method]["task_rate"]
                x,y = left+256*j/(len(levels)-1),280-190*rate
                pts.append(f"{x:.2f},{y:.2f}")
                svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{colors[i]}">'
                           f'<title>{labels[i]} {rate:.2%}</title></circle>')
            svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{colors[i]}" stroke-width="2"/>')
    return "\n".join(svg+["</g></svg>"])


def run(out, token_base=None, fee_base=None, rate_args=None):
    from analysis import table
    protocol = read(out/"protocol.json")
    if "e1" in protocol or (out/"protocol.e1.json").exists():
        raise ValueError("Historical E5 needs 11-branch E1/E2. Five-branch costs are in report/phases.csv.")
    accepted = read(out/"accepted.json")
    if digest(accepted)!=protocol["accepted"]:
        raise ValueError("Training cohort changed")
    items = {identifier(m["id"]):m for m in accepted}
    failed = read(out/"cohort.json")["failed"]
    if len(set(failed))!=len(failed) or not set(failed)<=items.keys():
        raise ValueError("Invalid failed-task cohort")
    cases,excluded={},[]
    guard = Guard(protocol["model"])
    rates = prices(rate_args) if rate_args else rates_for(out)
    for n in sorted(failed):
        c = out/"cases"/n
        if not all((c/f"done{i}.json").is_file() for i in (1,2)):
            excluded.append(n)
            continue
        cases[n]=schedules(c,guard,rates)
        items[n]["h"]=read(c/"positions.json").get("h1")
    if failed and not cases:
        raise ValueError("No complete E1/E2 pairs. Offline analysis cannot generate missing data.")
    if not failed:
        print("No submitted T0 failures. E5 has no observations.")
        return
    config=calibration(out,cases,items,token_base,fee_base,rate_args)
    rp=out/"report"
    rp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=rp) as td:
        tmp=Path(td)
        with (tmp/"budget_orders.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames="id method view axis level cap order solved wins submissions completed tokens yuan cut first_excluded".split())
            writer.writeheader()
            details,summary=evaluate(cases,items,config,writer)
        table(tmp/"budget.csv",details)
        table(tmp/"budget_summary.csv",summary)
        (tmp/"budget_curves.svg").write_text(curves(summary),encoding="utf8")
        for path in tmp.iterdir():
            os.replace(path,rp/path.name)
    meta=dict(version=VERSION,config=config,tasks=sorted(cases),excluded=excluded,
              complete=not excluded,orders=len(ORDERS),summary=summary,additional_model_calls=0)
    save(out/"stage5-offline.json",meta)
    # A standalone reanalysis also replaces legacy E5 rows in an existing combined table.
    combined = rp/"summary.csv"
    if combined.exists():
        with combined.open(encoding="utf-8-sig",newline="") as f:
            others = [r for r in csv.DictReader(f) if not r["view"].startswith("E5_")]
        with tempfile.TemporaryDirectory(dir=rp) as td:
            tmp = Path(td)/"summary.csv"
            table(tmp,[*others,*summary])
            os.replace(tmp,combined)
    if (rp/"summary.json").is_file():
        doc = read(rp/"summary.json")
        doc.setdefault("stage_complete",{})["5"] = meta["complete"]
        doc["e5"] = VERSION
        save(rp/"summary.json",doc)
    print("Offline E5:",len(cases),"tasks,",len(excluded),"pending/excluded. Zero new API calls.",rp)


def rates_for(out):
    path=out/"offline5_config.json"
    return tuple(read(path)["prices"]) if path.is_file() else DEFAULT_PRICES
