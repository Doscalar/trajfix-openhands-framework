"""One immutable pool of public trajectories, multiple auditable SFT selections."""
from collections import defaultdict, Counter
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

from plan import ROOT, SEED, success, seed_for
from legacy_plan import branches
from task import digest, read, save
from inputs import freeze
from runner import load
from tool_batches import group_end, group_message

CLASSES = ("Solved","Recovered","Unrepaired","Resampled")
ARMS = dict(C="resample",D="trajfix",E="hhh",F="hjk",G="amb",I="restart_fix")


def project(n, trace, label, group, paired=None):
    messages = copy.deepcopy(trace["header"])
    if trace.get("public_notices") or [m["role"] for m in messages]!=["system","user"]:
        raise ValueError("Extra actor dialogue")
    steps = trace["steps"]
    if trace["stop"]!="finish" or not steps or steps[-1]["observation"] is not None:
        raise ValueError("Unsubmitted trajectory")
    if trace["score"]["passed"] != (group!="Unrepaired"):
        raise ValueError("Wrong training class")
    i = 0
    while i < len(steps):
        j = group_end(steps,i,len(steps))
        block = steps[i:j]
        messages.append(group_message(block))
        messages.extend(copy.deepcopy(q["observation"]) for q in block if q["observation"] is not None)
        i = j
    for m in messages:
        m["content"] = m.get("content") or ""
        for call in m.get("tool_calls",[]):
            fn = call["function"]
            if isinstance(fn["arguments"],str):
                fn["arguments"] = json.loads(fn["arguments"])
    return dict(instance_id=n,trajectory_id=label,paired_recovery=paired,
                initial_failure_id=None if group=="Solved" else "base",
                stop="finish",tools=trace["tools"],messages=messages)


def ordered(values, label):
    return sorted(values,key=lambda x:seed_for(SEED,label,x))


def selections(solved, pools, meta):
    # Pool entries are [issue, slot, class, direct-autonomous flag].
    def choose(label):
        d = {}
        for row in ordered(pools[label],"first-success"):
            d.setdefault(row[0],row)
        return d
    by = {m:choose(m) for m in ARMS}
    solved = ordered(solved,"solved")
    groups = {"11A":[], "11B":solved}
    for m in ARMS:
        if pools[m]:
            groups["11"+m] = solved+pools[m]
    if pools["G"]:
        groups["11H"] = solved+[[n,slot,"Unrepaired",flag]for n,slot,_,flag in pools["G"]]
    # The primary C/F contrast is paired by issue. Prefer complete HHH/HJK overlap.
    shared = set(by["D"]) & set(by["G"])
    common = shared.intersection(by["E"],by["F"])
    shared_ids = ordered(common,"paired")+ordered(shared-common,"paired")
    n = min(150,len(shared_ids),len(solved)//2)
    common_base = solved[:min(2000,len(solved)-n)]
    if n:
        groups["12A"] = common_base+solved[len(common_base):len(common_base)+n]
        for code,old in zip("BCDEF","CDEFG"):
            candidates = by[old]
            if len(candidates)<n:
                continue
            chosen = [k for k in shared_ids[:n] if k in candidates]
            more = ordered(set(candidates)-set(chosen),"additional")
            # Fill shortages in the same source/language strata when possible.
            needed = [meta[k]for k in shared_ids[:n]if k not in candidates]
            for key in needed:
                pick = next((k for k in more if meta[k]==key),more[0])
                chosen.append(pick)
                more.remove(pick)
            groups["12"+code] = common_base+[candidates[k]for k in chosen]
    autos, fixes = ([r for r in ordered(pools["G"],"origin") if r[3]==flag]for flag in (True,False))
    size = min(100,len(autos),len(fixes))//2*2
    if size:
        for key,extra in [("12E1",autos[:size]),("12E2",fixes[:size]),
                          ("12E3",autos[:size//2]+fixes[:size//2])]:
            groups[key] = solved[:2000]+extra
    return groups


def export(out):
    if (out/"protocol.e1.json").exists() or "e1" in read(out/"protocol.json"):
        raise ValueError("Historical training selections cannot use a five-branch E1.")
    from study4000 import members
    accepted = members(out)
    if not (out/"stage0.json").is_file():
        raise RuntimeError("Initial cohort incomplete")
    required = {m["id"] for m in accepted if (out/"cases"/m["id"]/"done2.json").exists()}
    if not required or not (out/"cohort.json").is_file():
        raise RuntimeError("E1/E2 not ready")
    outstanding = set(read(out/"cohort.json")["failed"])-required
    for n in outstanding:
        if not any((out/"cases"/n/f"blocked{i}.json").exists() for i in (1,2)):
            raise RuntimeError("Unfinished E1/E2 task "+n)
    to = out/"export"
    if (to/"selections.json").exists():
        if read(to/"selections.json")["excluded"]!=sorted(outstanding):
            raise ValueError("Previously blocked inputs changed. Retain this export and create a new run.")
        return
    solved,pools,meta=[],defaultdict(list),{}
    with tempfile.TemporaryDirectory(dir=out) as td:
        dest=Path(td)/"export"
        dest.mkdir()
        from contextlib import ExitStack
        counts=Counter({k:0 for k in CLASSES})
        def emit(k,x):
            handles[k].write(json.dumps(x,ensure_ascii=True,separators=(",",":"))+"\n")
            counts[k]+=1
        with ExitStack() as stack:
            handles={k:stack.enter_context((dest/(k+".jsonl")).open("w",encoding="utf8",newline="\n")) for k in CLASSES}
            for item in accepted:
                n=item["id"]
                meta[n]=(item["source"],item["language"])
                c=out/"cases"/n
                b=read(c/"initial.json")
                if success(b):
                    emit("Solved",project(n,read(c/b["trace"]),"base","Solved"))
                    solved.append([n,"base","Solved",False])
                elif n in required:
                    h=read(c/"positions.json").get("h1")
                    seen=set()
                    for m,policy in ARMS.items():
                        for slot in branches(policy,h):
                            br=load(c,slot)
                            if not br["success"]:
                                continue
                            kind="Resampled" if m=="C" else "Recovered"
                            pools[m].append([n,slot,kind,br["winner"]=="auto"])
                            if slot in seen:
                                continue
                            seen.add(slot)
                            end=(br["rounds"] or [br["first"]])[-1]
                            emit(kind,project(n,read(c/end["trace"]),slot,kind))
                            if kind=="Recovered":
                                emit("Unrepaired",project(n,read(c/b["trace"]),"base","Unrepaired",slot))
        groups=selections(solved,pools,meta)
        save(dest/"summary.json",dict(counts=counts))
        save(dest/"selections.json",dict(groups=groups,excluded=sorted(outstanding),
             pool=digest(accepted),counts={k:len(v) for k,v in groups.items()},
             omitted=sorted(({"11"+k for k in "ABCDEFGHI"} |
                              {"12"+k for k in ("A","B","C","D","E","F","E1","E2","E3")})-set(groups))))
        dest.rename(to)


def allocation(lengths, target):
    """Thin supervised positions deterministically, keeping every chunk nonempty."""
    if not len(lengths)<=target<=sum(lengths):
        raise ValueError("Cannot match supervision budget")
    excess=sum(lengths)-len(lengths)
    if not excess:
        return lengths
    left=target-len(lengths)
    quotas=[1+(x-1)*left//excess for x in lengths]
    order=sorted(range(len(lengths)),key=lambda j:-((lengths[j]-1)*left%excess))
    for j in order[:target-sum(quotas)]:
        quotas[j]+=1
    return quotas


def prepare_arms(out):
    # Called in the student environment. No tokenizer or torch imports on the teacher host.
    import numpy as np
    sys.path.insert(0,str(ROOT/"scripts/q3add36"))
    from teacher_jsonl import prepare
    from sft_manifest import sample_id, paper_index, statistics, project_path, check
    from common500 import sha
    selections=read(out/"export/selections.json")
    accepted=read(out/"accepted.json")
    if digest(accepted)!=selections["pool"]:
        raise ValueError("Selection cohort differs")
    source=prepare(out/"export",out/"tokens")
    m=read(source)
    bygroup={}
    for g,chosen in selections["groups"].items():
        if g=="11A":
            continue
        arm="Solved"
        keys=[]
        for n,slot,kind,_ in chosen:
            if kind=="Solved":
                keys.append(sample_id(n,kind,"base"))
            elif kind=="Resampled":
                keys.append(sample_id(n,kind,slot))
                arm="Solved+Resampled"
            else:
                keys.extend([sample_id(n,"Recovered",slot),sample_id(n,"Unrepaired","base",slot)])
                arm="Solved+"+kind
        rows={k:m["rows"][k]for k in keys}
        if len(rows)!=len(keys) or not keys:
            raise ValueError("Empty or duplicate training selection "+g)
        part=paper_index(rows)[1][arm]
        bygroup[g]=(rows,arm,part,statistics(rows,part)["assistant_targets"])
    result={}
    for g,(rows,arm,active,total) in bygroup.items():
        data=out/"students"/g/"data"
        output=data/"train.json"
        shared = ("12E1","12E2","12E3") if g in ("12E1","12E2","12E3") else tuple("12"+x for x in "ABCDEF")
        budget=min(bygroup[x][3]for x in shared if x in bygroup) if g.startswith("12") else total
        result[g]=dict(arm=arm,manifest=str(output.relative_to(ROOT)),supervision=budget)
        if not output.exists():
            selected=copy.deepcopy(rows)
            active_chunks=[c for key in active for c in selected[key]["chunks"]]
            limits=allocation([c["targets"]for c in active_chunks],budget)
            limit={id(c):n for c,n in zip(active_chunks,limits)}
            data.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=data.parent)as td:
                tmp=Path(td)/"data"
                (tmp/"tokens").mkdir(parents=True)
                for key,record in selected.items():
                    for chunk in record["chunks"]:
                        path=project_path(chunk["path"])
                        count=limit.get(id(chunk),chunk["targets"])
                        file=f"{chunk['sha256']}-{count}.npz"
                        dest=tmp/"tokens"/file
                        if not dest.exists():
                            if count==chunk["targets"]:
                                os.link(path,dest)
                            else:
                                with np.load(path,allow_pickle=False) as part:
                                    idx=np.linspace(0,chunk["targets"]-1,count,dtype=int)
                                    np.savez_compressed(dest,ids=part["ids"],pos=part["pos"][idx])
                        chunk.update(path=str((data/"tokens"/file).relative_to(ROOT)),sha256=sha(dest),targets=count)
                    record["targets"]=sum(c["targets"]for c in record["chunks"])
                classes,groups,pairs=paper_index(selected)
                stats={a:statistics(selected,keys)for a,keys in groups.items()}
                if stats[arm]["assistant_targets"]!=budget:
                    raise ValueError("Loss-mask budget mismatch")
                save(tmp/"train.json",dict(m,rows=selected,classes=classes,groups=groups,pairs=pairs,
                     stats=stats,source_counts={k:len(v)for k,v in classes.items()},
                     amb_group=g,amb_accepted=selections["pool"],amb_export_sha=sha(out/"export/selections.json"),
                     loss="assistant-only positions, deterministic matched target count for E12"))
                tmp.rename(data)
        cached=read(output)
        if (cached["amb_group"]!=g or cached["amb_export_sha"]!=sha(out/"export/selections.json")
                or cached["stats"][arm]["assistant_targets"]!=budget):
            raise ValueError("Stale student selection")
        check(output,arm)
        print(g,arm,len(active),budget,flush=True)
    result["11A"]={**result["11B"],"arm":"A","supervision":0}
    freeze(out/"students.json",result)


if __name__=="__main__":
    from task import identifier
    prepare_arms(ROOT/"results/amb4000"/identifier(sys.argv[1]))
