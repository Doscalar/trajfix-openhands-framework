"""E11 and E12. One checkpoint per training selection. Each eval shard owns whole issues."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BENCH = ("verified","multilingual","pro")
TRAIN = ROOT/"scripts/q3add36/train.sh"
CLI = ROOT/"scripts/q3eval/cli.py"
ENV = ROOT/".runtime/amb4000/evaluator/bin/python"


def execute(*args):
    subprocess.run(list(map(str,args)),check=True,cwd=ROOT)


def main():
    command, run = sys.argv[1:]
    import re
    if not re.fullmatch(r"[a-zA-Z0-9][\w.-]{0,139}",run,re.ASCII):
        raise ValueError("Invalid downstream ID")
    out=ROOT/"results/amb4000"/run
    sources=json.loads((out/"students.json").read_bytes())
    chosen=os.getenv("AMB_GROUPS","").split() or list(sorted(sources))
    if not set(chosen)<=set(sources):
        raise ValueError("Missing student group, inspect export/selections.json")
    gpus=os.getenv("AMB_GPUS","0,1").split(",")
    if len(set(gpus))!=len(gpus) or not all(g.isdecimal() for g in gpus):
        raise ValueError("Set AMB_GPUS to distinct physical indices")
    if command=="fit":
        if len(gpus)<2:
            raise ValueError("Training needs two or more GPUs")
        pairs=[",".join(gpus[i:i+2])for i in range(0,len(gpus)-1,2)]
        def fits(i):
            for label in chosen[i::len(pairs)]:
                group=sources[label]
                if group["arm"]=="A":
                    continue
                execute("bash",TRAIN,"fit",group["manifest"],group["arm"],pairs[i])
                done=(ROOT/group["manifest"]).parents[1]/"training"/group["arm"]/"done.json"
                if not done.is_file():
                    raise RuntimeError("Training still running or incomplete: "+label)
        with ThreadPoolExecutor(len(pairs)) as pool:
            list(pool.map(fits,range(len(pairs))))
        return
    if command!="eval":
        raise ValueError(command)
    for label in chosen:
        group=sources[label]
        tag=run+"-"+label
        def shard(i):
            execute(ENV,"-B",CLI,"run","--run-id",tag,"--arm",group["arm"],"--manifest",group["manifest"],
                    "--gpu",gpus[i],"--shard",f"{i}/{len(gpus)}","--bench",*BENCH)
        with ThreadPoolExecutor(len(gpus)) as pool:
            list(pool.map(shard,range(len(gpus))))
        execute(ENV,"-B",CLI,"report","--run-id",tag,"--arm",group["arm"],"--bench",*BENCH)
        for name in BENCH:
            path=ROOT/"results/qwen3_downstream_v1"/tag/"arms"/group["arm"]/name/"summary.json"
            if not json.loads(path.read_bytes())["complete"]:
                raise RuntimeError(f"Pending scores in {label}/{name}")
    rows=[]
    for label,group in sources.items():
        for suite in BENCH:
            path=ROOT/"results/qwen3_downstream_v1"/(run+"-"+label)/"arms"/group["arm"]/suite/"summary.json"
            values=json.loads(path.read_bytes()) if path.exists() else {}
            rows.append(dict(group=label,benchmark=suite,**{key:values.get(key)for key in (
                "tasks","scored_trials","expected_trials","pass_at_1_pct","avg_at_4_pct","pass_at_4_pct","complete")}))
    with (out/"report/downstream.csv").open("w",encoding="utf-8-sig",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
