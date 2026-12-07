"""Stable repo-ID/PR deduplication and per-language ranks, independent of test outcomes."""
import collections
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from catalog import DATA, DB, EVIDENCE, LANGS, ROOT, WORK, allocation, save
from rebench_v21.pool import CALIBRATION, check_repo, ranking_record, SEED
from rebench_v21 import REVISION


def jsonlines(path, tail_ok=False):
    if not path.is_file():
        return
    with path.open("rb") as f:
        for raw in f:
            if not raw.strip():continue
            if tail_ok and not raw.endswith(b"\n"):break
            yield json.loads(raw)


def write_lines(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".writing")
    with tmp.open("w",encoding="utf8") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=True,separators=(",",":"))+"\n")
    os.replace(tmp,path)


def rank():
    identities={r["requested"]:r for r in jsonlines(DATA/"inputs/identities.jsonl",True)}
    excluded_names=collections.Counter()
    missing=collections.defaultdict(set)
    grouped=collections.defaultdict(list)
    eligible=collections.defaultdict(list)
    review=[]
    qa=allocation()
    with sqlite3.connect(DB) as db:
        rs=db.execute("select id,repo,lang,pr,base,image from rows where metadata_reason='' order by id")
        known={}
        for name,repo,lang,pr,base,image in rs:
            who=identities.get(repo)
            if not who or who.get("status")=="retry_identity":
                missing[lang].add(repo);continue
            if who["status"]!="ok":
                excluded_names[who["status"]]+=1;continue
            if repo not in known:
                try:known[repo]=check_repo(repo,who)
                except ValueError:known[repo]=None
            entry=known[repo]
            if entry is None:
                excluded_names["benchmark_canonical_or_repository_id"]+=1;continue
            number=entry["github_id"]
            if (number,pr)==(225120376,64) or name==CALIBRATION:
                excluded_names["reserved_calibration_pr"]+=1;continue
            msg=f"{SEED}|{REVISION}|{lang}|{number}|{pr}"
            r={"id":name,"repo":repo,"canonical":entry["canonical"],"github_id":number,"pr":pr,"lang":lang,
               "rank":hashlib.sha256(msg.encode()).hexdigest(),"base":base,"image":image}
            grouped[number,pr].append(r)
    for key,rows in grouped.items():
        if len(rows)>1 and len({(a["base"],a["lang"],a["image"].split("@")[-1]) for a in rows})>1:
            review.append({"reason":"conflicting_duplicate_pr_metadata","github_id":key[0],"pr":key[1],"ids":[r["id"] for r in rows]})
            excluded_names["conflicting_duplicate_pr_metadata"]+=len(rows);continue
        row=min(rows,key=lambda r:r["id"])
        if len(rows)>1:excluded_names["duplicate_pr"]+=len(rows)-1
        eligible[row["lang"]].append(row)
    complete=not any(missing.values())
    path=EVIDENCE/"ranking"
    path.mkdir(parents=True,exist_ok=True)
    for lang in LANGS:
        if missing[lang]:continue
        rows=sorted(eligible[lang],key=lambda r:(r["rank"],r["github_id"],r["pr"],r["base"]))
        for i,row in enumerate(rows,1):row["position"]=i
        write_lines(path/(lang+".jsonl"),rows)
    write_lines(path/"ambiguous_prs.jsonl",review)
    state={"all_repositories_resolved":complete,"identity_rows":len(identities),
           "missing_by_language":{k:len(v) for k,v in missing.items()},"losses_after_metadata":dict(excluded_names),
           "eligible_by_language":{k:len(eligible[k]) for k in LANGS},"quotas":qa["quotas"]}
    save(path/"ranking_status.json",state)
    return state

if __name__=="__main__":
    print(json.dumps(rank()),flush=True)
