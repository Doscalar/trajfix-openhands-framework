"""One-shot independent end-of-draw audit: replay all 800 native logs and check the substitution crosswalk."""
import collections
import csv
import fcntl
import json
import os
import time
from pathlib import Path
from audit_frozen import audit
from catalog import DATA, EVIDENCE, WORK, ROOT, save
from freeze import read, sha
from rank import jsonlines


def crosswalk(d, cert):
    with (d/"replacement_audit.csv").open(encoding="utf-8-sig",newline="") as f:
        lines=list(csv.DictReader(f))
    chosen={row["instance_id"]:row for row in jsonlines(d/"manifest.jsonl")}
    if len({line["issue"] for line in lines})!=len(lines) or len(lines)!=cert["reviewed_unique_candidates"]:
        raise ValueError("Duplicate or missing candidate in final rank prefixes")
    totals=collections.Counter()
    flags=collections.Counter()
    for lang,stat in cert["languages"].items():
        group=[line for line in lines if line["language"]==lang]
        ranked=[r["id"] for r in jsonlines(EVIDENCE/"ranking"/(lang+".jsonl"))]
        if [r["issue"] for r in group]!=ranked[:len(group)]:
            raise ValueError("The published replacement audit skips a rank")
        if stat["accepted"]<stat["planned"] and len(group)!=len(ranked):
            raise ValueError("Transferred an unexhausted language slot")
        wins=[line for line in group if line["status"]=="accepted"]
        if len(wins)!=stat["accepted"] or len(group)-len(wins)!=stat["rejected"] or len(group)!=stat["reviewed_prefix"]:
            raise ValueError("Language table differs from the line-level audit")
        if sum(line["role"]=="reserve" for line in wins)!=stat["accepted_reserves"]:
            raise ValueError("Reserve count differs from the signed slots")
        for line in group:
            win=line["final_issue_for_slot"]
            if win not in chosen:raise ValueError("Missing final replacement for a slot")
            if line["status"]=="accepted":
                if win!=line["issue"] or chosen[win]["language"]!=lang:raise ValueError("Inconsistent accepted slot")
            else:
                if line["issue"] in chosen or not line["reasons"]:raise ValueError("Rejected candidate silently included")
                flags.update({f for f in line["reasons"].split("|") if f})
            totals[line["status"]]+=1
    if totals["accepted"]!=400 or dict(flags)!=cert["all_rejection_flags_nonexclusive"]:
        raise ValueError("Evidence reason totals differ from the certificate")
    return {"ranked_prefix_rows":len(lines),"verdict_status_counts":dict(totals),"checked_replacement_links":len(lines)}


def run():
    record=EVIDENCE/"independent_final_audit.json"
    d=DATA/"frozen"
    with (WORK/"final_audit.lock").open("a") as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        while not (d/"certificate.json").is_file() or not (EVIDENCE/"freeze_seal.json").is_file():
            time.sleep(12)
        src=d/"certificate.json";ch=sha(src)
        if record.is_file() and read(record).get("certificate_sha256")==ch and read(record).get("passed") is True:return
        start=time.time()
        try:
            checked=audit(reparse=True)
            checked.update(crosswalk(d,read(src)),certificate_sha256=ch,passed=True,elapsed_s=round(time.time()-start,2))
            save(record,checked)
            print(json.dumps(checked),flush=True)
        except Exception as exc:
            save(EVIDENCE/"final_audit_error.json",{"certificate_sha256":ch,"error":type(exc).__name__+": "+str(exc)})
            raise


if __name__=="__main__":run()
