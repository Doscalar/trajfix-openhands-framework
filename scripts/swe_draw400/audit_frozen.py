"""Independently check the published 400-record package using only project-local evidence."""
import collections
import json
from catalog import DATA, EVIDENCE, ROOT
from freeze import sha,read,confirm_control
from rank import jsonlines
from rebench_v21.pool import ranking_record


def audit(reparse=False):
    d=DATA/"frozen";c=read(d/"certificate.json");seal=read(EVIDENCE/"freeze_seal.json")
    assert seal["certificate_sha256"]==sha(d/"certificate.json")
    assert seal["manifest_sha256"]==sha(d/"manifest.jsonl")==c["manifest_sha256"]
    assert c["replacement_audit_sha256"]==sha(d/"replacement_audit.csv") and c["exclusions_sha256"]==sha(d/"exclusions.json")
    seen=set();langs=collections.Counter();markers=collections.Counter()
    for item in jsonlines(d/"manifest.jsonl"):
        source=d/item["source_row"];identity=d/item["identity_file"];taskfile=d/item["task_file"]
        assert sha(source)==item["row_file_sha256"] and sha(identity)==item["identity_file_sha256"] and sha(taskfile)==item["task_file_sha256"]
        raw=read(source);who=read(identity);pos=ranking_record(raw,who)
        assert (pos["github_id"],pos["pr"],pos["rank_sha256"])==(item["github_id"],item["pr"],item["rank_sha256"])
        key=item["github_id"],item["pr"];assert key not in seen;seen.add(key);langs[item["language"]]+=1
        for mode in ("base","gold"):
            rec=item[mode];p=ROOT/rec["report"]
            assert sha(p)==rec["report_sha256"] and sha(p.parent/"test_output.log")==rec["test_log_sha256"] and sha(p.parent/"outcome.json")==rec["outcome_sha256"]
            if reparse:assert confirm_control(p.parent,raw,mode)==rec
            markers[mode]+=1
    assert len(seen)==400 and all(langs[k]==g["accepted"] for k,g in c["languages"].items())
    assert markers=={"base":400,"gold":400}
    return {"unique_prs":len(seen),"verified_rows":sum(langs.values()),"base_reports":markers["base"],"gold_reports":markers["gold"],
            "unique_repositories":len({i for i,p in seen}),"languages":dict(langs),"manifest_sha256":seal["manifest_sha256"]}

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--reparse",action="store_true");print(json.dumps(audit(ap.parse_args().reparse),indent=2))
