"""Seal the full pre-outcome population, its deterministic order, and the 400 initial positions."""
import collections
import hashlib
from pathlib import Path
from catalog import DATA, EVIDENCE, LANGS, WORK, allocation, save
from rank import jsonlines, write_lines
from freeze import read,sha
from rebench_v21.pool import CATALOG


def commit():
    d=DATA/"inputs"
    state=read(EVIDENCE/"ranking/ranking_status.json")
    if not state["all_repositories_resolved"]:raise ValueError("Identity resolution unfinished")
    ids={r["requested"]:r for r in jsonlines(d/"identities.jsonl")}
    needed=read(d/"repositories.json")
    if set(ids)!=set(needed) or any(r["status"] not in ("ok","public_repo_unavailable") for r in ids.values()):
        raise ValueError("Identity gate is not complete")
    signed=d/"repository_identities.jsonl"
    write_lines(signed,[ids[k] for k in sorted(ids)])
    plan=allocation()
    hashes={}
    primary=[]
    for lang in LANGS:
        path=EVIDENCE/"ranking"/(lang+".jsonl");items=list(jsonlines(path))
        if len(items)!=state["eligible_by_language"][lang]:raise ValueError("Rank length mismatch")
        hashes[lang]=sha(path)
        primary.extend(items[:plan["quotas"][lang]])
    if len(primary)!=400:raise ValueError("Insufficient initial capacity")
    write_lines(d/"initial_400_candidates.jsonl",primary)
    val={"scope":"initial candidates and ordered reserves; acceptance pending native controls",
         "revision":plan["dataset_revision"],"seed":plan["seed"],"exclusions_sha256":sha(CATALOG),
         "repository_identity_sha256":sha(signed),"identity_counts":dict(collections.Counter(r["status"] for r in ids.values())),
         "metadata_exclusions":read(d/"metadata_counts.json"),"post_identity_exclusions":state["losses_after_metadata"],
         "ranked_pool_size":sum(state["eligible_by_language"].values()),"ranked_by_language":state["eligible_by_language"],
         "rank_sha256":hashes,"initial_candidates_sha256":sha(d/"initial_400_candidates.jsonl"),"quotas":plan["quotas"]}
    existing=d/"rank_commitment.json"
    if existing.exists() and read(existing)!=val:raise ValueError("Rank commitment differs from established draw")
    save(existing,val)
    print("Committed",len(primary),"initial positions and",val["ranked_pool_size"],"eligible PRs")
if __name__=="__main__":commit()
