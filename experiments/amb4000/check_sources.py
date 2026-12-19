"""Download only pinned metadata/published rows and validate all selected task definitions."""
from collections import Counter
import cohort
import gym_eval
from rebench_v21.profile import task_definition


def check():
    rows, reserve = cohort.roster()
    cohort.fetch()
    lookup = cohort.index(rows,reserve)
    print("Indexed",len(lookup),"source rows")
    totals = Counter()
    for r in sorted(rows,key=lambda r:lookup[cohort.source(r),r["instance_id"]][:3]):
        x = cohort.raw_row(r,lookup)
        who = cohort.identity(r)
        if cohort.source(r)=="gym":
            gym_eval.recipe(x)
        else:
            task_definition(x,who)
        if (len(x["FAIL_TO_PASS"]),len(x["PASS_TO_PASS"]))!=(r["f2p_count"],r["p2p_count"]):
            raise ValueError("Test count drift "+r["instance_id"])
        if not x["FAIL_TO_PASS"] or set(x["FAIL_TO_PASS"]) & set(x["PASS_TO_PASS"]):
            raise ValueError("Invalid test sets "+r["instance_id"])
        totals[cohort.source(r)]+=1
    print("Verified task definitions",dict(totals),"No images or rollouts.")


if __name__=="__main__":
    check()
