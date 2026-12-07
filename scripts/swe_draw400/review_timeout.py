"""Record a reviewed infrastructure rejection only after two complete timed-out native control attempts."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from catalog import EVIDENCE, ROOT, save
from freeze import read, sha, scorer
from box import NATIVE_NETWORK_PROFILE
from rebench_v21 import UPSTREAM
from task import identifier


def adjudicate(name):
    case = EVIDENCE / "cases" / identifier(name)
    if (case / "verdict.json").exists():
        return read(case / "verdict.json")
    if not (case / "infra_review.json").is_file():
        raise ValueError("The native runner has not exhausted the prescribed infrastructure retry")
    raw = read(case / "input/row.json")
    rank = read(case / "input/rank.json")
    task = read(case / "input/task.json")
    if raw["image_name"] != rank["image"] or task["base_commit"] != rank["base"]:
        raise ValueError("Control image/commit mismatch")
    relevant = []
    timeout_sets = []
    for folder in sorted(case.glob("attempt-*")):
        if not (folder / "result.json").is_file():
            continue
        att = read(folder / "result.json")
        if att.get("runtime_profile") != NATIVE_NETWORK_PROFILE:
            continue
        if att.get("status") == "accepted":
            raise ValueError("Conflicting positive controls require separate review")
        if att.get("stage") != "control_runner" or att.get("status") != "infra":
            continue
        receipt = read(folder / "image_receipt.json")
        if receipt["pinned_digest"] != raw["image_name"].split("@")[1] or receipt["platform"] != "linux/amd64":
            raise ValueError("Unsupported image provenance")
        summary = {"attempt":att["attempt"], "runtime_profile":NATIVE_NETWORK_PROFILE, "modes":{}}
        timeouts=set()
        for mode in ("base","gold"):
            leaf=folder/mode
            transcript=(leaf/"driver.log").read_text(errors="replace")
            codes=re.findall(r"(?m)^test_cmd exit code:\s*(\d+)\s*$",transcript)
            if len(codes)!=1:
                raise ValueError("Missing unique actual test-command exit status")
            code=int(codes[0])
            report=read(leaf/"report.json")
            parsed=read(leaf/"test_results.json")
            reward=(leaf/"reward.txt").read_text().strip()
            parser=raw["install_config"]["log_parser"]
            if report.get("log_parser") != parser or reward not in ("0","1") or report["resolved"] != (reward=="1"):
                raise ValueError("Native per-test report disagrees with raw reward")
            regenerated=scorer(parser)({"FAIL_TO_PASS":raw["FAIL_TO_PASS"],"PASS_TO_PASS":raw["PASS_TO_PASS"]},
                                       (leaf/"test_output.log").read_text(encoding="utf8",errors="replace"))
            if regenerated.pop("test_results") != parsed or regenerated!=report:
                raise ValueError("Raw native log reparse mismatch")
            if code==124 and "timed out" in att["controls"][mode].get("error","").lower():
                timeouts.add(mode)
            prefix=re.search(r"(?m)^V21_CHECKOUT declared=(\S+) actual=(\S+)$",transcript)
            summary["modes"][mode]={"native_exit":code,"reward":int(reward),"parsed":report["parsed_counts"],
                                    "observed_checkout_mismatch":bool(prefix),"native_report":str((leaf/"report.json").relative_to(ROOT)),
                                    "driver_sha256":sha(leaf/"driver.log"),"test_log_sha256":sha(leaf/"test_output.log"),
                                    "report_sha256":sha(leaf/"report.json"),"patch_sha256":hashlib.sha256(
                                        ("" if mode=="base" else raw["patch"]).encode("utf8","surrogateescape")).hexdigest()}
        if timeouts:
            relevant.append(summary);timeout_sets.append(timeouts)
    if len(relevant)<2 or not set.intersection(*timeout_sets):
        raise ValueError("No replicated timeout in the same control under the current method")
    record={"issue":name,"status":"environment_unusable","reason":"repeated_native_1800s_timeout",
            "scope":"This fixed image and local isolated verifier; not a model failure",
            "image":raw["image_name"],"base_commit":raw["base_commit"],"native_verifier":UPSTREAM,
            "common_timed_out_modes":sorted(set.intersection(*timeout_sets)), "attempts":relevant}
    save(case/"repeat_timeout_evidence.json",record)
    reasons=["repeated_native_1800s_timeout"]
    if all(all(x["observed_checkout_mismatch"] for x in a["modes"].values()) for a in relevant):
        reasons.append("image_checkout_not_clean_at_declared_base")
    decision={"id":name,"lang":rank["lang"],"status":"environment_unusable","reasons":reasons,
              "source_attempt":relevant[-1]["attempt"],"runtime_profile":NATIVE_NETWORK_PROFILE,
              "evidence":str((case/"repeat_timeout_evidence.json").relative_to(ROOT)),
              "evidence_sha256":sha(case/"repeat_timeout_evidence.json"),"ended":time.time()}
    save(case/"verdict.json",decision)
    return decision


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("issue")
    print(json.dumps(adjudicate(parser.parse_args().issue),indent=2))
