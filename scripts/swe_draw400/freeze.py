"""Audit eligibility, both native control logs and replacement order before publishing 400 tasks."""
import ast
import collections
import csv
import functools
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import tempfile
import time
import zlib
from fractions import Fraction
from pathlib import Path

from catalog import DATA, DB, EVIDENCE, LANGS, ROOT, SOURCE, WORK, allocation, save
from rank import jsonlines, write_lines
from rebench_v21 import DATASET, REVISION, UPSTREAM
from rebench_v21.grade import per_test
from box import NATIVE_NETWORK_PROFILE
from rebench_v21.pool import CATALOG, PAPER, SEED, catalogue, ranking_record
from rebench_v21.upstream.task_files import grader_source


def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*2**20),b""):h.update(b)
    return h.hexdigest()


@functools.lru_cache(maxsize=40)
def scorer(parser):
    ns={"__name__":"frozen_upstream_verifier"}
    exec(compile(grader_source(parser),"source-pinned-native-grader","exec"),ns)
    return ns["grade"]


def checked_observation(path,raw,mode):
    path=path.resolve()
    if not path.is_relative_to(ROOT):raise ValueError("Control path outside the study")
    outcome=read(path/"outcome.json")
    parser=raw["install_config"]["log_parser"];f2p=raw["FAIL_TO_PASS"];p2p=raw["PASS_TO_PASS"]
    conf={"FAIL_TO_PASS":f2p,"PASS_TO_PASS":p2p}
    expected=mode=="gold";patch=raw["patch"] if expected else ""
    if (outcome["patch_sha256"]!=hashlib.sha256(patch.encode("utf8","surrogateescape")).hexdigest()
            or outcome["image"]!=raw["image_name"] or outcome["upstream"]!=UPSTREAM
            or outcome.get("runtime_profile")!=NATIVE_NETWORK_PROFILE or outcome["workdir"]!=raw["workdir"]
            or outcome["test_command"]!=raw["install_config"]["test_cmd"]):
        raise ValueError("Bad native control provenance: "+str(path))
    if not (path/"report.json").exists():
        if outcome["passed"] is False and outcome.get("reason") in ("invalid_candidate_patch","private_test_patch_does_not_apply"):
            return False,{"reason":outcome["reason"],"outcome_sha256":sha(path/"outcome.json")}
        raise ValueError("Missing native report: "+str(path))
    report=read(path/"report.json");parsed=read(path/"test_results.json");reward=(path/"reward.txt").read_text().strip()
    if reward not in ("0","1") or (reward=="1")!=report["resolved"] or outcome["passed"]!=report["resolved"] or outcome["log_parser"]!=parser:
        raise ValueError("Native report/reward disagreement: "+str(path))
    regenerated=scorer(parser)(conf,(path/"test_output.log").read_text(encoding="utf8",errors="replace"))
    comparison=regenerated.pop("test_results")
    if not (regenerated==report and comparison==parsed):
        raise ValueError("Independent native log parse disagrees: "+str(path))
    by_name=per_test(report,parsed);required="PASSED" if expected else "FAILED"
    qualifies=(outcome.get("checkout_valid",True) and report["resolved"] is expected and f2p
               and all(by_name[n]["status"]==required for n in f2p) and all(by_name[n]["status"]=="PASSED" for n in p2p))
    receipt={"reward":int(reward),"f2p_passed":sum(report["fail_to_pass"].values()),"f2p_total":len(set(f2p)),
             "p2p_passed":sum(report["pass_to_pass"].values()),"p2p_total":len(set(p2p)),
             "report":str((path/"report.json").relative_to(ROOT)),"report_sha256":sha(path/"report.json"),
             "test_log_sha256":sha(path/"test_output.log"),"outcome_sha256":sha(path/"outcome.json")}
    return bool(qualifies),receipt


def confirm_control(path,raw,mode):
    ok,record=checked_observation(path,raw,mode)
    if not ok:raise ValueError("Control does not satisfy the signed gate: "+str(path))
    return record


def check_rejection(folder,decision,raw):
    if decision["status"]!="control_failed":
        if not decision.get("reasons"):raise ValueError("Non-test rejection requires an explicit reason")
        if decision["status"]=="environment_unusable" and "repeated_native_1800s_timeout" in decision["reasons"]:
            doc=folder/"repeat_timeout_evidence.json"
            record=read(doc)
            if sha(doc)!=decision.get("evidence_sha256") or record["image"]!=raw["image_name"] or len(record["attempts"])<2:
                raise ValueError("Missing replicated fixed-image timeout evidence")
            modes=set(record["common_timed_out_modes"])
            if not modes:raise ValueError("No same-control repeated native timeout")
            for attempt in record["attempts"]:
                if attempt["runtime_profile"]!=NATIVE_NETWORK_PROFILE:raise ValueError("Wrong timeout verifier environment")
                for mode in ("base","gold"):
                    val=attempt["modes"][mode]; report=ROOT/val["native_report"]
                    if (sha(report)!=val["report_sha256"] or sha(report.parent/"test_output.log")!=val["test_log_sha256"]
                            or sha(report.parent/"driver.log")!=val["driver_sha256"] or (mode in modes and val["native_exit"]!=124)):
                        raise ValueError("Fixed-image timeout attestation differs from its native logs")
        return
    pairs=[]
    for at in sorted(folder.glob("attempt-*")):
        if not (at/"result.json").is_file() or read(at/"result.json").get("runtime_profile")!=NATIVE_NETWORK_PROFILE:continue
        for prefix in (at,at/"confirmation"):
            if all((prefix/t/"outcome.json").is_file() for t in ("base","gold")):
                comparisons=[checked_observation(prefix/t,raw,t)[0] for t in ("base","gold")]
                pairs.append(all(comparisons))
    if not pairs or all(pairs):
        raise ValueError("Rejected candidate lacks an observed disqualifying control pair: "+raw["instance_id"])


def verify_oci_metadata(image):
    pinned=image.rsplit("@",1)[1];directory=ROOT/".runtime/swe_rebench_v21/incoming"/pinned[7:]
    def read_blob(digest):
        p=directory/"blobs/sha256"/digest[7:]
        if "sha256:"+sha(p)!=digest:raise ValueError("OCI descriptor changed: "+str(p))
        return read(p)
    selected=pinned;manifest=read_blob(pinned)
    while "manifests" in manifest:
        choices=[d for d in manifest["manifests"] if d.get("platform",{}).get("os")=="linux" and d["platform"].get("architecture")=="amd64"]
        selected=choices[0]["digest"];manifest=read_blob(selected)
    cfg=manifest["config"]["digest"];settings=read_blob(cfg)
    if (settings["os"],settings["architecture"])!=("linux","amd64"):raise ValueError("Incorrect OCI platform")
    for item in manifest["layers"]:
        if (directory/"blobs/sha256"/item["digest"][7:]).stat().st_size!=item["size"]:raise ValueError("Missing OCI layer")
    return {"selected_manifest_digest":selected,"image_config_digest":cfg,"platform":"linux/amd64"}


REASONS_ZH={
    "image_checkout_not_clean_at_declared_base":"镜像签出不等于干净的修复前提交",
    "unstable_paired_controls":"相同固定补丁复验结果不一致",
    "empty_patch_resolved":"空补丁也通过官方评分",
    "empty_target_already_passes":"空补丁上已有目标测试通过",
    "empty_target_missing_skipped_or_error":"空补丁未明确观察到所有目标测试失败",
    "empty_regressions_not_all_passing":"空补丁的原有回归测试没有全部通过",
    "reference_not_all_passing":"参考补丁未使目标和回归测试全部通过",
    "scope_ineligible":"验证内容不适合本次执行范围",
    "repeated_native_1800s_timeout":"同一固定镜像重复触发原生测试 30 分钟超时",
    "environment_unusable":"相同镜像复查后的执行环境问题",
    "image_unavailable":"经复核的固定镜像不可用",
}


def main_reason(line):
    if line["status"]=="environment_unusable" and "repeated_native_1800s_timeout" in line["reasons"].split("|"):
        return "repeated_native_1800s_timeout"
    if line["status"] in ("scope_ineligible","environment_unusable","image_unavailable"):return line["status"]
    flags=line["reasons"].split("|")
    for k in REASONS_ZH:
        if k in flags:return k
    return flags[0]


def summary_document(certificate, audit):
    lines=["# SWE-rebench V2.1 外部训练题池验收",
           "",f"正式冻结 **400 个不同的 GitHub 仓库 ID 与 PR 组合**。每题均在独立原生镜像覆盖层通过空补丁与参考补丁两项准入检查，并从原始日志独立复算。",
           "", "| 语种 | 原定 | 冻结 | 处理的排序前缀 | 淘汰 | 入选候补 |","|---|---:|---:|---:|---:|---:|"]
    for k in ("python","go","js","rust","java","php","ts","c","cpp"):
        v=certificate["languages"][k]
        lines.append(f"| {k} | {v['planned']} | {v['accepted']} | {v['reviewed_prefix']} | {v['rejected']} | {v['accepted_reserves']} |")
    primary=collections.Counter(main_reason(r) for r in audit if r["status"]!="accepted")
    lines += ["","## 替补原因","","下表将每个淘汰候选计入一项主要原因。逐项原因组合、原始位置、最终递补题号和对照日志索引见同目录的 replacement_audit.csv。","","| 主要原因 | 道数 |","|---|---:|"]
    lines += [f"| {REASONS_ZH.get(k,k)} | {n} |" for k,n in primary.most_common()]
    flags=certificate.get("all_rejection_flags_nonexclusive",{})
    lines+=["",f"共有 {flags.get('reference_not_all_passing',0)} 个淘汰候选出现参考补丁未全过。此数可与其他原因重叠。"]
    for move in certificate["cross_language_shortfall_transfers"]:
        lines += ["", f"语种 {move['source_language']} 的候选已经用尽。名额按预定公式转入 {move['destination_language']}，对应题号为 {move['final_issue']}。"]
    lines += ["",f"题单 SHA-256 为 \x60{certificate['manifest_sha256']}\x60。按源码、镜像摘要、测试解析器及双对照证据冻结，未采集教师轨迹或启动微调。",
              "", "每个 tasks/<题号>/ 目录保有原始行、身份文件和规范任务描述。后续可从 manifest.jsonl 的 oci_layout 调用 v21-prepare，在项目内按需展开原生镜像。冻结资料本身保留为只读输入。"]
    return "\n".join(lines)+"\n"


def publish(quotas,orders,finals,decisions):
    if not read(EVIDENCE/"ranking/ranking_status.json")["all_repositories_resolved"]:raise ValueError("Incomplete ranking")
    if sum(quotas.values())!=400 or any(len(finals[k])!=quotas[k] for k in LANGS):
        raise ValueError("Cannot freeze partial draw")
    commitment=read(DATA/"inputs/rank_commitment.json")
    if (commitment["exclusions_sha256"]!=sha(CATALOG) or commitment["rank_sha256"]!={k:sha(EVIDENCE/"ranking"/(k+".jsonl")) for k in LANGS}):
        raise ValueError("Final ranks or exclusions disagree with the pre-outcome selection commitment")
    target=DATA/"frozen"
    if target.exists():
        certificate=read(target/"certificate.json")
        if sha(target/"manifest.jsonl")!=certificate["manifest_sha256"]:raise ValueError("Existing freeze corrupted")
        return certificate
    live=read(EVIDENCE/"progress.json");live.update(phase="auditing_native_logs",utc_epoch=time.time());save(EVIDENCE/"progress.json",live)
    rows=[];audit=[];summary={};seen=set();reasons=collections.Counter()
    initial=allocation()['quotas'];winners_by_lang={}
    idmap={r["requested"]:r for r in jsonlines(DATA/"inputs/identities.jsonl")}
    with sqlite3.connect(DB) as db, tempfile.TemporaryDirectory(dir=DATA,prefix=".freezing-") as td:
        temp=Path(td)/"frozen";temp.mkdir();(temp/"tasks").mkdir()
        for lang in LANGS:
            order=orders[lang];q=quotas[lang];allocated=max(q,initial[lang])
            ranked=order if q<initial[lang] else decisions[lang]
            if ranked!=order[:len(ranked)]:raise ValueError("Audit must cover the full rank prefix")
            if order!=sorted(order,key=lambda r:(r["rank"],r["github_id"],r["pr"],r["base"])):raise ValueError("Invalid rank order")
            pending=collections.deque();slot_wins={};lang_audit=[];local_reasons=collections.Counter()
            for i,r in enumerate(ranked,1):
                name=r["id"];folder=EVIDENCE/"cases"/name;decision=read(folder/"verdict.json")
                raw=json.loads(zlib.decompress(db.execute("select payload from rows where id=?",(name,)).fetchone()[0]))
                who=idmap[raw["repo"].casefold()];pos=ranking_record(raw,who)
                if (pos["github_id"],pos["pr"],pos["rank_sha256"])!=(r["github_id"],r["pr"],r["rank"]):
                    raise ValueError("PR identity or sampling hash mismatch")
                slot=i if i<=allocated else pending.popleft()
                item={"language":lang,"position":i,"slot":slot,"issue":name,"role":"primary" if i<=initial[lang] else ("quota_transfer" if i<=allocated else "reserve"),
                      "status":decision["status"],"reasons":"|".join(decision.get("reasons",[])),
                      "decision":str((folder/"verdict.json").relative_to(ROOT))}
                attempt_dir=folder/("attempt-%02d"%decision.get("source_attempt",0))
                item["primary_reason_zh"]="" if decision["status"]=="accepted" else REASONS_ZH.get(main_reason(item),main_reason(item))
                for mode in ("base","gold"):
                    leaf=attempt_dir/mode
                    pf=next((leaf/n for n in ("outcome.json","report.json","driver.log") if (leaf/n).is_file()),None)
                    item[mode+"_evidence"]=str(pf.relative_to(ROOT)) if pf is not None else ""
                lang_audit.append(item)
                if decision["status"]!="accepted":
                    if decision["status"] not in ("control_failed","environment_unusable","scope_ineligible","image_unavailable"):
                        raise ValueError("Pending or unsupported decision")
                    check_rejection(folder,decision,raw)
                    pending.append(slot);local_reasons[item["reasons"]]+=1;continue
                key=(r["github_id"],r["pr"])
                if key in seen:raise ValueError("Duplicate PR in freeze")
                seen.add(key);slot_wins[slot]=name
                at=folder/f"attempt-{decision['source_attempt']:02d}"
                record=read(at/"result.json")
                if record["status"]!="accepted" or record.get("runtime_profile")!=NATIVE_NETWORK_PROFILE or record["rank_sha256"]!=r["rank"]:raise ValueError("Invalid accepted attestation")
                location=temp/"tasks"/name;location.mkdir()
                for file in ("row.json","identity.json","task.json"):
                    shutil.copyfile(folder/"input"/file,location/file)
                if read(location/"row.json")!=raw:raise ValueError("Frozen row differs from pinned dataset")
                if sha(location/"row.json")!=sha(folder/"input/row.json"):raise ValueError("Row copy mismatch")
                digest=r["image"].split("@sha256:")[1]
                receipt={"instance_id":name,"language":lang,"repo":r["repo"],"canonical_repo":r["canonical"],"github_id":r["github_id"],
                         "pr":r["pr"],"base_commit":r["base"],"image_name":r["image"],"image_digest":"sha256:"+digest,
                         "rank_sha256":r["rank"],"rank_position":i,"slot":slot,"source_role":item["role"],
                         "source_row":f"tasks/{name}/row.json","row_file_sha256":sha(location/"row.json"),
                         "identity_file":f"tasks/{name}/identity.json","identity_file_sha256":sha(location/"identity.json"),
                         "task_file":f"tasks/{name}/task.json","task_file_sha256":sha(location/"task.json"),
                         "oci_layout":".runtime/swe_rebench_v21/incoming/"+digest,**verify_oci_metadata(r["image"]),
                         "base":confirm_control(at/"base",raw,"base"),"gold":confirm_control(at/"gold",raw,"gold")}
                rows.append(receipt)
            if len(slot_wins)!=q or set(slot_wins.values())!={x["id"] for x in finals[lang]}:
                raise ValueError("Unfilled or inconsistent accepted slots")
            winners_by_lang[lang]=slot_wins
            for e in lang_audit:e["final_issue_for_slot"]=slot_wins.get(e["slot"],"")
            audit.extend(lang_audit);reasons.update(local_reasons)
            summary[lang]={"planned":initial[lang],"accepted":q,"reviewed_prefix":len(ranked),
                           "rejected":len(ranked)-q,"accepted_reserves":sum(e["role"]=="reserve" and e["status"]=="accepted" for e in lang_audit),
                           "reasons":dict(local_reasons)}
        adjustments=[]
        assigned={k:min(quotas[k],initial[k]) for k in LANGS}
        for lang in LANGS:
            if quotas[lang]>=initial[lang]:continue
            lost=[i for i in range(1,initial[lang]+1) if i not in winners_by_lang[lang]]
            for slot in lost:
                candidates=[k for k in LANGS if assigned[k]<quotas[k]]
                receiving=min(candidates,key=lambda k:(-Fraction(PAPER[k],assigned[k]+1),k))
                assigned[receiving]+=1;win=winners_by_lang[receiving][assigned[receiving]]
                adjustments.append({"source_language":lang,"exhausted_slot":slot,"destination_language":receiving,
                                    "destination_slot":assigned[receiving],"final_issue":win})
                for e in audit:
                    if e["language"]==lang and e["slot"]==slot:e["final_issue_for_slot"]=win
        if any(not r["final_issue_for_slot"] for r in audit) or len(seen)!=400:raise ValueError("Expected 400 unique verified PRs and a complete replacement crosswalk")
        write_lines(temp/"manifest.jsonl",rows)
        with (temp/"replacement_audit.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=list(audit[0]));writer.writeheader();writer.writerows(audit)
        shutil.copyfile(CATALOG,temp/"exclusions.json");shutil.copyfile(DATA/"inputs/plan.json",temp/"plan.json")
        shutil.copyfile(DATA/"inputs/source.json",temp/"source.json")
        shutil.copyfile(DATA/"inputs/rank_commitment.json",temp/"rank_commitment.json")
        cert={"frozen_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"dataset":DATASET,"revision":REVISION,"upstream":UPSTREAM,
              "runtime_profile":NATIVE_NETWORK_PROFILE,"seed":SEED,"cross_language_shortfall_transfers":adjustments,"manifest_sha256":sha(temp/"manifest.jsonl"),"replacement_audit_sha256":sha(temp/"replacement_audit.csv"),
              "exclusions_sha256":sha(temp/"exclusions.json"),"rank_sha256":{k:sha(EVIDENCE/"ranking"/(k+".jsonl")) for k in LANGS},
              "reviewed_unique_candidates":len(audit),"not_admitted_in_final_rank_prefixes":len(audit)-400,
              "accepted_within_language_reserves":sum(e["role"]=="reserve" and e["status"]=="accepted" for e in audit),
              "eligible_unique_prs":400,"accepted_unique_repositories":len({r["github_id"] for r in rows}),"verified_control_runs_for_accepted":800,"languages":summary,
              "rejections_by_reason_combination":dict(reasons),"metadata_filters":read(DATA/"inputs/metadata_counts.json"),
              "identity_filters":read(EVIDENCE/"ranking/ranking_status.json")["losses_after_metadata"],
              "sampling_inference_calls":0,"training_runs":0}
        cert["verification_method"]={
            "localhost_runtime_check_sha256":sha(EVIDENCE/"verification_method_check/localhost_fixture.json"),
            "fixed_calibration_pair_sha256":sha(EVIDENCE/"verification_method_check/localhost-native-spectree-64/summary.json"),
            "pre_correction_provisional_decisions_not_used":read(EVIDENCE/"verification_method_check/pre_localhost_score_counts.json")["classifications"]}
        cert["all_rejection_flags_nonexclusive"]=dict(collections.Counter(flag for line in audit if line["status"]!="accepted"
                    for flag in set(line["reasons"].split("|")) if flag))
        evidence_counts=collections.Counter()
        for line in audit:
            for at in (EVIDENCE/"cases"/line["issue"]).glob("attempt-*"):
                if not (at/"result.json").is_file() or read(at/"result.json").get("runtime_profile")!=NATIVE_NETWORK_PROFILE:continue
                for prefix in (at,at/"confirmation"):
                    for mode in ("base","gold"):
                        if (prefix/mode/"outcome.json").is_file():evidence_counts[mode+"_outcomes"]+=1
                        if (prefix/mode/"report.json").is_file():evidence_counts[mode+"_native_reports"]+=1
        cert["control_evidence_for_final_prefixes"]=dict(evidence_counts)
        cert["accepted_without_listed_p2p"]=sum(r["gold"]["p2p_total"]==0 for r in rows)
        early={p.parent.name for p in (EVIDENCE/"cases").glob("*/ranked_reserve_precheck.json")}
        actual_prefix={r["issue"] for r in audit}
        cert["overlapped_reserve_checks"]={"within_final_prefix":sorted(early & actual_prefix),
                                          "outside_final_prefix":sorted(early - actual_prefix)}
        cert["primary_rejection_reasons"]=dict(collections.Counter(main_reason(line) for line in audit if line["status"]!="accepted"))
        save(temp/"certificate.json",cert)
        (temp/"summary.md").write_text(summary_document(cert,audit),encoding="utf8")
        for child in temp.rglob("*"):
            if child.is_file():child.chmod(0o444)
        temp.rename(target)
    save(EVIDENCE/"freeze_seal.json",{"manifest_sha256":cert["manifest_sha256"],"certificate_sha256":sha(target/"certificate.json"),
                                     "qualifying_prs":400,"created_utc":cert["frozen_utc"]})
    state=read(EVIDENCE/"progress.json");state.update(phase="frozen",frozen_manifest=str((target/"manifest.jsonl").relative_to(ROOT)),manifest_sha256=cert["manifest_sha256"])
    save(EVIDENCE/"progress.json",state)
    print("FROZEN",len(rows),cert["manifest_sha256"],flush=True)
    return cert
