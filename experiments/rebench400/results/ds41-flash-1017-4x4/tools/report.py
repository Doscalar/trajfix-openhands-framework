"""Generate the ReBench report from one collection and its official export."""
import argparse
import csv
import hashlib
import json
import shlex
from collections import Counter
from pathlib import Path
from terminal_exceptions import terminal_records

GROUPS = ("Solved", "Recovered", "Unrepaired", "Resampled")
CATEGORIES = ("Repair only", "Both", "Resampling only", "Neither", "Replay blocked", "Pending")


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def write_csv(path, fields, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def attempt(folder, label, kind, branch, round_number):
    result_path = folder / (label + ".json")
    work = folder / "rounds" / label
    trajectory = work / "trajectory.json"
    if not result_path.exists() and not work.exists():
        return None
    result = read(result_path) if result_path.exists() else {}
    trace = result.get("trace", {}) if kind == "repair" else result
    if not trace and trajectory.exists():
        trace = read(trajectory)
    score_path = work / "official/outcome.json"
    score = trace.get("score") or (read(score_path) if score_path.exists() else {})
    progress = work / "progress.json"
    status = result.get("status") or score.get("reason")
    if status is None:
        if score.get("passed") is not None:
            status = "passed" if score["passed"] else "failed"
        else:
            status = read(progress)["phase"] if progress.exists() else "pending"
    files = result.get("correction_scope", {}).get("files", [])
    requests = [read(p) for p in (work / "private/requests").glob("*.json")]
    patch = trace.get("patch")
    patch_path = work / "candidate.patch"
    if patch is not None and not patch_path.exists():
        work.mkdir(parents=True, exist_ok=True)
        patch_path.write_bytes(patch.encode("utf8", "surrogateescape"))
    row = dict(
        instance_id=folder.name, attempt=label, kind=kind, branch=branch, round=round_number,
        status=status, environment_error_reason=(result.get("detail") or {}).get("reason"),
        environment_error_step=(result.get("detail") or {}).get("step"),
        stop=trace.get("stop"), steps=len(trace["steps"]) if "steps" in trace else None,
        result_complete=result_path.exists(), official_passed=score.get("passed") if score.get("submitted", True) else None,
        native_reward=score.get("native_reward"), score_reason=score.get("reason"),
        test_command_exit=score.get("test_command_exit"),
        error_step=(result.get("diagnosis") or {}).get("error_step"),
        correction_files=json.dumps([f["path"] for f in files]),
        correction_functions=json.dumps([fun["name"] for f in files for fun in f["functions"]]),
        patch_sha256=hashlib.sha256(patch.encode("utf8", "surrogateescape")).hexdigest() if patch is not None else None,
        patch_path=str(work / "candidate.patch") if (work / "candidate.patch").exists() else None,
        trajectory_path=str(trajectory if trajectory.exists() else result_path) if trace else None,
        score_path=str(score_path) if score_path.exists() else None,
        records_dir=str(work),
        model_calls_recorded=len(requests),
        request_seconds=sum(r.get("request_seconds", 0) for r in requests)
        if any("request_seconds" in r for r in requests) else None,
        requested_models=",".join(sorted({r["requested"] for r in requests if r.get("requested")})),
        observed_models=",".join(sorted({r["model"] for r in requests if r.get("model")})),
    )
    for field in ("fail_to_pass", "pass_to_pass"):
        tests = score.get(field)
        row[field + "_passed"] = sum(tests.values()) if tests is not None else None
        row[field + "_total"] = len(tests) if tests is not None else None
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [r.get("usage", {}).get(field) for r in requests]
        row[field] = sum(v for v in values if v is not None) if any(v is not None for v in values) else None
    return row


def export_counts(export, ids, expected):
    counts = {}
    pairs = {}
    for group in GROUPS:
        rows = jsonl(export / (group + ".jsonl"))
        counts[group] = Counter(r["instance_id"] for r in rows)
        if not counts[group].keys() <= ids:
            raise ValueError(f"{group} contains cases outside the manifest")
        label = "paired_recovery" if group == "Unrepaired" else "trajectory_id"
        pairs[group] = Counter((r["instance_id"], r[label]) for r in rows)
        if pairs[group] != expected[group]:
            raise ValueError(f"{group} does not match the case records")
    if pairs["Recovered"] != pairs["Unrepaired"]:
        raise ValueError("Recovered and Unrepaired pairing differs")
    return counts


def ratio(n, d):
    return f"{n}/{d} ({n/d:.1%})" if d else "N/A"


def tables(out, cases, counts):
    failed = [r for r in cases if r["base_result"] == "failed"]
    languages = sorted({r["language"] for r in cases})
    overall = []
    for language in ["All", *languages]:
        cohort = [r for r in cases if language == "All" or r["language"] == language]
        subset = [r for r in cohort if r["base_result"] == "failed"]
        total, f = len(cohort), len(subset)
        comparable = [c for c in subset if not c["repair_environment_error_branches"]]
        comparable_r = sum(c["repair_success"] is True for c in comparable)
        comparable_q = sum(c["resample_success"] is True for c in comparable)
        s = sum(r["base_result"] == "passed" for r in cohort)
        r = sum(c["repair_success"] is True for c in subset)
        q = sum(c["resample_success"] is True for c in subset)
        counts_by_group = {g: sum(counts[g][c["instance_id"]] for c in cohort) for g in GROUPS}
        repair_done = sum(c["repair_completed"] for c in subset)
        repair_passed = sum(c[f"repair{branch}_round{round_number}"] == "recovered"
                            for c in subset for branch in range(1, 5) for round_number in range(1, 3))
        done = sum(c["resample_completed"] for c in subset)
        passed = sum(c[f"resample{i}"] == "passed" for c in subset for i in range(1, 5))
        overall.append(dict(language=language, total=total, S=s, F=f, no_initial_verdict=total-s-f,
                            initial_tool_errors=sum(c["base_result"] == "tool_environment_error" for c in cohort),
                            repair_branches_completed=repair_done, repair_branches_passed=repair_passed,
                            repair_branch_rate=ratio(repair_passed, 4*f) if repair_done == 4*f else "Pending",
                            resamples_completed=done, resample_attempts_passed=passed,
                            resample_attempt_rate=ratio(passed, 4*f) if done == 4*f else "Pending",
                            R=r, Q=q, pending=sum(c["comparison"] == "Pending" for c in subset),
                            repair_rate=ratio(r, f), resample_rate=ratio(q, f),
                            replay_blocked_cases=sum(bool(c["repair_environment_error_branches"]) for c in subset),
                            replay_blocked_branches=sum(c["repair_environment_error_branches"] for c in subset),
                            comparable_F=len(comparable), comparable_R=comparable_r, comparable_Q=comparable_q,
                            comparable_repair_rate=ratio(comparable_r, len(comparable)),
                            comparable_resample_rate=ratio(comparable_q, len(comparable)),
                            rate_scope="Observed successes / all initial failures; replay errors remain unscored",
                            repair_coverage=ratio(s+r, total), resample_coverage=ratio(s+q, total),
                            **counts_by_group))
    write_csv(out / "summary.csv", overall[0], overall)
    comparisons = []
    for category in CATEGORIES:
        ids = [r["instance_id"] for r in failed if r["comparison"] == category]
        comparisons.append(dict(comparison=category, count=len(ids), instance_ids=" ".join(ids)))
    write_csv(out / "comparison.csv", comparisons[0], comparisons)
    return overall, comparisons, failed


def plots(out, overall, comparisons, failed, resamples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = ("#3a75af", "#3ba582", "#ec9b43", "#767e89", "#b685b8", "#c9ccd4")
    stats = overall[0]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    cohorts = [(stats["F"], stats["R"], stats["Q"]),
               (stats["comparable_F"], stats["comparable_R"], stats["comparable_Q"])]
    for index, shift, color, label in ((1, -.18, colors[0], "Repair"),
                                      (2, .18, colors[2], "Resampling")):
        for x, row in enumerate(cohorts):
            n, d = row[index], row[0]
            if d:
                ax.bar(x + shift, n / d, .34, color=color, label=label if x == 0 else None)
                ax.text(x + shift, n / d + .025, f"{n}/{d}\n{n/d:.1%}", ha="center", va="bottom")
    ax.set_xticks([0, 1], [f"All initial failures (F={stats['F']})\nObserved end-to-end success",
                           f"Comparable cases (F={stats['comparable_F']})\nReplay-blocked cases excluded"])
    ax.set(ylim=(0, 1), ylabel="Cases with at least one official success",
           title="Repair vs. resampling after an initial failure")
    ax.set_xlabel("Per case: 4 repair branches (up to 2 rounds each) vs. 4 fresh resamples", labelpad=12)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if stats["F"]:
        ax.legend(loc="upper right")
    fig.savefig(out / "success_rates.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 2.5), layout="constrained")
    left = 0
    for row, color in zip(comparisons, colors):
        n = row["count"]
        if n == 0:
            continue
        ax.barh([0], [n], left=left, color=color, label=f'{row["comparison"]} ({n})')
        if n >= max(1, len(failed) * .04):
            ax.text(left + n / 2, 0, str(n), ha="center", va="center", color="white")
        left += n
    ax.set(yticks=[], xlabel="Cases", title=f"Outcome after an initial failure (F={len(failed)})")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, -.34), frameon=False)
    fig.savefig(out / "comparison.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    if failed:
        xs = range(1, resamples + 1)
        cumulative = [sum(any(c[f"resample{i}"] == "passed" for i in range(1, n + 1))
                          for c in failed) for n in xs]
        ax.plot(xs, [n / len(failed) for n in cumulative], "o-", color=colors[2], label="Resampling")
        ax.axhline(overall[0]["R"] / len(failed), linestyle="--", color=colors[0],
                   label="Observed repair success after four branches")
        ax.legend()
    ax.set(xticks=range(1, resamples + 1), ylim=(0, 1), xlabel="Resampling attempts",
           ylabel="Share of initial failures", title=f"Cumulative observed success (F={len(failed)}, replay-blocked={overall[0]['replay_blocked_cases']})")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(out / "resampling_curve.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    rows = overall[1:]
    for field, shift, color, label in (("R", -.19, colors[0], "Repair"), ("Q", .19, colors[2], "Resampling")):
        ax.bar([i + shift for i, row in enumerate(rows) if row["F"]],
               [row[field] / row["F"] for row in rows if row["F"]], .38, color=color, label=label)
    ax.set_xticks(range(len(rows)), [f"{r['language']}\nF={r['F']}, E={r['replay_blocked_cases']}" for r in rows])
    ax.set(ylim=(0, 1), ylabel="Observed successes / initial failures",
           title="E = cases with unscored replay errors; full F retained in denominator")
    for i, row in enumerate(rows):
        if not row["F"]:
            ax.text(i, .02, "N/A", ha="center", va="bottom", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    fig.savefig(out / "by_language.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output or run / "report"
    protocol = read(run / "protocol.json")
    repairs = protocol["independent_repair_runs"]
    rounds = protocol["diagnosis_rounds_per_run"]
    resamples = protocol["independent_resamples_per_initial_failure"]
    if (repairs, resamples) != (4, 4):
        raise ValueError("Expected four independent repair and four resampling attempts")
    manifest = jsonl(Path(__file__).with_name("manifest.jsonl"))
    ids = {r["instance_id"] for r in manifest}
    if len(ids) != len(manifest) or len(ids) != 400:
        raise ValueError("Expected 400 distinct frozen cases")
    cases, attempts = [], []
    exceptions = {row["instance_id"]: row for row in terminal_records(run)}
    if not exceptions.keys() <= ids:
        raise ValueError("Terminal exception outside the frozen manifest")
    for exception in exceptions.values():
        work = Path(exception["records_dir"])
        for name, checksum in exception["file_sha256"].items():
            if hashlib.sha256((work / name).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Terminal exception record changed: {work / name}")
    expected = {g: Counter() for g in GROUPS}
    labels = [("base", "initial", None, 1)]
    labels += [(f"repair{b}_round{i}", "repair", b, i) for b in range(1, repairs + 1) for i in range(1, rounds + 1)]
    labels += [(f"resample{i}", "resample", i, 1) for i in range(1, resamples + 1)]
    for item in manifest:
        iid = item["instance_id"]
        folder = run / "cases" / iid
        indexed = {}
        for label, kind, branch, rnd in labels:
            row = attempt(folder, label, kind, branch, rnd)
            if row:
                if label == "base" and iid in exceptions:
                    if row["result_complete"] or row["official_passed"] is not None:
                        raise ValueError("Terminal exception conflicts with an initial result")
                    row["status"] = exceptions[iid]["status"]
                    row["environment_error_reason"] = exceptions[iid]["reason"]
                indexed[label] = row
                attempts.append(row)
        base = indexed.get("base", {})
        score = base.get("official_passed")
        base_result = ("passed" if score is True else "failed" if score is False else
                       "not_submitted" if base.get("result_complete") else "pending")
        if iid in exceptions:
            base_result = "tool_environment_error"
        recorded = read(folder / "sets.json")["sets"] if (folder / "sets.json").exists() else None
        row = dict(instance_id=iid, repo=item["repo"], language=item["language"], base_result=base_result,
                   base_status=base.get("status"), approved_terminal_exception=iid in exceptions,
                   records_dir=str(folder))
        for label, *_ in labels[1:]:
            row[label] = indexed.get(label, {}).get("status")
        successes = {}
        complete = {}
        for kind in ("repair", "resample"):
            group = [a for a in indexed.values() if a["kind"] == kind]
            successes[kind] = any(a["official_passed"] is True for a in group)
            done = {a["branch"] for a in group if a["result_complete"] and
                    (kind == "resample" or a["round"] == rounds or a["status"] != "failed")}
            complete[kind] = len(done) == (repairs if kind == "repair" else resamples)
            row[f"{kind}_completed"] = len(done) if base_result == "failed" else None
            row[f"{kind}_success"] = (successes[kind] or (False if complete[kind] else None)) if base_result == "failed" else None
        row["repair_environment_error_branches"] = len({a["branch"] for a in indexed.values()
            if a["kind"] == "repair" and a["status"] == "replay_environment_error" and a["result_complete"]})
        if row["repair_environment_error_branches"] and not successes["repair"]:
            row["repair_success"] = None
        row["comparison"] = None
        if base_result == "failed":
            categories = {(True, False): "Repair only", (True, True): "Both",
                          (False, True): "Resampling only", (False, False): "Neither"}
            row["comparison"] = ("Replay blocked" if row["repair_environment_error_branches"] else
                                  categories[successes["repair"], successes["resample"]]) if all(complete.values()) else "Pending"
        if recorded:
            actual = {
                "Solved": ["base"] if base_result == "passed" else [],
                "Recovered": [a["attempt"] for a in indexed.values()
                              if a["kind"] == "repair" and a["official_passed"] is True],
                "Resampled": [a["attempt"] for a in indexed.values()
                              if a["kind"] == "resample" and a["official_passed"] is True],
            }
            actual["Unrepaired"] = ["base"] * len(actual["Recovered"])
            for group in GROUPS:
                if Counter(recorded[group]) != Counter(actual[group]):
                    raise ValueError(f"{iid} {group} differs from actual scored attempts")
                keys = recorded["Recovered"] if group == "Unrepaired" else recorded[group]
                expected[group].update((iid, label) for label in keys)
        cases.append(row)
    completed = sum((run / "cases" / iid / "sets.json").exists() for iid in ids)
    accounted = completed + len(exceptions)
    if accounted == len(ids):
        if any(c["base_result"] == "pending" or c["comparison"] == "Pending" for c in cases):
            raise ValueError("Completed collection contains unfinished or infrastructure-error attempts")
        failed = [c for c in cases if c["base_result"] == "failed"]
        if sum(c["repair_completed"] for c in failed) != repairs * len(failed):
            raise ValueError("Independent repair branch count is incomplete")
        if sum(c["resample_completed"] for c in failed) != resamples * len(failed):
            raise ValueError("Independent resampling count is incomplete")
    counts = export_counts(args.export, ids, expected)
    output.mkdir(parents=True, exist_ok=True)
    interruption_log = run / "interrupted_samples.jsonl"
    interruptions = jsonl(interruption_log) if interruption_log.exists() else []
    interruption_fields = ("instance_id", "attempt", "time", "reason", "model_calls_recorded",
                           "trajectory_finalized", "official_result_available", "archive", "trigger_log",
                           "request_seconds", "prompt_tokens", "completion_tokens", "total_tokens")
    for record in interruptions:
        archive = Path(record["archive"])
        for relative, expected_hash in record["file_sha256"].items():
            if hashlib.sha256((archive / relative).read_bytes()).hexdigest() != expected_hash:
                raise ValueError(f"Interrupted sample archive changed: {archive / relative}")
        receipts = [read(p) for p in (archive / "private/requests").glob("*.json")]
        record["request_seconds"] = (sum(p.get("request_seconds", 0) for p in receipts)
                                     if any("request_seconds" in p for p in receipts) else None)
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            values = [p.get("usage", {}).get(field) for p in receipts]
            record[field] = sum(v for v in values if v is not None) if any(v is not None for v in values) else None
    write_csv(output / "interrupted_attempts.csv", interruption_fields,
              [{key: record[key] for key in interruption_fields} for record in interruptions])
    write_csv(output / "cases.csv", cases[0], cases)
    if attempts:
        write_csv(output / "attempts.csv", attempts[0], attempts)
        write_csv(output / "environment_errors.csv", attempts[0],
                  [a for a in attempts if a["status"] in ("replay_environment_error", "initial_tool_environment_error")])
    overall, comparisons, failed = tables(output, cases, counts)
    plots(output, overall, comparisons, failed, resamples)
    stats = overall[0]
    source_path = run / "source.json"
    source = read(source_path) if source_path.exists() else {}
    requested = sorted({name for a in attempts for name in a["requested_models"].split(",") if name})
    observed = sorted({name for a in attempts for name in a["observed_models"].split(",") if name})
    notes = [
        "ReBench400 实验结果与统计口径",
        f"已结案：{accounted}/400；原生完成记录 {completed}；用户确认的未评分首跑异常 {len(exceptions)}；提交：{source.get('git_commit', '未提供')}",
        f"请求模型：{', '.join(requested) or '无回执'}；服务返回模型名：{', '.join(observed) or '无回执'}",
        "协议：每题首跑 1 次；可评分的首跑失败题有 4 条独立修复分支，每条最多 2 轮；另做 4 次独立从头重采样。",
        f"首跑通过 S={stats['S']}；进入比较 F={stats['F']}；未提交或尚无初始判定={stats['no_initial_verdict']}。",
        f"其中首跑工具异常 {stats['initial_tool_errors']} 题，保留原协议并按用户决定停止重复恢复；不进入修复/重采样分母。",
        f"按题至少一次成功：修复 {stats['repair_rate']}；重采样 {stats['resample_rate']}。",
        f"按独立分支/尝试成功：修复 {stats['repair_branch_rate']}；重采样 {stats['resample_attempt_rate']}。",
        f"待定对比案例：{stats['pending']}；重放环境异常：{stats['replay_blocked_cases']} 题、{stats['replay_blocked_branches']} 条分支。",
        "环境异常按用户确认的原协议单列，官方结果和测试计数留空，不作为模型测试失败。",
        "全体 F 的通过率表示实际观测到的端到端成功率；同时提供排除重放异常题后的同题对比。",
        f"排除重放异常后的同题分母 F'={stats['comparable_F']}：修复 {stats['comparable_repair_rate']}；重采样 {stats['comparable_resample_rate']}。",
        f"基础设施中断记录：{len(interruptions)} 次，原始回包已归档；未完成逻辑尝试的重试单独列入 interrupted_attempts.csv。",
        "模型调用数、token 数和请求耗时只统计留存回执，不包含没有留存回执的 SDK 重试。",
        "cases.csv：400 题逐题结果；attempts.csv：各逻辑尝试及修复轮次；summary.csv：总体与分语言统计。",
        "comparison.csv：同题对照分类；environment_errors.csv：环境异常明细；interrupted_attempts.csv：中断记录及已记录用量。",
        "success_rates.png：总体/可比较同题通过率；comparison.png：同题结果分布；resampling_curve.png：累计重采样成功率；by_language.png：分语言比较。",
        "四类 JSONL 条数：" + "; ".join(f"{g}={stats[g]}" for g in GROUPS),
        "Recovered 和 Unrepaired 已按题号与配对轨迹 ID 核对。已完成尝试的轨迹、补丁和官方日志位于 cases；未评分中断只保留实际产生的记录，不伪造完整轨迹或测试结果。",
        f"原始记录：{run}", f"JSONL 快照：{args.export.resolve()}",
        "复现表图：" + shlex.join(["python", str(Path(__file__).resolve()), str(run), str(args.export.resolve())]),
        "本报告不包含微调结果。",
    ]
    (output / "README.txt").write_text("\n".join(notes) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
