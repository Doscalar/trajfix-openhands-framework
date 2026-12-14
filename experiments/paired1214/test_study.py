"""Offline end-to-end tests using real OpenHands serialization and scripted, unpaid tools."""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch

import study
import design
import engine
import inputs
import report
import replay_state
from task import Task, read, save, require_submission_rule, LEGACY_SUBMISSION_RULE, SUBMISSION_RULE


def tool(name, args):
    return {"role":"assistant","content":"Use the public task.", "tool_calls":[{"type":"function",
            "function":{"name":name, "arguments":json.dumps(args)}}]}


class Script:
    flash = pro = "deepseek-flash"
    calls = 0

    def begin_round(self, folder):
        self.folder = folder

    def complete(self, role, messages):
        assert role == "anchors"
        return json.dumps({a:{"step":i, "event":"private_event"} for i,a in enumerate("hjk", 2)})

    def action(self, history, tools):
        require_submission_rule(history)
        assert sum(q["role"] == "user" for q in history) == 1
        assert not any(x in json.dumps(history) for x in ("private_event", "secret_solution", "hidden_test"))
        Script.calls += 1
        turns = sum(x["role"] == "assistant" for x in history)
        if turns < 3:
            return tool("execute_bash", {"command":"pwd"})
        if turns == 3 and self.folder.name == "auto" and self.folder.parent.name == "1":
            return tool("execute_bash", {"command":"solve"})
        return tool("finish", {})

    def diagnose(self, payload):
        step = 4 if payload["previous_diagnosis"] else 3
        return json.dumps(dict(error_step=step, error_reason="private_event", error_analysis="error",
                               suggested_action="check"))

    def correct(self, payload, tools):
        return tool("execute_bash", {"command":"solve" if self.folder.name == "fix2" else "pwd"})

    def audit(self, payload):
        return "<REASONING>Public change</REASONING>\n<VERDICT>Natural Continuation</VERDICT>"


class FixtureBox:
    initial_tree = "a"*40

    def __init__(self):
        self.replay_resources = {
            "isolation_profile":replay_state.ISOLATION_PROFILE,
            "sources":{n:replay_state.sha(replay_state.SOURCES[n]) for n in replay_state.program_names(1, None)}}
        self.fixed = False

    def call(self, op, **kw):
        if op == "tool" and kw["args"]["command"] == "solve":
            self.fixed = True
        return dict(tree="b"*40 if self.fixed else self.initial_tree, patch="yes" if self.fixed else "",
                    content="ok", rc=0)


class StudyTests(unittest.TestCase):
    def test_positions(self):
        marks = {a:dict(step=i) for a,i in zip("hjk",(3,8,15))}
        r = design.starts(marks,"test",1214,5)
        self.assertEqual(r, design.starts(marks,"test",1214,5))
        self.assertEqual(r["fixed"], [10]*3)
        self.assertEqual(r["hjk"], [3,8,15])
        self.assertEqual(r["j_only"], [8]*3)
        self.assertTrue(all(1 < x < 15 for x in r["random"]))
        self.assertEqual(len(set(r["random"])),3)
        short = design.starts({a:dict(step=2)for a in "hjk"},"short",4,5)
        self.assertEqual(short["random"],[2]*3)
        self.assertEqual(short["fixed"],[2]*3)

    def test_stratified(self):
        rows = [dict(id=str(i),language=str(i%3)) for i in range(30)]
        sample = design.stratified(rows,9,111)
        self.assertEqual(sample,design.stratified(rows[::-1],9,111))
        self.assertEqual([sum(int(x)%3==j for x in sample) for j in range(3)], [3,3,3])
        self.assertEqual(len(design.stratified(rows,200,9)),30)

    def test_never_repair_unsubmitted(self):
        class Stop:
            def rollout(self, *args):
                return dict(phase="auto",stop="format_limit",passed=None,state="format_limit")
        b = design.execute(Stop(),Path("x"),{},"hjk",2)
        self.assertFalse(b["success"])
        self.assertFalse(b["rounds"])
        self.assertIsNone(design.matched(Stop(),Path("x"),{},b))
        self.assertFalse(design.success(dict(stop="step_limit",passed=True)))

    def test_bad_pair_and_changed_input(self):
        first = dict(phase="auto",stop="finish",passed=False,trace_sha="a")
        with self.assertRaisesRegex(ValueError,"Unpaired"):
            design.matched(None,Path("x"),{},dict(first=first,rounds=[dict(source_sha="wrong")]))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"f.json"
            inputs.freeze(p, {"a":1})
            with self.assertRaises(ValueError):
                inputs.freeze(p, {"a":2})
            with self.assertRaises(ValueError):
                inputs.find_base(Path(tmp),"missing")

    def test_compressed_input(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root)/"one.tar.xz"
            with tarfile.open(dest,"w:xz") as f:
                data = b'{"id":"base"}'
                item = tarfile.TarInfo("run/cases/one/base.json")
                item.size = len(data)
                f.addfile(item, io.BytesIO(data))
            self.assertEqual(inputs.read_base(inputs.find_base(Path(root),"one"),"one"), {"id":"base"})
            with self.assertRaises(ValueError):
                inputs.read_base(dest,"other")

    def test_failed_t1_paired_only_and_distinct(self):
        class Stop:
            def repair(self, folder, source, previous):
                return dict(phase=folder.name, state="no_admissible_step", stop=None,
                            passed=None, source_sha=source["trace_sha"])
        base = dict(trace_sha="base", stop="finish", passed=False)
        fail = dict(phase="auto", stop="finish", passed=False, trace_sha="new")
        main = dict(first=fail, rounds=[dict(phase="fix1", source_sha="new",
                                            passed=True, stop="finish")],success=True)
        pair = design.matched(Stop(), Path("x"), base, main)
        self.assertFalse(pair["old"]["success"])
        self.assertTrue(pair["new"]["success"])
        self.assertEqual(pair["new"]["rounds"][0]["source_sha"],"new")
        self.assertEqual(pair["old"]["rounds"][0]["source_sha"],"base")

    def test_comparison(self):
        a = {"n1":[1,1,0],"n2":[0,0,0]}
        b = {"n1":[1,0,1],"n2":[1,0,0]}
        stats = report.compare(a,b,1)
        self.assertEqual(stats["second_only_ids"],["n2"])
        self.assertEqual(stats["second_minus_first_branch_rate"],0.166667)
        self.assertIsNone(report.compare({},{},1)["mcnemar_exact_p"])

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            out = Path(tmp)
            case = out/"cases/one"
            t = Task("one","example/repo","1"*40,"Public issue",[],"secret_solution","hidden_test",{},{},"identity")
            stack.enter_context(patch.object(engine, "PaperModels", Script))
            stack.enter_context(patch.object(engine.paper,"actor",side_effect=lambda *a,**k:contextlib.nullcontext(FixtureBox())))
            stack.enter_context(patch.object(engine.paper,"grade",side_effect=lambda t,p,*a,**kw:{"passed":p=="yes"}))

            def proof(task, factory, before, after, proposal, n, slot, folder, status):
                return dict(rule=engine.paper.RULE, ok=True, proposal_sha256=study.digest(proposal),
                            step=n, file_count=0, function_count=0, attempt=slot, tool_status=status,
                            before_tree=before["tree"], after_tree=after["tree"])
            stack.enter_context(patch.object(engine.paper,"measured_scope",side_effect=proof))
            stack.enter_context(patch.object(inputs,"restore",return_value=t))
            stack.enter_context(patch("worker_mounts.package_paths", return_value=()))
            stack.enter_context(patch.dict(os.environ,TRAJFIX_TEACHER_API_KEY="offline",TRAJFIX_TEACHER_BASE_URL="offline"))
            cfg = dict(seed=123,subset_size=1,fixed_gap=5)
            manifest = {"tasks":[dict(id="one",language="go",base_sha=None)]}
            cfg["manifest"] = study.digest(manifest)
            save(out/"inputs.json",manifest)
            save(out/"protocol.json",cfg)
            from argparse import Namespace
            args = Namespace(workers=1,experiments=[1,2,3])
            with contextlib.redirect_stdout(io.StringIO()):
                study.run(out,manifest,cfg,args)
                before = Script.calls
                study.run(out,manifest,cfg,args)
            self.assertEqual(before, Script.calls)
            result = read(out/"report/summary.json")
            main = result["experiments"]["1"]
            self.assertEqual(main["trajfix"]["fix2_passed"],3)
            self.assertEqual(main["hjk"]["auto_passed"],1)
            self.assertEqual(main["resample"]["successes"],1)
            self.assertEqual(len(result["experiments"]["2"]),7)
            self.assertEqual(result["comparisons"]["3:conditional_T0->T1"]["eligible_T1"],2)
            self.assertEqual(result["experiments"]["3"]["auto_only"]["successes"],1)
            self.assertEqual(len(list(case.glob("*/*/result.json"))),26)
            with (out/"report/pairs.csv").open(encoding="utf-8-sig") as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs),2)
            orig = read(case/"base/trajectory.json")
            orig["header"][1]["content"] = orig["header"][1]["content"].replace(SUBMISSION_RULE, LEGACY_SUBMISSION_RULE)
            migrated = engine.validate(t,orig)
            self.assertIn(LEGACY_SUBMISSION_RULE,orig["header"][1]["content"])
            self.assertIn(SUBMISSION_RULE,migrated["header"][1]["content"])
            p = case/"paired_old/2/result.json"
            bad = read(p)
            bad["t1_sha"] = "broken"
            save(p,bad)
            with self.assertRaisesRegex(ValueError,"Unmatched"):
                report.generate(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
