"""Five-branch E1, including migration from frozen E0. No model, image or network."""
import copy
import csv
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import plan
import runner
import study4000 as study
import analysis
import cohort
from inputs import freeze
from task import digest, read, save
from test_amb import Script


class Blocked(RuntimeError):
    def __init__(self, detail):
        self.detail = detail


class Draws(Script):
    def __init__(self, case):
        super().__init__(case)
        self.task = SimpleNamespace(identity="task")
        self.history = []
        self.block = None
        self.winners = set()

    def record(self, d, source, passes, step=None, stop="finish"):
        receipt = super().record(d, source, passes, step, stop)
        # Enough consecutive tool steps for fix1..fix4 and both fork positions.
        path = d/"trajectory.json"
        tr = read(path)
        start, end = tr["steps"]
        tr["steps"] = [copy.deepcopy(start) for _ in range(6)] + [end]
        for i, row in enumerate(tr["steps"][:-1],1):
            row["action"]["tool_calls"][0]["id"] = str(i)
            row["observation"]["tool_call_id"] = str(i)
        if step:
            proof = read(d/"round.json")
            proof["accepted"] = tr["steps"][step-1]["action"]
            proof["correction_scope"]["proposal_sha256"] = digest(proof["accepted"])
            save(d/"round.json",proof)
        if d.name == "base" and not passes:
            tr["score"].update(fail_to_pass={"f":True},pass_to_pass={"p":False})
            save(d/"official/outcome.json",tr["score"])
            receipt.update(fail_to_pass=[1,1],pass_to_pass=[0,1])
        save(path,tr)
        return dict(receipt, steps=len(tr["steps"]),trace_sha=cohort.sha(path.read_bytes()))

    def initial(self):
        raise AssertionError("E1 must not sample a fresh base")

    def trace(self, phase):
        return read(self.case/phase["trace"])

    def rollout(self, folder, source, start):
        self.assert_source(source)
        slot = folder.parent.name
        if slot == self.block:
            raise Blocked({"reason": "worktree_not_restored_at_branch"})
        self.history.append((slot, start))
        return self.record(folder, source, (slot, "auto") in self.winners)

    @staticmethod
    def assert_source(source):
        assert source["phase"] == "base"

    def repair(self, folder, source, previous):
        slot, phase = folder.parent.name, folder.name
        i = int(phase[-1])
        assert previous == (source if i > 1 else None)
        if i == 1:
            assert source["phase"] == ("base" if slot == plan.DIRECT else "auto")
        else:
            assert source["phase"] == "fix"+str(i-1)
        self.history.append((slot, phase))
        return self.record(folder, source, (slot, phase) in self.winners, i)


def locate_fixture(h, j, k):
    def locate(task, trace, folder):
        points = {name: {"step": step} for name,step in zip("hjk",(h,j,k))} if h else {}
        freeze(folder/"anchors.json", points)
        return points
    return locate


class Five(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.case = self.out/"cases"/"demo__demo-7"
        self.engine = Draws(self.case)
        self.base = self.engine.record(self.case/"base", None, False)
        self.item = dict(id=self.case.name, cohort="add_2600", source="rebench", language="go",
                         task_sha="task", seen_repo=False)
        save(self.case/"control.json",self.item)
        save(self.case/"initial.json",self.base)
        save(self.case/"done0.json",dict(id=self.case.name,stage=0))
        save(self.out/"accepted.json",[self.item])
        save(self.out/"stage0.json",dict(tasks=[self.case.name]))
        save(self.out/"cohort.json",dict(failed=[self.case.name],subset=[self.case.name]))
        self.modules = dict(engine=SimpleNamespace(Engine=lambda task, case:self.engine,
                                                   locate=locate_fixture(2,4,5)),
                            cli=SimpleNamespace(protocol=lambda:{"pipeline_sha256":"same"}),
                            paper_repair=SimpleNamespace(PrefixMismatch=Blocked),
                            worker_mounts=SimpleNamespace(package_paths=lambda _:None))

    def collect(self, h=2, j=4, k=5):
        self.modules["engine"].locate = locate_fixture(h,j,k)
        with patch.dict(sys.modules,self.modules):
            runner.trials(self.engine,self.case,self.base,1,{},self.item)

    def test_exactly_four_plus_four_times_three(self):
        self.collect()
        self.assertEqual(len(self.engine.history),16)
        self.assertEqual({p.name for p in (self.case/"trials").iterdir()},
                         {"trajfix1","h1","h2","j1","j2"})
        self.assertEqual([k for _,k in self.engine.history[:4]],["fix1","fix2","fix3","fix4"])
        for slot,start in (("h1",2),("h2",2),("j1",4),("j2",4)):
            self.assertEqual([x for s,x in self.engine.history if s==slot],[start,"fix1","fix2"])
        self.collect()
        self.assertEqual(len(self.engine.history),16)

    def test_late_h_overlap_no_cross_branch_stop(self):
        self.engine.winners = {("trajfix1","fix1"),("h1","auto"),("j1","fix1")}
        self.collect(4,4,4)
        self.assertEqual(len(self.engine.history),10)
        self.assertEqual([s for s,i in self.engine.history if i==4],["h1","h2","j1","j2"])
        self.assertEqual(runner.load(self.case,"j1")["winner"],"fix1")
        self.assertEqual(len(runner.load(self.case,"j2")["rounds"]),2)
        self.assertFalse((self.case/"trials"/"h1"/"fix1").exists())

    def test_missing_anchors_keep_direct_control(self):
        self.collect(None,None,None)
        self.assertEqual(len(self.engine.history),4)
        for slot in plan.SLOTS:
            self.assertEqual(runner.load(self.case,slot)["status"],"no_anchor")

    def test_recover_one_blocked_slot(self):
        self.engine.block = "h1"
        with self.assertRaises(Blocked):
            self.collect()
        self.assertTrue((self.case/"trials/j2/result.json").exists())
        self.assertEqual(len(self.engine.history),13)
        self.engine.block = None
        self.collect()
        self.assertEqual(len(self.engine.history),16)

    def test_partial_fix3_continues_without_redrawing(self):
        repair = self.engine.repair
        def interrupted(d, source, previous):
            if d.name == "fix3":
                raise Blocked({"reason": "prefix"})
            return repair(d, source, previous)
        with patch.object(self.engine, "repair", side_effect=interrupted):
            with self.assertRaises(Blocked):
                self.collect()
        self.assertEqual(len(self.engine.history),14)
        self.collect()
        self.assertEqual(self.engine.history[-2:],[("trajfix1","fix3"),("trajfix1","fix4")])
        self.assertEqual(len(self.engine.history),16)

    def test_e1_requires_completed_t0_and_bound_counts(self):
        from five_report import verify_inputs
        data=[self.item]
        cfg=dict(e1=plan.E1,accepted=digest(data),model=dict(requested="1214",expected="1214"))
        verify_inputs(self.out,data,cfg)
        save(self.case/"initial.json",dict(self.base,pass_to_pass=[1,1]))
        with self.assertRaisesRegex(ValueError,"test totals"):
            verify_inputs(self.out,data,cfg)
        save(self.out/"stage0.json",dict(tasks=[]))
        with self.assertRaisesRegex(ValueError,"incomplete"):
            study.require_completed_e0(self.out,data)
        self.assertFalse(self.engine.history)

    def test_e1_command_is_safe_on_missing_cohort(self):
        import io
        with patch.object(study, "ROOT", self.out), patch.object(study,"run") as paid, \
                patch.object(sys,"argv",["study4000.py","e1","--run","missing"]), \
                patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                study.main()
            paid.assert_not_called()
            self.assertFalse((self.out/"results").exists())

    def test_reject_success_and_non_submission(self):
        for changes in ({"passed": True}, {"stop": "format_limit"}, {"stop": "step_limit"}):
            with self.assertRaises(ValueError):
                runner.trials(self.engine, self.case, dict(self.base, **changes), 1, {}, self.item)
        self.assertFalse(self.engine.history)

    def test_protocol_upgrade_preserves_inputs_and_rejects_mixing(self):
        old_code = {"experiments/amb4000/runner.py":"old","locked.py":"a"}
        cfg = dict(code={**old_code,"experiments/amb4000/runner.py":"v2"},
                   accepted="abc",model="1214",experiments=[0,1],e1=plan.E1)
        old = dict(code=old_code,accepted="abc",model="1214",threshold=3,
                   experiments=[0,1,2,3,4,5,6,7,8,11,12],sample=240,repeats=5,context_pairs=60)
        save(self.out/"protocol.json",old)
        with patch.object(study,"E0_RELEASES",{digest(old_code)}):
            with self.assertRaises(ValueError):
                study.bind_protocol(self.out,dict(cfg,code={**cfg["code"],"locked.py":"changed"}))
            for changed in (dict(model="drift"),dict(accepted="changed")):
                with self.assertRaises(ValueError):
                    study.bind_protocol(self.out,dict(cfg,**changed))
            previous = self.case/"trials/trajfix1/branch.json"
            save(previous,{"rounds":2})
            with self.assertRaises(ValueError):
                study.bind_protocol(self.out,cfg)
            self.assertEqual(read(previous),{"rounds":2})
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                save(root/"protocol.json",old)
                study.bind_protocol(root,cfg)
                study.bind_protocol(root,cfg)
                self.assertEqual(read(root/"protocol.json"),old)
                self.assertEqual(read(root/"protocol.e1.json"),cfg)

    def test_e1_only_resume_and_report(self):
        # A regression-only T0 must enter all five branches.
        self.engine.winners={("trajfix1","fix4"),("h1","auto")}
        with patch.dict(sys.modules,self.modules),patch.dict(os.environ,dict(
                TRAJFIX_TEACHER_MODEL="1214",AMB_RESPONSE_MODEL="1214",
                TRAJFIX_TEACHER_API_KEY="offline",TRAJFIX_TEACHER_BASE_URL="offline")), \
             patch.object(study,"members",return_value=[self.item]), \
             patch.object(study,"case_input",return_value=(self.case,{})), \
             patch.object(cohort,"open_task",return_value=nullcontext(None)), \
             patch.object(runner,"governed",return_value=nullcontext(None)), \
             patch("socket.socket.connect",side_effect=AssertionError("Network activity")):
            args=SimpleNamespace(command="e1",through=1,workers=1)
            with self.assertRaisesRegex(ValueError,"Missing E0 protocol"):
                study.run(self.out,args)
            study.lock_protocol(self.out,[self.item])
            study.run(self.out,args)
            before=self.engine.actions
            study.run(self.out,args)
            self.assertEqual(before,self.engine.actions)
            analysis.generate(self.out)
        rp=self.out/"report"
        def rows(file):
            with (rp/file).open(encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))
        self.assertEqual(len(rows("branches.csv")),5)
        self.assertEqual(len(rows("phases.csv")),14)
        self.assertEqual(rows("tasks.csv")[0]["kind"],"regression")
        self.assertEqual(rows("tasks.csv")[0]["k"],"5")
        self.assertEqual(rows("summary.csv")[0]["fix4_wins"],"1")
        self.assertEqual(read(rp/"summary.json")["complete_case_usage"]["tokens"],140)
        self.assertFalse((self.out/"stage2.json").exists())
        with self.assertRaises(ValueError):
            study.require_legacy_e1(self.out)
        (self.case/"trials/trajfix1/fix4/candidate.patch").write_text("tampered")
        with self.assertRaises(ValueError):
            analysis.generate(self.out)


if __name__=="__main__":
    unittest.main()
