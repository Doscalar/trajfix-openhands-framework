"""Unpaid offline regression tests. No real repository, API, model, or GPU required."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import plan
import cohort
import runner
import contexts
import analysis
import student
from task import digest, read, save, SUBMISSION_RULE
from inputs import freeze


class Script:
    """Writes the same unprivileged public receipts as the project engine."""
    def __init__(self,case):
        self.case = case
        self.actions = 0

    def record(self,d,source,passes,step=None,stop="finish"):
        self.actions += 1
        label = d.name
        p = "diff-"+str(d.relative_to(self.case))
        patch_hash = hashlib.sha256(p.encode()).hexdigest()
        state = ("recovered" if step else "passed") if passes else "failed"
        score = dict(task=self.case.name,task_digest="task",passed=passes,checkout_valid=True,
                     patch_sha256=patch_hash,fail_to_pass={"f":passes},pass_to_pass={"p":True})
        start = dict(role="assistant",content="",tool_calls=[dict(id="c",type="function",
                     function={"name":"execute_bash","arguments":"{}"})])
        finish = dict(role="assistant",content="",tool_calls=[dict(id="d",type="function",
                      function={"name":"finish","arguments":"{}"})])
        trace=dict(header=[dict(role="system",content="system"),dict(role="user",content=SUBMISSION_RULE)],
                   steps=[dict(action=start,observation=dict(role="tool",content="ok",tool_call_id="c"),tree="initial"),
                          dict(action=finish,observation=None,tree="initial")],
                   tools=[{"function":{"name":n}} for n in ("execute_bash","finish")],stop=stop,score=score,patch=p)
        save(d/"trajectory.json",trace)
        save(d/"official/outcome.json",score)
        (d/"candidate.patch").write_text(p)
        save(d/"private/requests/example.json",dict(model="1214",requested="1214",
             usage={"prompt_tokens":4,"completion_tokens":6,"total_tokens":10}))
        if step:
            save(d/"round.json",dict(accepted=start,audit=[dict(verdict="NATURAL")],
                 correction_scope=dict(ok=True,file_count=0,function_count=0,tool_status=dict(tool_error=False),
                                       proposal_sha256=digest(start))))
        return dict(phase=label,trace=str((d/"trajectory.json").relative_to(self.case)),steps=2,state=state,
                 stop=stop,passed=passes,source_sha=source["trace_sha"] if source else None,
                 fail_to_pass=[int(passes),1],pass_to_pass=[1,1],patch_sha=patch_hash,
                 trace_sha=cohort.sha((d/"trajectory.json").read_bytes()),error_step=step)

    def rollout(self,d,source,start):
        return self.record(d,source,d.parent.name in ("resample1","h1"))

    def repair(self,d,source,previous):
        return self.record(d,source,d.name=="fix2",1)


class Suite(unittest.TestCase):
    def test_selection(self):
        rows, extra=cohort.roster()
        self.assertEqual(len(rows),4000)
        self.assertEqual(len(extra),15738)
        self.assertEqual(len({r["github_id"]for r in rows}),1594)
        self.assertTrue(all(cohort.identity(row) for row in rows[::50]))

    def test_threshold_and_cost(self):
        self.assertEqual(plan.branches("amb",3),["h1","h2","h3"])
        self.assertEqual(plan.branches("amb",4),["h1","j1","k1"])
        with self.assertRaises(ValueError):
            plan.route(1)
        self.assertEqual(set(plan.branches("hhh")+plan.branches("hjk")),set(plan.SLOTS))
        for k in (3,4):
            p=plan.positions({a:{"step":k}for a in "hjk"},"n")
            self.assertTrue(all(v>=2 for v in p.values()))
            self.assertTrue(all(p[j]==k for j in plan.SLOTS))
        g=runner.Guard(dict(requested="a",expected="1214"),cap=50000)
        g.before([],[])
        g.after(dict(requested="a",model="1214",usage={"total_tokens":20000}))
        with self.assertRaises(runner.Exhausted):
            g.before([],[])
        with self.assertRaises(RuntimeError):
            g.validate(dict(requested="a",model="1017"))

    def test_offline_arms(self):
        p={"a":{"h1":2},"b":{"h1":3},"c":{"h1":4},"d":{"h1":10}}
        sets=dict(plan.offline(p))
        self.assertEqual(sets["reverse"]["a"],sets["threshold_3"]["c"])
        self.assertEqual(sets["threshold_3"]["b"],plan.branches("hhh"))
        for key,t in sets.items():
            if key.startswith("shuffle_"):
                self.assertEqual(sum(v==plan.branches("hhh")for v in t.values()),2)
        for label,patterns in plan.combinations():
            self.assertTrue(all(len(p)==len(set(p))==len(label) for p in patterns))

    def test_freeze(self):
        pool=[dict(id=str(n),cohort="add_2600" if n%5 else "retained_400",language="go",source="rebench")
              for n in range(400)]
        self.assertEqual(plan.select(pool),plan.select(pool[::-1]))
        self.assertEqual(len(plan.select(pool)),240)
        self.assertTrue(all(int(x)%5 for x in plan.select(pool)))
        with tempfile.TemporaryDirectory()as td:
            f=Path(td)/"identity.json"
            freeze(f,{"k":1})
            with self.assertRaises(ValueError):
                freeze(f,{"k":2})

    def test_repeat_matching(self):
        pairs=[dict(route=m,id=m+str(i),slot=k) for m in ("hhh","hjk")for i in range(85)
               for k in plan.branches(m)]
        picked=plan.repeat_sample(pairs)
        self.assertEqual(len({p["id"]for p in picked}),120)
        self.assertEqual(sum(p["slot"]=="j1" for p in picked),20)
        self.assertEqual(picked,plan.repeat_sample(list(reversed(pairs))))

    def test_context(self):
        def history(tag):
            return {"steps":[{"tree":"before","action":{"tool_calls":[{"function":tag}]}},{"tree":"after"}]}
        self.assertIsNone(contexts.candidate(history("a"),history("a"),2))
        self.assertEqual(contexts.candidate(history("a"),history("b"),2),1)
        self.assertIsNone(contexts.candidate(history("a"),history("b"),1))

    def test_unsubmitted(self):
        with tempfile.TemporaryDirectory()as td:
            case=Path(td)
            e=Script(case)
            for stop in ("format_limit","step_limit"):
                q=runner.branch(e,case/stop,dict(trace_sha="in"),"extend",
                                first=dict(stop=stop,passed=False,phase="auto",trace_sha="a",state=stop))
                self.assertFalse(q["rounds"])
                self.assertFalse(q["success"])
            self.assertEqual(e.actions,0)

    def test_training(self):
        self.assertEqual(sum(student.allocation([5,6,2],9)),9)
        with self.assertRaises(ValueError):
            student.allocation([9,1],1)
        pool={m:[[str(i),"s","Recovered",i%2==1]for i in range(220)]for m in student.ARMS}
        groups=student.selections([["direct"+str(i),"base","Solved",False]for i in range(2150)],pool,
                                  {str(i):("a","go")for i in range(220)})
        self.assertEqual(len(groups["12A"]),2150)
        self.assertEqual([a[0] for a in groups["12C"]],[a[0] for a in groups["12F"]])
        self.assertEqual(len(groups["12E3"]),2100)
        self.assertEqual(sum(x[3] for x in groups["12E3"]),50)
        self.assertEqual(len(groups["11G"]),len(groups["11H"]))

    def test_budget_stops_and_restarts(self):
        from contextlib import contextmanager
        active=[]
        @contextmanager
        def guard(g):
            active.append(g)
            try:
                yield
            finally:
                active.pop()
        class Metered(Script):
            def record(self,*args,**kw):
                if active:
                    g=active[-1]
                    if g.spent+10>g.cap:
                        raise runner.Exhausted()
                    g.spent+=10
                return super().record(*args,**kw)
        with tempfile.TemporaryDirectory()as td, patch.object(runner,"governed",guard):
            case=Path(td)
            e=Metered(case)
            b=e.record(case/"base",None,False)
            pos=plan.positions({a:{"step":i}for i,a in enumerate("hjk",2)},"n")
            for m in plan.BUDGET_ARMS:
                for _ in range(2):
                    runner.capped(e,case,b,m,pos,{"budget":40,"model":{}},100)
                entry=read(case/"budget"/m/"100/outcome.json")
                self.assertEqual(entry["spent"],40)
                self.assertGreater(entry["completed"],0)
                self.assertEqual(runner.usage(case/"budget"/m/"100")["tokens"],40)
            self.assertEqual(e.actions,21)

    def test_context_matching_rejects_temporary_state_drift(self):
        import types
        with tempfile.TemporaryDirectory()as tmp:
            case=Path(tmp)
            save(case/"initial.json",{})
            save(case/"pairs/h1/fix1/round.json",dict(accepted={"id":1},diagnosis={"error_step":2},
                    correction_scope={"before_tree":"a","after_tree":"b"}))
            save(case/"trials/h1/result.json",{"first":{}})
            snapshots=[dict(before=dict(tree="a",tmp=t),after=dict(tree="b")) for t in ("aa","bb")]
            with patch.object(contexts,"probe",side_effect=snapshots), patch.object(contexts,"candidate",return_value=1):
                self.assertIsNone(contexts.choose(types.SimpleNamespace(trace=lambda x:x),case,[dict(id="xyz",slot="h1")]))
    def test_scripted_roundtrip(self):
        with tempfile.TemporaryDirectory()as td:
            out=Path(td)
            items=[]
            for n,h in [("example__x-1",3),("example__x-2",4)]:
                c=out/"cases"/n
                item=dict(id=n,cohort="add_2600",source="rebench",language="go",seen_repo=False,task_sha="task")
                items.append(item)
                save(c/"control.json",item)
                e=Script(c)
                base=e.record(c/"base",None,False)
                save(c/"initial.json",base)
                pos=plan.positions({a:{"step":h+j}for j,a in enumerate("hjk")},n)
                save(c/"positions.json",pos)
                for k in (*plan.branches("resample"),*plan.branches("trajfix"),*plan.SLOTS):
                    runner.trial(e,c,base,k,pos)
                before=e.actions
                runner.trial(e,c,base,"h1",pos)
                self.assertEqual(before,e.actions)
                for stage in (2,3,4):
                    runner.trials(e,c,base,stage,{},item)
                for i in range(5):
                    save(c/f"done{i}.json",{})
                for slot in plan.branches("amb",h)[1:]:
                    self.assertTrue((c/"pairs"/slot/"result.json").is_file())
                self.assertFalse((c/"pairs/h1/result.json").exists())
                self.assertEqual(runner.load(c,"resample2")["first"],runner.load(c,"restart_fix2")["first"])
                record=student.project(n,read(c/"base/trajectory.json"),"base","Unrepaired","h3")
                self.assertNotIn("score",record)
                self.assertEqual(record["messages"][-1]["tool_calls"][0]["function"]["name"],"finish")
            save(out/"accepted.json",items)
            save(out/"stage0.json",{"tasks":[m["id"]for m in items]})
            save(out/"cohort.json",{"failed":[m["id"]for m in items]})
            save(out/"protocol.json",dict(accepted=digest(items),model=dict(requested="1214",expected="1214")))
            repeat=dict(id=n,slot="j1",route="hjk")
            save(out/"repeats.json",[repeat])
            runner.trials(e,c,base,6,{},item,repeat=repeat)
            save(c/"done6.json",{})
            analysis.generate(out)
            stats=read(out/"report/summary.json")
            self.assertEqual(stats["paired"],{"both":4})
            with (out/"report/repeats.csv").open(encoding="utf-8-sig")as f:
                self.assertEqual(len(list(csv.DictReader(f))),2)
            with patch("study4000.members",return_value=items):
                student.export(out)
            counts=read(out/"export/summary.json")["counts"]
            self.assertGreater(counts["Recovered"],0)
            self.assertEqual(counts["Recovered"],counts["Unrepaired"])
            groups=read(out/"export/selections.json")["groups"]
            self.assertEqual(len(groups["11G"]),6)
            self.assertEqual([r[:2]for r in groups["11G"]],[r[:2]for r in groups["11H"]])
            with (out/"report/tasks.csv").open(encoding="utf-8-sig")as f:
                self.assertEqual([x["route"]for x in csv.DictReader(f)],["hhh","hjk"])
            (c/"trials/h1/auto/candidate.patch").write_text("changed")
            with self.assertRaises(ValueError):
                analysis.generate(out)


if __name__=="__main__":
    unittest.main()
