"""E5 regression tests with local synthetic receipts. Only Python's standard library is needed."""
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import legacy_plan as plan
import analysis
import offline_budget as ob
import runner
import study4000
from task import digest, read, save
from test_amb import Script


def event(name, tokens, passed=False, submitted=True):
    return ob.Event(name,"phase",tokens,tokens*10,submitted,passed)


def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


class OfflineBudget(unittest.TestCase):
    def test_exact_boundary_and_no_skip(self):
        sched = (event("locator",3,submitted=False),
                 [[event("a",2),event("a",5,True)], [event("b",9)], [event("c",1,True)]])
        for axis, multiplier in (("tokens",1),("fee",10)):
            for limit,expected in ((2,0),(9,0),(10,1),(11,1),(19,1),(20,2)):
                res=ob.truncate(sched,(0,1,2),axis,multiplier*limit)
                self.assertEqual(res["wins"],expected)
                self.assertLessEqual(res["tokens"],limit)
        self.assertEqual(ob.truncate(sched,(0,1,2),"tokens",9)["tokens"],5)
        self.assertEqual(ob.truncate(sched,(0,1,2),"tokens",11)["first_excluded"],"b/phase")

    def test_nonfinish_consumes_tokens_but_not_submissions(self):
        sched=(None,[[event("a",5,True,False)],[event("b",1,True)],[event("c",1,True)]])
        self.assertEqual(ob.truncate(sched,(0,1,2),"tokens",5)["solved"],0)
        a=ob.truncate(sched,(0,1,2),"submissions",1)
        self.assertEqual((a["wins"],a["submissions"],a["tokens"]),(1,1,6))
        sched=(None,[[event("a",1),event("a",1),event("a",1,True)],[event("b",1,True)],[]])
        b=ob.truncate(sched,(0,1,2),"per_branch",2)
        self.assertEqual((b["wins"],b["submissions"],b["cut"]),(1,3,1))

    def test_all_orders_and_unused_budget(self):
        sched=(None,[[event("a",10,True)],[event("b",10)],[event("c",10)]])
        results=[ob.truncate(sched,o,"tokens",10)for o in ob.ORDERS]
        self.assertEqual(len(results),6)
        self.assertEqual(sum(x["solved"] for x in results),2)
        full=ob.truncate(sched,(0,1,2),"tokens",10**9)
        self.assertEqual((full["tokens"],full["wins"],full["submissions"],full["cut"]),(30,1,3,0))

    def test_cache_rates_and_conservation(self):
        base=dict(total_tokens=110,prompt_tokens=100,completion_tokens=10)
        for recorded in ({"prompt_cache_hit_tokens":40},{"prompt_tokens_details":{"cached_tokens":40}},
                         {"prompt_cache_miss_tokens":60}):
            self.assertEqual(ob.charge({**base,**recorded},ob.DEFAULT_PRICES),(1008000,0))
        self.assertEqual(ob.charge(base,ob.DEFAULT_PRICES),(1400000,1))
        with self.assertRaises(ValueError):
            ob.charge({**base,"prompt_cache_hit_tokens":120},ob.DEFAULT_PRICES)
        with self.assertRaises(ValueError):
            ob.charge({**base,"total_tokens":100},ob.DEFAULT_PRICES)
        with self.assertRaises(ValueError):
            ob.prices(["-1","1","1"])

    def test_does_not_enter_paid_runner(self):
        with self.assertRaisesRegex(ValueError,"offline"):
            runner.trials(None,None,None,5,{},None)
        self.assertFalse(hasattr(runner,"capped"))

    def test_new_e1_slots_and_legacy_e6_repeats(self):
        with tempfile.TemporaryDirectory() as td:
            case=Path(td)
            e=SimpleNamespace(task="test",trace=lambda _: {})
            anchors={k:dict(step=i)for i,k in enumerate("hjk",4)}
            with patch.dict(sys.modules,{"engine":SimpleNamespace(locate=lambda *a: anchors),
                    "paper_repair":SimpleNamespace(PrefixMismatch=RuntimeError)}), \
                    patch.object(runner,"trial") as mock:
                runner.trials(e,case,dict(stop="finish",passed=False),1,{},dict(id="ab"))
                self.assertEqual([a.args[3] for a in mock.call_args_list],
                    ["trajfix1","h1","h2","j1","j2"])
            with patch.object(runner,"branch") as mock, patch.object(runner,"load",return_value={
                    "first":{"passed":False,"stop":"finish"}}):
                runner.trials(e,case,{},6,{},dict(id="ab"),repeat=dict(slot="h1"))
                self.assertEqual(mock.call_count,8)

    def test_development_only_and_prior_calibration(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            items={n:dict(cohort="retained_400" if n!="new" else "add_2600") for n in ("d1","d2","new")}
            cases={n:{"trajfix":(None,[[event(n,b)]]*3)}for n,b in zip(items,(10,20,9999))}
            cal=ob.calibration(out,cases,items)
            self.assertEqual((cal["tokens"],cal["units"]),(45,450))
            with self.assertRaises(ValueError):
                ob.calibration(out,cases,items,token_base=11)
            old=out/"old"
            save(old/"calibration.json",dict(budget=900))
            self.assertEqual(ob.calibration(old,cases,items)["tokens"],900)

    def test_protocol_migration_preserves_other_locks(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            old={"code":{"experiments/amb4000/runner.py":"old","frozen":"still"},"teacher":"1214"}
            new={"code":{**old["code"],"experiments/amb4000/runner.py":"new"},"teacher":"1214"}
            save(out/"protocol.json",old)
            with self.assertRaises(ValueError):
                study4000.bind_protocol(out,new)
            # Only the exact allowlisted earlier release is eligible.
            with patch.object(study4000,"digest",return_value="348a8418399d870e6c2a1d88f2d05dc617d53950f318241121e5fb0b8d4f1119"):
                study4000.bind_protocol(out,new)
                with self.assertRaises(ValueError):
                    study4000.bind_protocol(out,dict(new,teacher="other"))
                with self.assertRaises(ValueError):
                    study4000.bind_protocol(out,dict(new,code={**new["code"],"frozen":"drift"}))
            self.assertEqual(read(out/"protocol.json"),old)
            self.assertEqual(read(out/"protocol.offline5.json"),new)

    def test_offline_command_without_key_or_engine(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            out=root/"results/amb4000/fixture"
            n="project__example-8"
            c=out/"cases"/n
            item=dict(id=n,cohort="add_2600",source="rebench",language="go",seen_repo=False,task_sha="task")
            save(c/"control.json",item)
            save(out/"protocol.json",dict(accepted=digest([item]),model=dict(requested="1214",expected="1214")))
            save(out/"accepted.json",[item])
            save(out/"cohort.json",{"failed":[n],"subset":[]})
            e=Script(c)
            base=e.record(c/"base",None,False)
            save(c/"initial.json",base)
            pos=plan.positions({a:{"step":k} for k,a in enumerate("hjk",3)},n)
            save(c/"positions.json",pos)
            save(c/"locator/private/requests/anchors.json",read(c/"base/private/requests/example.json"))
            for slot in (*plan.branches("resample"),*plan.branches("trajfix"),*plan.SLOTS):
                runner.legacy_trial(e,c,base,slot,pos)
            runner.trials(e,c,base,2,{},item)
            for s in (1,2,5):
                save(c/f"done{s}.json",{})
            # Stale online E5 costs must never enter the new denominator or receipt check.
            save(c/"budget/amb/100/private/requests/legacy.json",{"model":"unrelated"})
            save(c/"third/trajfix1/result.json",{"winner":"fake"})
            before={path:path.read_bytes()for path in c.rglob("*")if path.is_file()}
            analysis.generate(out)
            argv=["study4000.py","budget","--run","fixture","--budget","30","--fee-budget","0.000084"]
            with patch.dict("os.environ",{},clear=True), patch.object(study4000,"ROOT",root), \
                 patch.object(sys,"argv",argv),patch.dict(sys.modules,{"engine":None,"paper_models":None,"openai":None}), \
                 patch("socket.socket.connect",side_effect=AssertionError("unexpected network access")):
                study4000.main()
                self.assertIn("E5_tokens_100",{r["view"]for r in csvrows(out/"report/summary.csv")})
                first=(out/"report/budget.csv").read_bytes()
                study4000.main()
                self.assertEqual(first,(out/"report/budget.csv").read_bytes())
                analysis.generate(out)
            self.assertEqual(before,{p:p.read_bytes() for p in c.rglob("*") if p.is_file()})
            data=csvrows(out/"report/budget.csv")
            from xml.etree import ElementTree
            chart=ElementTree.parse(out/"report/budget_curves.svg")
            self.assertEqual(len(chart.findall(".//{*}polyline")),15)
            def one(name,view):
                return next(r for r in data if r["method"]==name and r["view"]==view)
            self.assertEqual(float(one("trajfix","E5_full")["tokens"]),60)
            self.assertEqual(float(one("amb","E5_full")["tokens"]),80)  # locator + 1 + 3 + 3
            self.assertEqual(float(one("restart_fix","E5_full")["tokens"]),70)
            self.assertAlmostEqual(float(one("restart_fix","E5_tokens_100")["solved"]),1)
            self.assertEqual(float(one("restart_fix","E5_full")["missing_cache"]),7)
            self.assertAlmostEqual(float(one("amb","E5_tokens_100")["solved"]),1/3)
            self.assertAlmostEqual(float(one("amb","E5_fee_100")["solved"]),1/3)
            self.assertEqual(float(one("amb","E5_max_2")["wins"]),1)
            self.assertEqual(float(one("amb","E5_max_3")["wins"]),3)
            self.assertEqual(float(one("trajfix","E5_max_3")["wins"]),3)
            self.assertEqual(len(csvrows(out/"report/budget_orders.csv")),len(data)*6)
            self.assertEqual(read(out/"stage5-offline.json")["additional_model_calls"],0)
            self.assertTrue(read(out/"report/summary.json")["stage_complete"]["5"])
            save(c/"trials/resample1/auto/private/requests/example.json",
                 dict(model="1214",requested="1214",usage=dict(prompt_tokens=6,completion_tokens=6,total_tokens=12)))
            with self.assertRaisesRegex(ValueError,"branch total"):
                ob.run(out)


if __name__=="__main__":
    unittest.main()
