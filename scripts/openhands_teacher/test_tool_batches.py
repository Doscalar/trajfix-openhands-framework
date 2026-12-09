"""Offline regressions for single-call corrections, queued rollout actions and branch boundaries."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from box import fresh_box
from native import BadAction, Session, messages_before, native_message
from paper_repair import RolloutSession, actor, continue_accepted, replay_prefix
from replay_contract import checked_contract
from task import RUNTIME, Task, read, save
from test_offline import make_task, tool
from tool_batches import checkpoint_tail
from workflow import examples, replay, replay_box


def batch(*items):
    return {"role":"assistant","content":"Inspect the fixture.","reasoning_content":"A single public decision.",
            "tool_calls":[{"type":"function","id":key,"function":{"name":name,"arguments":json.dumps(args)}}
                          for key,name,args in items]}


class Captured(Exception):
    pass


class Policy:
    flash="deepseek-flash"
    def __init__(self,*replies):
        self.replies=list(replies);self.history=[]
    def action(self,history,tools):
        self.history.append(copy.deepcopy(history))
        if not self.replies:raise Captured
        return copy.deepcopy(self.replies.pop(0))


class QueuedActions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(dir=RUNTIME/"openhands_teacher")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.dir=Path(cls.temp.name)
        cls.task=Task.load(make_task(cls.dir),set())

    def test_invalid_later_call_and_multi_correction_are_atomic(self):
        first=("first","execute_bash",{"command":"printf bad > unexpected.txt"})
        ok=("second","execute_bash",{"command":"pwd"})
        malformed=[batch(first,("first","execute_bash",{"command":"pwd"})),
                   batch(first,("","execute_bash",{"command":"pwd"})),
                   batch(first,("second","unregistered",{})),
                   batch(first,("second","str_replace_editor",{"path":"/testbed/count.py"}))]
        with actor(self.task) as box:
            policy=Policy(*malformed,batch(first,ok));s=RolloutSession(self.task,policy,box)
            for _ in malformed:
                with self.assertRaises(BadAction):s.step()
                self.assertFalse(s.steps)
                self.assertFalse(s.agent.pending_actions)
                self.assertEqual(box.call("tree")["tree"],box.initial_tree)
            row=s.step();tree=row["tree"]
            with self.assertRaises(BadAction):s.step(batch(first,ok))
            self.assertEqual(len(s.agent.pending_actions),1)
            self.assertEqual(len(s.steps),1)
            self.assertEqual(box.call("tree")["tree"],tree)
            s.step()
            self.assertFalse(s.agent.pending_actions)
            self.assertEqual(len(policy.history),len(malformed)+1)

    def test_different_tools_errors_and_jsonl_stay_paired(self):
        call=batch(("a","str_replace_editor",{"command":"str_replace","path":"/testbed/count.py","old_str":"absent-text","new_str":"x"}),
                   ("b","execute_bash",{"command":"false"}),
                   ("c","str_replace_editor",{"command":"str_replace","path":"/testbed/count.py","old_str":"return n","new_str":"return n + 1"}))
        finish=tool("finish",{})
        with actor(self.task) as box:
            model=Policy(call,finish);s=Session(self.task,model,box,paper_tools=True)
            first=s.step();self.assertTrue(s.last_tool_status["tool_error"])
            self.assertIn("No replacement",first["observation"]["content"])
            s.step();self.assertEqual(s.last_tool_status["exit_code"],1)
            s.step();self.assertFalse(s.last_tool_status["tool_error"])
            s.step()
            trace=s.snapshot("finish");self.assertEqual(len(model.history),2)
        wire=model.history[-1]
        self.assertEqual([m["role"] for m in wire],["system","user","assistant","tool","tool","tool"])
        self.assertEqual([m["tool_call_id"] for m in wire[-3:]],["a","b","c"])
        self.assertEqual([m["name"] for m in wire[-3:]],["str_replace_editor","execute_bash","str_replace_editor"])
        self.assertEqual(wire[2]["reasoning_content"],call["reasoning_content"])
        self.assertTrue(all("reasoning_content" not in step["action"] for step in trace["steps"][1:3]))
        folder=self.dir/"export_fixture";folder.mkdir()
        from verify import grade
        trace.update(id="base",original="base",parent=None,score=grade(self.task,trace["patch"]))
        self.assertTrue(trace["score"]["passed"])
        save(folder/"base.json",trace);save(folder/"sets.json",{"id":self.task.id,"sets":{"Solved":["base"]}})
        exported=list(examples(folder,"Solved"))[0]["messages"]
        self.assertEqual([len(m["tool_calls"]) for m in exported if m["role"]=="assistant"],[3,1])
        self.assertEqual([m["tool_call_id"] for m in exported if m["role"]=="tool"],["a","b","c"])
        self.assertTrue(all(isinstance(c["function"]["arguments"],dict) for m in exported for c in m.get("tool_calls",[])))

    def test_restart_preserves_remaining_siblings_but_a_new_branch_drops_them(self):
        call=batch(*[(f"line{i}","execute_bash",{"command":f"echo {i} >> lines.txt"}) for i in (1,2,3)])
        folder=self.dir/"interrupted";folder.mkdir()
        # An initial single correction, followed by a sampled batch; interrupt after its first action.
        corrected=native_message(tool("execute_bash",{"command":"pwd"}),
                                 [{"function":{"name":"execute_bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}],1)
        with actor(self.task) as box:
            s=RolloutSession(self.task,Policy(call),box);s.output_dir=folder
            s.step(corrected);s.step()
            partial=s.snapshot("checkpoint")
            save(folder/"runtime.json",box.replay_resources)
        tail=checkpoint_tail(folder,partial["steps"])
        self.assertEqual(tail[0],2)
        with actor(self.task,partial,2) as box:
            s=RolloutSession(self.task,Policy(),box)
            self.assertIsNone(replay_prefix(s,partial,2))
            self.assertFalse(s.agent.pending_actions)
            self.assertEqual([v["id"] for v in s.visible()[-2]["tool_calls"]],["line1"])
        from contextlib import ExitStack
        from function_scope import RULE
        before=partial["steps"][0]["tree"]
        from task import digest
        selected={"diagnosis":{"error_step":1},"accepted":corrected,"correction_scope":{
            "ok":True,"rule":RULE,"attempt":1,"step":1,"before_tree":before,"after_tree":before,"proposal_sha256":digest(corrected)}}
        policy=Policy(tool("finish",{}))
        with ExitStack() as stack:
            full=continue_accepted(self.task,policy,partial,selected,folder,fresh_box,{"stack":stack,"models":policy})
        self.assertEqual(len(policy.history),1)
        self.assertEqual([a["action"]["tool_calls"][0]["id"] for a in full["steps"][1:4]],["line1","line2","line3"])
        self.assertEqual([m["tool_call_id"] for m in policy.history[0] if m["role"]=="tool"],["call_1","line1","line2","line3"])
        self.assertIn("+1\n+2\n+3\n",full["patch"])
        self.assertEqual([len(m["tool_calls"]) for m in messages_before(full,5) if m["role"]=="assistant"],[1,3,1])

    def test_audit_number_and_request_receipts_count_actions(self):
        from collections import Counter
        from models import Models
        from paper_models import PaperModels

        reply=batch(*[(f"a{i}","execute_bash",{"command":f"echo {i}"}) for i in range(4)])
        history=[{"role":"user","content":"Read the fixture."},reply]
        for call in reply["tool_calls"]:
            history.append({"role":"tool","name":"execute_bash","tool_call_id":call["id"],"content":"ok"})
        calls=[]
        def capture(role,history,tools=None):
            calls.append((role,history))
            return "ok"
        generic=object.__new__(Models)
        generic.complete=capture
        generic.audit({"prefix":history,"proposed_step":tool("execute_bash",{"command":"pwd"})})
        self.assertEqual(calls[0][0],"audit")
        prompt=calls[0][1][-1]["content"]
        self.assertIn("Steps 1-4 (one reply, calls in order)",prompt)
        self.assertIn("CORRECTED STEP 5",prompt)

        model=object.__new__(PaperModels)
        model.calls=Counter()
        model.seen=set()
        model.flash="offline-fixture"
        model.last_receipt={"model":model.flash}
        with tempfile.TemporaryDirectory(dir=self.dir) as td:
            model.begin_round(td)
            with patch.object(Models,"complete",return_value=reply) as transport:
                self.assertEqual(model.complete("rollout",history,[]),reply)
                self.assertEqual(model.complete("rollout",history,[]),reply)
                self.assertEqual(transport.call_count,2)
            receipts=sorted(model.journal.glob("*.json"))
            self.assertEqual([r.name for r in receipts],["rollout_004_01.json","rollout_004_02.json"])
            self.assertTrue(all(read(r)["prior_tools"]==4 for r in receipts))
            model.begin_round(td)
            with patch.object(Models,"complete",side_effect=AssertionError("cached fixture required")):
                self.assertEqual(model.complete("rollout",history,[]),reply)

    def test_explicit_live_fork_and_delayed_notices(self):
        opts=[(f"id{i}","execute_bash",{"command":f"echo {i}"}) for i in (1,2,3)]
        with actor(self.task) as box:
            policy=Policy(batch(*opts));s=Session(self.task,policy,box)
            s.step();s.add_public_notice("public_test","fixture notice")
            self.assertFalse(s.public_notices)
            s.step(tool("execute_bash",{"command":"pwd"}))
            self.assertFalse(s.agent.pending_actions)
            self.assertEqual(s.public_notices[0]["after_step"],1)
            with self.assertRaises(Captured):s.step()
            nxt=policy.history[-1]
            self.assertEqual([m["role"] for m in nxt],["system","user","assistant","tool","user","assistant","tool"])
            self.assertEqual([c["id"] for m in nxt for c in m.get("tool_calls",[])],["id1","call_2"])
        with actor(self.task) as box:
            p=Policy(batch(*opts));s=Session(self.task,p,box)
            s.step();s.add_public_notice("public_test","fixture notice");s.step();s.step()
            self.assertEqual(s.public_notices[0]["after_step"],3)
            self.assertEqual(s.visible()[-1]["content"],"fixture notice")

    def test_budget_finish_and_authenticated_replay(self):
        three=batch(*[(f"i{i}","execute_bash",{"command":f"printf {i}"}) for i in (1,2,3)])
        with fresh_box(self.task,"actor") as box,patch("native.MAX_STEPS",2):
            s=Session(self.task,Policy(three),box);t=s.rollout()
            self.assertEqual(t["stop"],"step_limit");self.assertEqual(len(t["steps"]),2)
            self.assertFalse(s.agent.pending_actions)
            self.assertEqual([c["id"] for c in messages_before(t,2)[2]["tool_calls"]],["i1","i2"])
        self.assertIsNotNone(checked_contract(t,self.task,2))
        corrupt=copy.deepcopy(t);del corrupt["steps"][1]["batch_start"]
        with self.assertRaises(ValueError):checked_contract(corrupt,self.task,2)
        with replay_box(self.task,t,2) as box:
            other=Session(self.task,Policy(),box)
            self.assertIsNone(replay(other,t,2))
            self.assertEqual(other.steps,t["steps"])
        with actor(self.task) as box:
            end=batch(("aa","execute_bash",{"command":"pwd"}),("bb","finish",{}),
                      ("cc","execute_bash",{"command":"touch never_created"}))
            p=Policy(end);s=Session(self.task,p,box);t=s.rollout()
            self.assertEqual(t["stop"],"finish");self.assertEqual(len(t["steps"]),2)
            self.assertFalse(s.agent.pending_actions);self.assertEqual(t["patch"],"")
            self.assertEqual([c["id"] for c in messages_before(t,2)[2]["tool_calls"]],["aa","bb"])
