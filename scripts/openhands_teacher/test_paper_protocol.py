"""Regression checks for the paper-only repair path and its native call serialization."""
import json
import tempfile
import unittest
from pathlib import Path

from native import Session, messages_before
from paper_models import native_correction
from replay_state import actor_resources
from paper_repair import actor, original_failure, round_once
from task import RUNTIME, Task
from test_offline import Scripted, audit_text, edit, make_task, tool


class PaperProtocolTests(unittest.TestCase):
    def test_native_encodings_preserve_the_same_call_and_reject_expressions(self):
        args={"command":"printf 'a\\nb'"}
        call={"name":"execute_bash","arguments":args}
        encodings=[call,json.dumps(call),"execute_bash("+json.dumps(args)+")",
                   {"type":"function","function":{"name":"execute_bash","arguments":json.dumps(args)}}]
        for wire in encodings:
            raw=json.dumps({"step_number":2,"reasoning":"shown by the preceding file read","tool_call":wire})
            actual=native_correction(raw,2)["tool_calls"][0]["function"]
            self.assertEqual(actual["name"],call["name"])
            self.assertEqual(json.loads(actual["arguments"]),args)
        for wire in ("execute_bash(command=unknown())","finish();finish()",[call,call]):
            self.assertEqual(native_correction(json.dumps({"step_number":2,"reasoning":"prior","tool_call":wire}),2),{})

    def test_paper_keeps_requested_timeout_and_caps_the_actual_command(self):
        from types import SimpleNamespace
        from task import ACTION_SECONDS
        class Box:
            def call(self,op,**args):
                assert op=="tool" and args["name"]=="execute_bash"
                self.executed=args["args"]
                return {"tree":"a"*40,"rc":0,"content":"done"}
        box=Box();task=SimpleNamespace(public_prompt=lambda:"Public issue")
        s=Session(task,Scripted(),box,paper_tools=True)
        row=s.step(tool("execute_bash",{"command":"pwd","timeout":600}))
        self.assertEqual(json.loads(row["action"]["tool_calls"][0]["function"]["arguments"])["timeout"],600)
        self.assertEqual(box.executed,{"command":"pwd","timeout":ACTION_SECONDS})

    def test_a_name_and_separate_native_arguments_are_one_action(self):
        args={"command":"view","path":"/testbed/count.py"}
        p=native_correction(json.dumps({"step_number":1,"reasoning":"Inspect the file.",
            "tool_call":"str_replace_editor","tool_call_args":args}),1)
        self.assertEqual(json.loads(p["tool_calls"][0]["function"]["arguments"]),args)

    def test_a_draft_stopped_by_format_errors_never_receives_a_recovery_score(self):
        from unittest.mock import patch
        from task import save
        with tempfile.TemporaryDirectory(dir=RUNTIME/"openhands_teacher") as tmp:
            folder=Path(tmp)
            save(folder/"private/decision.json",{"source":"base","diagnosis":{"error_step":1},"audit":[],"accepted":{}})
            save(folder/"trajectory.json",{"stop":"format_limit","patch":"draft working tree","steps":[]})
            with patch("paper_repair.grade",side_effect=AssertionError("An unsubmitted draft was sent to the verifier")):
                result=round_once(None,None,{"replay_resources":actor_resources({})},None,"fixture",folder)
            self.assertEqual(result["status"],"rollout_format_exhausted")
            self.assertFalse((folder/"candidate.patch").exists())
            self.assertNotIn("trace",result)

    def test_corrected_editor_failure_reaches_only_the_autonomous_rollout(self):
        class Policy(Scripted):
            def diagnose(self,payload):
                self.diagnoses.append(payload["previous_diagnosis"])
                return json.dumps({"error_step":2,"error_analysis":"PRIVATE_DIAG","error_reason":"private diagnosis",
                                   "suggested_action":"Inspect the earlier observation."})
            def correct(self,payload,tools):
                self.corrections+=1
                assert "execution_feedback" not in payload
                return edit("this literal does not occur","return n + 1")
            def audit(self,payload):
                self.audits+=1
                assert set(payload)=={"prefix","proposed_step"}
                self.public(payload)
                return audit_text("A small edit follows from the preceding view.","Natural Continuation")
            def action(self,history,schemas):
                self.public(history)
                assert [x["role"] for x in history].count("user")==1
                self.suffixes+=1
                if self.suffixes==1:
                    assert "No replacement was performed" in history[-1]["content"]
                    return edit("return n","return n + 1")
                return tool("finish",{})
        with tempfile.TemporaryDirectory(dir=RUNTIME/"openhands_teacher") as tmp:
            tmp=Path(tmp);task=Task.load(make_task(tmp),set());policy=Policy()
            with actor(task) as box:
                s=Session(task,policy,box)
                s.step(tool("str_replace_editor",{"command":"view","path":"/testbed/count.py"}))
                s.step(tool("finish",{}))
                source={**s.snapshot("finish"),"id":"base","original":"base","parent":None,"score":{"passed":False}}
            original_failure(task,source)
            out=round_once(task,policy,source,None,"repair1_round1",tmp/"repair")
            self.assertEqual(out["status"],"recovered")
            self.assertEqual((policy.diagnoses,policy.corrections,policy.audits,policy.suffixes),([None],1,1,2))
            trace=out["trace"]
            self.assertEqual(trace["steps"][:1],source["steps"][:1])
            self.assertFalse(trace.get("public_notices"))
            self.assertNotIn("execution_check",out["audit"][0])
            self.assertEqual([m["role"] for m in messages_before(trace,4)].count("user"),1)
