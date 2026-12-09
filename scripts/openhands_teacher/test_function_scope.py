"""Actual one-function diffs, including a rejected Bash edit and a clean retry in a fresh actor."""
import json
import tempfile
import unittest
from pathlib import Path

from function_scope import classify_file
from native import Session, messages_before
from paper_repair import actor, round_once
from task import RUNTIME, Task, read
from test_offline import Scripted, audit_text, edit, make_task, tool


class FunctionScopeTests(unittest.TestCase):
    def test_rust_multiple_methods_in_one_editor_block(self):
        a=b"impl S {\n fn print(&self) { one(); }\n fn print_file(&self) { one(); }\n}\n"
        b=a.replace(b"one()",b"two()").replace(b"\n}\n",b"\n fn print_file_with_rules(&self) { two(); }\n}\n")
        r=classify_file("inspect.rs",a,b)
        self.assertEqual(r["reason"],"multiple_functions")
        self.assertEqual([(f["name"],f["change"]) for f in r["functions"]],
                         [("S::print","modified"),("S::print_file","modified"),("S::print_file_with_rules","added")])

    def test_signatures_nested_functions_and_owners(self):
        a=b"impl A { fn run() { one(); one(); } }\nimpl B { fn run() { one(); } }\n"
        r=classify_file("lib.rs",a,a.replace(b"one(); one();",b"two(); two();"))
        self.assertNotIn("reason",r)
        self.assertEqual(r["functions"][0]["name"],"A::run")
        self.assertEqual(len(classify_file("lib.rs",a,a.replace(b"one()",b"two()"))["functions"]),2)
        b=b"def parent():\n    def child():\n        return 1\n    return child()\n"
        r=classify_file("x.py",b,b.replace(b"return 1",b"return 2"))
        self.assertNotIn("reason",r);self.assertEqual(r["functions"][0]["name"],"parent::child")
        self.assertEqual(len(classify_file("x.py",b,b.replace(b"return 1",b"return 2").replace(b"return child()",b"return 7"))["functions"]),2)

    def test_added_removed_and_outside_changes(self):
        a=b"const X:u8=1;\nimpl S {\n fn one() {}\n}\n"
        added=a.replace(b" fn one()",b" #[test]\n fn extra() {}\n\n fn one()")
        for left,right,change in ((a,added,"added"),(added,a,"removed")):
            r=classify_file("check.rs",left,right)
            self.assertNotIn("reason",r)
            self.assertEqual([(f["name"],f["change"]) for f in r["functions"]],[("S::extra",change)])
        r=classify_file("check.rs",a,a.replace(b"X:u8=1",b"X:u8=2").replace(b"one() {}",b"one() { return; }"))
        self.assertEqual(r["reason"],"changes_outside_one_function")
        self.assertEqual(classify_file("check.rs",a,b"impl {{")["reason"],"incomplete_parse")
        self.assertEqual(classify_file("x.json",b"{}",b"[]")["reason"],"unsupported_file")
        self.assertIn("reason",classify_file("x.rs",b"fn a() {}\n",b"fn b() {}\n"))

    def test_two_files_via_one_shell_call_are_rejected(self):
        from box import fresh_box
        from paper_repair import snapshot
        with tempfile.TemporaryDirectory(dir=RUNTIME/"openhands_teacher") as td:
            tmp=Path(td);task=Task.load(make_task(tmp),set())
            with actor(task) as box:
                s=Session(task,Scripted(),box,paper_tools=True)
                before=snapshot(box,box.initial_tree)
                row=s.step(tool("execute_bash",{"command":"sed -i 's/return n$/return n + 1/' count.py && printf 'def extra():\\n    return 1\\n' > second.py"}))
                after=snapshot(box,row["tree"])
            with fresh_box(task,"verify") as box:
                r=box.call("correction_scope",before=before,after=after)
            self.assertFalse(r["ok"])
            self.assertEqual((r["reason"],r["file_count"],r["function_count"]),("multiple_files",2,2))
            self.assertEqual({x["path"] for x in r["files"]},{"count.py","second.py"})

    def test_rejected_candidate_never_enters_the_rollout(self):
        class Policy(Scripted):
            def diagnose(self,payload):
                return json.dumps({"error_step":2,"error_analysis":"PRIVATE_DIAG","error_reason":"Private reason.",
                                   "suggested_action":"Inspect the observed implementation."})
            def correct(self,payload,schemas):
                self.corrections+=1
                if self.corrections==1:
                    assert "scope_retry" not in payload
                    return tool("execute_bash",{"command":"touch /tmp/discard-scope-trial; sed -i 's/return n$/return n + 1/;s/return text$/return text.upper()/' /testbed/count.py"})
                assert payload.get("scope_retry") is True and "execution_feedback" not in payload
                return edit("return n","return n + 1")
            def audit(self,payload):
                assert set(payload)=={"prefix","proposed_step"}
                return audit_text("The proposal is grounded in the previous inspection.","Natural Continuation")
            def action(self,history,schemas):
                self.public(history)
                assert sum(m["role"]=="user" for m in history)==1
                assert not any("discard-scope-trial" in str(m) for m in history if m["role"]=="assistant") or self.suffixes>0
                self.suffixes+=1
                if self.suffixes==1:return tool("execute_bash",{"command":"test ! -e /tmp/discard-scope-trial && echo fresh"})
                assert "fresh" in history[-1]["content"]
                return tool("finish",{})
        with tempfile.TemporaryDirectory(dir=RUNTIME/"openhands_teacher") as td:
            tmp=Path(td);task=Task.load(make_task(tmp),set());model=Policy()
            with actor(task) as box:
                s=Session(task,model,box,paper_tools=True)
                s.step(tool("str_replace_editor",{"command":"view","path":"/testbed/count.py"}));s.step(tool("finish",{}))
                source={**s.snapshot("finish"),"id":"base","original":"base","parent":None,"score":{"passed":False}}
            folder=tmp/"round"
            out=round_once(task,model,source,None,"repair1_round1",folder)
            self.assertEqual(out["status"],"recovered")
            self.assertEqual(model.corrections,2)
            self.assertEqual([x["scope"]["function_count"] for x in out["audit"]],[2,1])
            self.assertEqual([x["scope"]["ok"] for x in out["audit"]],[False,True])
            self.assertFalse(out["trace"].get("public_notices"))
            self.assertEqual(out["trace"]["steps"][1]["action"],out["accepted"])
            self.assertEqual(read(folder/"private/scope/attempt_02/receipt.json"),out["correction_scope"])
            self.assertEqual([m["role"] for m in messages_before(out["trace"],2)].count("user"),1)
