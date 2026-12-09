"""Offline acceptance test. All task files, scores and example exports live in one temporary directory."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from box import fresh_box
from replay_state import actor_resources
import cli
from native import Session
from task import FLASH, PRO, RUNTIME, ROOT, Task, digest, read, save
from workflow import collect, examples, parse_audit, repair_round, replay, stable_observation

NAME = "/testbed/count.py"
BASE = "def next_value(n):\n    return n\n\n\ndef echo(text):\n    return text\n"
TARGET = BASE.replace("return n\n", "return n + 1\n")


def tool(name, args, why="Based on the visible source I will check the next step."):
    return {"role": "assistant", "content": why, "tool_calls": [{"type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]}


def edit(old, new):
    return tool("str_replace_editor", {"command": "str_replace", "path": NAME, "old_str": old, "new_str": new})


def audit_text(reason, conclusion):
    return f"<REASONING>{reason}</REASONING>\n<VERDICT>{conclusion}</VERDICT>"


class Scripted:
    flash = FLASH
    pro = PRO
    seen = set()

    def __init__(self):
        self.starts = self.corrections = self.audits = 0
        self.diagnoses = []
        self.suffixes = 0

    @staticmethod
    def public(payload):
        text = json.dumps(payload)
        assert all(hidden not in text for hidden in ("PRIVATE_DIAG", "private_oracle_check", "PRIVATE_AUDIT"))

    def action(self, history, schemas):
        self.public(history)
        turns = sum(m["role"] == "assistant" for m in history)
        if not turns:
            self.starts += 1
            return tool("execute_bash", {"command": "pwd"})
        if turns == 1:
            return tool("str_replace_editor", {"command": "view", "path": NAME})
        if turns == 2 and self.starts == 2:
            return edit("return n", "return n + 1")
        self.suffixes += 1
        return tool("finish", {})

    def diagnose(self, payload):
        assert "private_oracle_check" in payload["test_patch"] and "return n + 1" in payload["reference_patch"]
        self.diagnoses.append((len(payload["trajectory"]), payload["previous_diagnosis"] is not None))
        step = 4 if payload["previous_diagnosis"] else 3
        return json.dumps(dict(error_step=step, error_analysis="An edit is missing.",
                               error_reason="PRIVATE_DIAG", suggested_action="Compare the requested increment."))

    def correct(self, payload, schemas):
        assert "PRIVATE_DIAG" in payload["error_reason"]
        self.public(payload["prefix"])
        self.corrections += 1
        if self.corrections == 1:
            return tool("finish", {}, "The visible evidence establishes a different issue.")
        if self.corrections == 2:
            return edit("return n", "return n + 2")
        if self.corrections == 3:
            return edit("return n + 2", "return n + 1")
        return edit("return n", "return n + 1")

    def audit(self, payload):
        self.public(payload)
        assert set(payload) == {"prefix", "proposed_step"}
        self.audits += 1
        if self.audits == 1:
            return audit_text("PRIVATE_AUDIT: Step 2 supplies no evidence for a different issue.", "Reasoning Jump")
        return audit_text("PRIVATE_AUDIT: The edit follows the function read in Step 2.", "Natural Continuation")


def make_task(folder):
    # Reuse just a cached Ubuntu OS layer, with git, without any benchmark checkout.
    os_layer = next((p for p in sorted((RUNTIME / "verified500_layer_views").glob("*/rootfs"))
                     if (p / "usr/bin/git").is_file() and (p / "usr/bin/bash").is_file()
                     and not (p / "testbed").exists()), None)
    if os_layer is None:
        raise RuntimeError("The offline fixture requires the existing Ubuntu-only image layer")
    upper = folder / "image"
    repo = upper / "testbed"
    repo.mkdir(parents=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL)
    git("init", "-q")
    (repo / "count.py").write_text(BASE)
    git("add", "count.py")
    git("-c", "user.name=offline", "-c", "user.email=offline@localhost", "commit", "-qm", "fixture")
    head = git("rev-parse", "HEAD").strip()
    (repo / "count.py").write_text(TARGET)
    gold = git("diff")
    git("restore", "count.py")
    (repo / "private_oracle_check.py").write_text(
        "import sys\nfrom count import next_value, echo\n"
        "assert (next_value(5) == 6) if sys.argv[1] == 'target' else (echo('ok') == 'ok')\n")
    git("add", "-N", "private_oracle_check.py")
    hidden = git("diff")
    git("reset", "-q")
    (repo / "private_oracle_check.py").unlink()
    python = "/run/trajfix/python/bin/python3.12"
    data = {"id": "offline-example", "repo": "offline/example", "base_commit": head,
            "problem_statement": "next_value should increment its input by one.", "gold_patch": gold,
            "test_patch": hidden, "fail_to_pass": {"increment": [python, "private_oracle_check.py", "target"]},
            "pass_to_pass": {"echo": [python, "private_oracle_check.py", "regression"]},
            "lowerdirs": [str(upper.relative_to(ROOT)), str(os_layer.relative_to(ROOT))],
            "image_digest": "sha256:" + digest([head, os_layer.name])}
    path = folder / "task.json"
    save(path, data)
    return path


class AuditContract(unittest.TestCase):
    """Fixed messages only. These checks never call a model, collect a trace or execute a tool."""

    def test_cargo_replay_changes_only_elapsed_time(self):
        from workflow import stable_observation
        message = {"role": "tool", "content": "    Finished ~test~ profile [unoptimized + debuginfo] target(s) in 6.77s\npassed: 2"}
        message["content"] = message["content"].replace("~", chr(96))
        first = stable_observation(message)
        for before, after, equal in (("6.77s", "6.39s", True), ("passed: 2", "passed: 1", False),
                                      ("unoptimized", "optimized", False), ("Finished", "Failed", False)):
            other = {**message, "content": message["content"].replace(before, after)}
            self.assertEqual(first == stable_observation(other), equal)

    def test_resume_uses_the_saved_review_and_action(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        from native import native_message

        model = Mock()
        schema = [{"type": "function", "function": {"name": "finish", "parameters": {"type": "object"}}}]
        step = native_message(tool("finish", {}), schema, 1)
        source = {"id": "base", "header": [], "steps": [{"action": step}], "tools": schema, "replay_resources": actor_resources({})}
        diag = {"error_step": 1, "error_reason": "ended too early", "suggested_action": "inspect"}
        audit = {"proposal": step, **parse_audit(audit_text("Grounded in the visible issue.", "Natural Continuation"))}
        saved = {"source": "base", "status": "unreplayable", "detail": {"reason": "prefix_replay_mismatch"},
                 "diagnosis": diag, "audit": [audit]}
        with patch("workflow.Session"), patch("workflow.replay", return_value={"reason": "prefix_replay_mismatch"}) as check:
            out = repair_round(None, model, source, None, "repair1_round1", lambda *unused: nullcontext(None),
                               resume_approved=saved)
        check.assert_called_once()
        self.assertEqual(out["status"], "unreplayable")
        self.assertEqual(out["audit"], [audit])
        self.assertEqual(model.mock_calls, [])

    def test_replay_test_records_keep_names_results_counts_and_order_boundaries(self):
        from replay_output import canonical_output
        command = "cargo test --lib"
        original = "before\ntest a ... ok\ntest b ... FAILED\nafter"
        permuted = "before\ntest b ... FAILED\ntest a ... ok\nafter"
        self.assertEqual(canonical_output(original, command), canonical_output(permuted, command))
        for bad in (permuted.replace("FAILED","ok"), permuted.replace("test a","test c"),
                    permuted.replace("test a ... ok","test a ... ok\ntest a ... ok"),
                    "before\ntest b ... FAILED\nafter\ntest a ... ok"):
            self.assertNotEqual(canonical_output(original,command), canonical_output(bad,command))
        self.assertNotEqual(canonical_output(original,"cat log"),canonical_output(permuted,"cat log"))

    def test_go_test_reorders_complete_cases_with_their_own_diagnostics(self):
        from workflow import stable_observation

        def normalize(output, command="go test ./... 2>&1 | tail -40"):
            return stable_observation({"content": output}, command)["content"]

        a = "--- FAIL: TestOne (0.01s)\n    sample_test.go:11: wanted 1\n        got 2\n"
        b = "--- FAIL: TestTwo (0.02s)\n    sample_test.go:31: wanted 3\n        got 4\n"
        end = "FAIL\nFAIL\texample.org/group\t1.028s\nFAIL"
        original = a + b + end
        reordered = (b + a + end).replace("0.02s", "0.25s").replace("1.028s", "1.037s")
        self.assertEqual(normalize(original), normalize(reordered))
        for different in (
            b + end, b + a + a + end, (b+a+end).replace("wanted 3","wanted 9"),
            (b+a+end).replace("got 2","got 5"), (b+a+end).replace("FAIL: TestOne","PASS: TestOne"),
            (b+a+end).replace("TestOne", "x").replace("TestTwo", "TestOne").replace(" x ", " TestTwo "),
            (b+a+end).replace("example.org/group","example.org/other"),
        ):
            self.assertNotEqual(normalize(original), normalize(different))
        self.assertNotEqual(normalize(a+b), normalize(b+a))
        self.assertNotEqual(normalize(original, "cat result.log"), normalize(reordered, "cat result.log"))
        self.assertNotEqual(normalize(a+end+"\n"+b+end), normalize(b+end+"\n"+a+end))

    def test_continuation_preserves_programs_sources_and_user_data_beside_cache(self):
        from continuation_replay import ContinuationCaches

        build=tool("execute_bash",{"command":"cd /repo && cargo test --lib 2>&1 | tail -40"})
        observe=tool("execute_bash",{"command":"./target/debug/sg --version"})
        model_input=tool("execute_bash",{"command":"cat target/debug/.fingerprint/pkg/dep-lib-demo"})
        fake_build=tool("execute_bash",{"command":"echo 'cargo test'"})
        def entry(value,mode=0o644):
            return ["file",mode,1000,1000,[],3,value,1]
        cache="repo/target/debug/.fingerprint/pkg/dep-lib-demo"
        protected=("repo/src/lib.rs","repo/Cargo.lock","repo/.hidden-settings","repo/target/debug/sg",
                   "repo/target/debug/config.json","repo/target/debug/deps/program","tmp/active-config")
        original={p:entry("old") for p in (cache,*protected)}
        measured={p:entry("new") for p in (cache,*protected)}
        policy=ContinuationCaches("/repo")
        self.assertEqual(policy.project(original,measured,fake_build)[0],original)
        proposed,counts=policy.project(original,measured,build)
        self.assertEqual(counts,{"cargo_dependency_metadata":1})
        self.assertEqual(proposed,{**original,cache:measured[cache]})
        self.assertEqual(policy.project(original,measured,observe)[0],proposed)
        self.assertEqual(policy.project(original,{**measured,cache:entry("third")},observe)[0],original)
        policy.project(original,measured,build)
        self.assertEqual(policy.project(original,measured,model_input)[0],original)
        self.assertEqual(policy.project(original,{**measured,cache:entry("new",0o755)},build)[0],original)

    def test_continuation_opaque_session_cannot_hide_a_lower_file(self):
        from continuation_replay import ContinuationCaches
        import hashlib
        key="repo/target/debug/incremental/pkg/s-abc-def-aaaa"
        value=["dir",0o775,1000,1000,[["user.overlay.opaque",hashlib.sha256(b"y").hexdigest()]]]
        before={key:value};after={}
        cmd=tool("execute_bash",{"command":"cargo test"})
        policy=ContinuationCaches("/repo")
        self.assertEqual(policy.project(before,after,cmd,lambda _:False)[0],before)
        self.assertEqual(policy.project(before,after,cmd,lambda _:True)[0],after)
        tagged = {"user.overlay.impure": hashlib.sha256(b"y").hexdigest(),
                  "user.overlay.opaque": hashlib.sha256(b"y").hexdigest()}
        before_scan={key:[*value[:4],list(tagged.items())]}
        policy.project(before_scan,after,cmd,lambda _:True)
        scan=tool("execute_bash",{"command":"find . -type d"})
        self.assertEqual(policy.project(before,after,scan,lambda _:True)[0],after)
        self.assertEqual(policy.project(before,after,scan,lambda _:False)[0],before)

    def test_changed_rust_library_requires_a_real_passing_test_with_the_same_binary(self):
        from continuation_replay import ContinuationCaches

        lib="repo/target/debug/deps/libfoo-1234567890abcdef.rlib"
        meta=lib[:-5]+".rmeta"
        runner="repo/target/debug/deps/t-abc"
        def entry(value,mode=0o664):
            return ["file",mode,1000,1000,[],17,value,1]
        base={lib:entry("old archive"),meta:entry("same metadata"),runner:entry("same binary",0o755)}
        live={**base,lib:entry("new archive")}
        cmd=tool("execute_bash",{"command":"cargo test -p foo --test t 2>&1 | tail -25"})
        log=("   Running tests/t.rs (target/debug/deps/t-abc)\n"
             "test test_inspect ... ok\n"
             "test result: ok. 1 passed; 0 failed; 0 ignored; 0 filtered out\n")
        def compared(actual=live,output=log,action=cmd):
            return ContinuationCaches("/repo").project(base,actual,action,successful_output=output)[0]
        self.assertEqual(compared(),live)
        for output in ("",log.replace("1 passed","0 passed"),log.replace(" ... ok"," ... FAILED"),
                       log.replace("t-abc","other"),log.replace("0 failed","1 failed")):
            self.assertEqual(compared(output=output),base)
        self.assertEqual(compared({**live,meta:entry("changed metadata")}),base)
        self.assertEqual(compared({**live,runner:entry("different binary",0o755)}),base)
        self.assertEqual(compared(action=tool("execute_bash",{"command":"cargo build"})),base)

    def test_replay_stat_and_file_trace_metadata_remain_meaningful(self):
        from replay_output import canonical_output
        cmd = "ls -la /"
        listing = "/:\ndr-xr-xr-x  100 root root 0 Dec  7 08:34 proc\n-rw-r--r-- 1 root root 7 Dec  7 08:33 answer"
        varied = listing.replace("  100 ", "  104 ").replace("08:34", "11:12").replace("08:33","11:00")
        self.assertEqual(canonical_output(listing,cmd),canonical_output(varied,cmd))
        self.assertNotEqual(canonical_output(listing,cmd),canonical_output(varied.replace("7 Dec","8 Dec"),cmd))
        sg = "sg: entity|file|a.rs: count=1\nsg: entity|file|b.rs: count=2"
        swapped = "\n".join(reversed(sg.splitlines()))
        self.assertEqual(canonical_output(sg,"sg --inspect entity"),canonical_output(swapped,"sg --inspect entity"))
        self.assertNotEqual(canonical_output(sg,"sg --inspect entity"),canonical_output(swapped.replace("count=2","count=0"),"sg --inspect entity"))

    def test_rediagnosis_includes_public_feedback_at_its_original_step(self):
        from unittest.mock import Mock
        from workflow import diagnose
        one = {"action":tool("execute_bash",{"command":"pwd"}), "observation":{"role":"tool","content":"public cwd"}}
        two = {"action":tool("finish",{}), "observation":None}
        note = {"after_step":1,"origin":"public_test","message":{"role":"user","content":"previous public test now fails"}}
        model = Mock()
        model.diagnose.return_value = json.dumps({"error_step":2,"error_analysis":"early","error_reason":"unfinished","suggested_action":"inspect"})
        task = SimpleNamespace(issue="public issue",gold="private reference",test_patch="private check")
        self.assertEqual(diagnose(task,{"steps":[one,two],"public_notices":[note]},None,model)["error_step"],2)
        seen = model.diagnose.call_args.args[0]["trajectory"]
        self.assertEqual(seen[0]["subsequent_public_messages"],[{"origin":"public_test","message":note["message"]}])
        self.assertNotIn("subsequent_public_messages",seen[1])

    def test_deepseek_tool_history_preserves_empty_reasoning(self):
        from models import Models
        from native import native_message

        schema = [{"type": "function", "function": {"name": "finish", "parameters": {"type": "object"}}}]
        base = tool("finish", {})
        blank = native_message({**base, "reasoning_content": ""}, schema, 1)
        known = native_message({**base, "reasoning_content": "Visible evidence."}, schema, 2)
        absent = native_message(base, schema, 3)
        model = Models.__new__(Models)
        with patch.object(model, "complete", return_value={}) as send:
            model.action([blank, known, absent], schema)
        wire = send.call_args.args[1]
        self.assertEqual([m["reasoning_content"] for m in wire], ["", "Visible evidence.", ""])
        self.assertIn("reasoning_content", blank)
        self.assertNotIn("reasoning_content", absent)

    def test_shared_model_keeps_two_role_clients(self):
        from models import Models
        import os

        first, second = object(), object()
        env = {"TRAJFIX_TEACHER_MODEL": "deepseek-flash", "TRAJFIX_AUDITOR_MODEL": "deepseek-flash",
               "TRAJFIX_TEACHER_BASE_URL": "https://offline.invalid/v1", "TRAJFIX_TEACHER_API_KEY": "offline"}
        with patch.dict(os.environ, env), patch("models.OpenAI", side_effect=[first, second]):
            pair = Models()
        self.assertEqual(pair.flash, pair.pro)
        self.assertIs(pair.actor, first)
        self.assertIs(pair.auditor, second)

    def test_prompt_numbers_actions_and_preserves_their_observations(self):
        from models import AUDIT, Models

        model = Models.__new__(Models)
        header = [{"role": "system", "content": "public header"}, {"role": "user", "content": "public issue"}]
        prefix = [*header, tool("execute_bash", {"command": "pwd"}),
                  {"role": "tool", "content": "seen {step_number}"},
                  tool("str_replace_editor", {"command": "view", "path": NAME}),
                  {"role": "tool", "content": "opened count.py"}]
        for prior, count in [(prefix, 2), (header, 0)]:
            with self.subTest(prior_steps=count), patch.object(model, "complete", return_value="fixed") as send:
                payload = {"prefix": prior, "proposed_step": tool("finish", {}, "proposed explanation"),
                           "reference_patch": "PRIVATE_ORACLE", "previous_diagnosis": "PRIVATE_DIAG"}
                self.assertEqual(model.audit(payload), "fixed")
                role, messages = send.call_args.args
                self.assertEqual(role, "audit")
                self.assertEqual(messages[0], {"role": "system", "content": AUDIT})
                self.assertEqual([m["role"] for m in messages], ["system", "user"])
                prompt = messages[1]["content"]
                self.assertIn(f"=== PRIOR TRAJECTORY (Steps 1 - {count}) ===", prompt)
                self.assertIn(f"=== CORRECTED STEP {count + 1} ===", prompt)
                history, rest = prompt.split("=== END OF PRIOR TRAJECTORY ===")
                self.assertIn("public issue", history)
                self.assertNotIn("proposed explanation", history)
                self.assertIn("proposed explanation", rest)
                self.assertEqual(history.count("Step 1:\n"), int(count > 0))
                if count:
                    self.assertLess(history.index("Step 1:\n"), history.index("seen {step_number}"))
                    self.assertLess(history.index("seen {step_number}"), history.index("Step 2:\n"))
                    self.assertIn("opened count.py", history)
                self.assertNotIn("PRIVATE_", str(messages))
                self.assertIn("<REASONING>", rest)
                self.assertIn("<VERDICT>", rest)

    def test_audit_requires_one_reason_and_one_allowed_verdict(self):
        reason = "Step 2 shows count < 2 & the value is unsigned.\nThe proposed check uses that evidence."
        for conclusion, expected in (("Natural Continuation", "NATURAL"), ("Reasoning Jump", "JUMP")):
            text = audit_text(reason, conclusion)
            self.assertEqual(parse_audit(text), {"verdict": expected, "reasoning": reason, "report": text})
        valid = audit_text(reason, "Natural Continuation")
        invalid = ["<VERDICT>Natural Continuation</VERDICT>", "<REASONING>evidence</REASONING>",
                   audit_text(" \n ", "Natural Continuation"), audit_text(reason, "Maybe"),
                   "<VERDICT>Reasoning Jump</VERDICT><REASONING>late reason</REASONING>",
                   valid + "<VERDICT>Reasoning Jump</VERDICT>", "<REASONING>first</REASONING>" + valid]
        for text in invalid:
            with self.subTest(text=text):
                self.assertEqual(parse_audit(text), {"verdict": "INVALID", "reasoning": None, "report": text})

    def test_only_a_reasoned_natural_verdict_reaches_replay(self):
        from contextlib import nullcontext
        from unittest.mock import Mock

        models = Mock()
        models.diagnose.return_value = json.dumps({"error_step": 1, "error_analysis": "ended early",
                                                    "error_reason": "unfinished", "suggested_action": "inspect"})
        models.correct.return_value = tool("finish", {})
        models.audit.side_effect = ["<VERDICT>Natural Continuation</VERDICT>",
                                    audit_text("PRIVATE_AUDIT: unsupported.", "Reasoning Jump"),
                                    audit_text("PRIVATE_AUDIT: supported.", "Natural Continuation")]
        source = {"id": "base", "header": [], "replay_resources": actor_resources({}), "steps": [{"action": tool("finish", {}), "observation": None}],
                  "tools": [{"type": "function", "function": {"name": "finish",
                             "parameters": {"type": "object", "properties": {}}}}]}
        task = SimpleNamespace(issue="public issue", gold="PRIVATE_ORACLE", test_patch="PRIVATE_TEST")
        factory = Mock(return_value=nullcontext(None))
        with patch("workflow.Session") as session, patch("workflow.replay", return_value={"reason": "stop fixture"}) as replay_mock:
            result = repair_round(task, models, source, None, "fixture", factory)
            replay_mock.assert_called_once()
            session.return_value.rollout.assert_not_called()
        self.assertEqual(models.correct.call_count, 3)
        factory.assert_called_once_with(task, "actor")
        self.assertEqual([a["verdict"] for a in result["audit"]], ["INVALID", "JUMP", "NATURAL"])
        self.assertEqual(result["audit"][-1]["reasoning"], "PRIVATE_AUDIT: supported.")

    def test_private_review_is_excluded_from_the_export(self):
        trace = {"tools": [], "header": [{"role": "user", "content": "public issue"}],
                 "steps": [{"action": tool("finish", {}), "observation": None}], "stop": "finish",
                 "score": {"passed": True}}
        record = {"audit": [parse_audit(audit_text("PRIVATE_AUDIT: visible evidence.", "Natural Continuation"))],
                  "trace": trace}
        index = {"id": "example", "sets": {"Recovered": ["repair1_round1"]}}
        with patch("workflow.read", side_effect=[index, record]):
            row, = examples(Path("unused"), "Recovered")
        self.assertNotIn("PRIVATE_AUDIT", json.dumps(row))
        self.assertIn("public issue", json.dumps(row["messages"]))


class OfflineTeacher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = RUNTIME / "openhands_teacher"
        parent.mkdir(exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=parent)
        cls.folder = Path(cls.tmp.name)
        cls.path = make_task(cls.folder)
        cls.task = Task.load(cls.path, set())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_editor_rejection_is_a_tool_observation(self):
        with fresh_box(self.task, "actor") as box:
            session = Session(self.task, Scripted(), box)
            first = session.step(edit("    return", "    yield"))
            self.assertEqual(first["observation"]["role"], "tool")
            self.assertIn("Multiple occurrences", first["observation"]["content"])
            after = session.step(tool("execute_bash", {"command": "pwd"}))
            self.assertIn("/testbed", after["observation"]["content"])

    def test_silent_allocation_is_restored_when_a_later_prefix_step_names_it(self):
        from replay_state import shell_allocations
        from workflow import replay_box
        with fresh_box(self.task, "actor", replay_plan={}) as box:
            old = Session(self.task, Scripted(), box)
            old.step(tool("execute_bash", {"command": 'd=$(mktemp -d) && printf marker > "$d/marker"'}))
            old.step(tool("execute_bash", {"command": 'printf \'%s\\n\' "$d"'}))
            path = old.steps[1]["tool_output"].strip()
            self.assertRegex(path, r"^/tmp/tmp[.][a-zA-Z0-9]+$")
            old.step(tool("execute_bash", {"command": "cat " + path + "/marker"}))
            trace = {"header": old.header, "tools": old.tools, "steps": old.steps,
                     "replay_resources": box.replay_resources}
        self.assertEqual(shell_allocations(trace["steps"][:1]), {})
        self.assertEqual(shell_allocations(trace["steps"])[1][1], path)
        with replay_box(self.task, trace, 3) as box:
            new = Session(self.task, Scripted(), box)
            self.assertIsNone(replay(new, trace, 3))
            self.assertEqual(new.steps[2]["tool_output"], "marker")
            self.assertEqual(new.steps, trace["steps"])

    def test_execution_error_is_returned_privately_then_only_working_edit_is_kept(self):
        from unittest.mock import Mock
        from native import messages_before

        tools_model = Scripted()
        with fresh_box(self.task, "actor") as box:
            old = Session(self.task, tools_model, box)
            old.step(tool("str_replace_editor", {"command":"view", "path":NAME}))
            old.step(tool("finish", {}))
            source={**old.snapshot("fixture"),"id":"base","original":"base"}

        model = Mock()
        model.flash = FLASH
        model.diagnose.return_value = json.dumps({"error_step":2, "error_analysis":"early submit",
                                                 "error_reason":"unfinished", "suggested_action":"edit the observed function"})
        model.audit.return_value = audit_text("The proposal follows the observed file.", "Natural Continuation")
        proposals = [edit("MISSING_PRIVATE_ATTEMPT", "return n"), edit("    return", "    yield"),
                     edit("return n", "return n + 1")]
        received = []
        def correct(payload, schemas):
            received.append(payload.get("execution_feedback"))
            return proposals[len(received) - 1]
        def act(messages, tools):
            self.assertNotIn("MISSING_PRIVATE_ATTEMPT", json.dumps(messages))
            self.assertNotIn("execution_feedback", json.dumps(messages))
            return tool("finish", {})
        model.correct.side_effect = correct
        model.action.side_effect = act
        result = repair_round(self.task, model, source, None, "exec_checked", fresh_box)
        self.assertEqual(result["status"], "recovered")
        self.assertEqual(model.action.call_count, 1)
        self.assertEqual([x["execution_check"]["accepted"] for x in result["audit"]], [False,False,True])
        self.assertEqual([x["verdict"] for x in result["audit"]], ["NATURAL"]*3)
        first, second, accepted = [x["execution_check"] for x in result["audit"]]
        self.assertEqual((first["reason"],first["old_matches"],first["new_matches"]),("old_text_not_found",0,1))
        self.assertEqual((second["reason"],second["old_matches"]),("old_text_not_unique",2))
        self.assertEqual((accepted["changed_tree"],accepted["old_matches"]), (True,1))
        self.assertIsNone(received[0])
        self.assertEqual(received[1]["observed"]["reason"],first["reason"])
        self.assertEqual(received[2]["observed"]["old_matches"],2)
        self.assertEqual(len({x["before_tree"] for x in (first, second, accepted)}),1)
        for call in model.audit.call_args_list:
            self.assertEqual(set(call.args[0]), {"prefix", "proposed_step"})
        trace = result["trace"]
        self.assertEqual(trace["steps"][:1], source["steps"][:1])
        self.assertEqual(len(trace["steps"]),3)
        self.assertNotIn("MISSING_PRIVATE_ATTEMPT",json.dumps(messages_before(trace,3)))

    def test_execution_gate_allows_real_reads_and_rejects_noop_edits(self):
        from execution_check import check_execution
        from native import native_message
        with fresh_box(self.task, "actor") as box:
            session=Session(self.task, Scripted(), box)
            action=native_message(tool("str_replace_editor",{"command":"view","path":NAME}),session.tools,1)
            read_check=check_execution(session,self.task,action,box.initial_tree)
            self.assertTrue(read_check["accepted"])
            self.assertFalse(read_check["changed_tree"])
            same=native_message(edit("return n","return n"),session.tools,2)
            failed=check_execution(session,self.task,same,session.steps[-1]["tree"])
            self.assertFalse(failed["accepted"])
            self.assertFalse(failed["changed_tree"])
            self.assertEqual((failed["old_matches"],failed["new_matches"]),(1,1))

    def test_future_literal_temp_path_is_a_real_replayed_directory(self):
        from workflow import replay_box
        from replay_state import prefix_resources
        with fresh_box(self.task, "actor", replay_plan={}) as box:
            initial = Session(self.task, Scripted(), box)
            initial.step(tool("execute_bash", {"command": 'd=$(mktemp -d) && echo "$d"'}))
            path = initial.steps[0]["tool_output"].strip()
            self.assertRegex(path, r"^/tmp/tmp[.][a-zA-Z0-9]+$")
            initial.step(tool("execute_bash", {"command": "printf preserved > " + path + "/value"}))
            trace = {"header": initial.header, "tools": initial.tools, "steps": initial.steps,
                     "replay_resources": box.replay_resources}
        with replay_box(self.task, trace, 2) as recovered:
            session = Session(self.task, Scripted(), recovered)
            self.assertIsNone(replay(session, trace, 2))
            self.assertEqual(session.steps, trace["steps"])
            result = session.step(tool("execute_bash", {"command": "cat " + path + "/value"}))
            self.assertEqual(result["tool_output"], "preserved")
        with fresh_box(self.task, "actor", replay_plan=prefix_resources(trace, 1)) as occupied:
            occupied.call("tool", name="execute_bash", args={"command": "mkdir " + path + " && touch " + path + "/sentinel"})
            mismatch = replay(Session(self.task, Scripted(), occupied), trace, 1)
            self.assertEqual(mismatch["reason"], "prefix_replay_mismatch")
            self.assertEqual(occupied.call("tool", name="execute_bash", args={"command":"test -f "+path+"/sentinel"})["rc"],0)

    def test_collection_repair_controls_and_export(self):
        results = self.folder / "results"
        runs = results / "offline" / "cases" / self.task.id
        excluded = self.folder / "excluded.json"
        save(excluded, {g: ["held/out"] for g in ("verified", "multilingual", "pro")})
        args = SimpleNamespace(run="offline", task=str(self.path), excluded_repos=str(excluded), method="enhanced")
        models = Scripted()
        with patch.object(cli, "RESULTS", results), patch("models.Models", return_value=models):
            summary = cli.collect_case(args)
            exported = cli.export(args)
            self.assertEqual(exported["counts"], {"Solved": 0, "Recovered": 2, "Unrepaired": 2, "Resampled": 1})
            self.assertEqual(cli.collect_case(args), summary)
            self.assertEqual(cli.export(args), exported)
        self.assertEqual(summary["sets"], {"Solved": [], "Recovered": ["repair1_round2", "repair2_round1"],
                                          "Unrepaired": ["base", "base"], "Resampled": ["resample1"]})
        self.assertEqual(models.starts, 5)
        self.assertEqual(models.diagnoses, [(3, False), (4, True), (3, False)])
        self.assertEqual(models.audits, 4)
        first = read(runs / "repair1_round1.json")
        self.assertEqual([x["verdict"] for x in first["audit"]], ["JUMP", "NATURAL"])
        self.assertFalse(first["trace"]["score"]["passed"])
        final = read(runs / "repair1_round2.json")
        self.assertEqual(final["trace"]["steps"][:3], first["trace"]["steps"][:3])
        self.assertEqual(final["trace"]["parent"], "repair1_round1")
        controls = read(runs / "controls.json")
        self.assertEqual([controls["base"]["tests"][t]["code"] for t in ("increment", "echo")], [1, 0])
        self.assertTrue(controls["gold"]["passed"])
        for group, expected in summary["sets"].items():
            rows = list(examples(runs, group))
            self.assertEqual(len(rows), len(expected))
            models.public(rows)
            for row in rows:
                calls = [msg["tool_calls"][0] for msg in row["messages"] if msg["role"] == "assistant"]
                self.assertEqual(calls[-1]["function"]["name"], "finish")
                self.assertTrue(all(isinstance(c["function"]["arguments"], dict) for c in calls))
        self.assertEqual([r["paired_recovery"] for r in examples(runs, "Unrepaired")], summary["sets"]["Recovered"])
        calls = (models.starts, models.corrections, models.audits)
        collect(self.task, models, runs, method="enhanced")
        self.assertEqual((models.starts, models.corrections, models.audits), calls)

    def test_scope_replay_and_total_budget(self):
        m = Scripted()
        with fresh_box(self.task, "actor", replay_plan={}) as box:
            session = Session(self.task, m, box)
            step = session.step(tool("execute_bash", {"command": "pwd"}))
            base_tree = step["tree"]
            session.step(edit("return n", "return n + 1"))
            self.assertTrue(box.call("scope", before=base_tree)["ok"])
            session.step(edit("return text", "return text.upper()"))
            self.assertFalse(box.call("scope", before=base_tree)["ok"])
            session.step(tool("execute_bash", {"command": "touch second.txt"}))
            self.assertEqual(box.call("scope", before=base_tree)["files"], 2)
            trace = {"header": session.header, "tools": session.tools, "steps": [step], "replay_resources":box.replay_resources}
        with fresh_box(self.task, "actor", replay_plan={}) as box, patch("native.MAX_STEPS", 2):
            session = Session(self.task, m, box)
            self.assertIsNone(replay(session, trace, 1))
            session.step(edit("return n", "return n + 1"))
            saved = session.rollout()
            self.assertEqual((saved["stop"], len(saved["steps"]), m.starts), ("step_limit", 2, 0))
        self.assertEqual(stable_observation({"content":"1 passed in 0.25s"}), stable_observation({"content":"1 passed in 0.33s"}))
        self.assertNotEqual(stable_observation({"content":"answer 1.25"}), stable_observation({"content":"answer 1.33"}))
        with fresh_box(self.task, "actor", replay_plan={}) as box:
            trace["steps"][0] = {**step, "tree": "0" * 40}
            self.assertEqual(replay(Session(self.task, m, box), trace, 1)["reason"], "prefix_replay_mismatch")

    def test_timing_only_replay_keeps_historical_observation(self):
        with fresh_box(self.task, "actor", replay_plan={}) as box:
            session = Session(self.task, Scripted(), box)
            step = session.step(tool("execute_bash", {"command": "echo '1 passed in 0.21s'"}))
            step["tool_output"] = step["tool_output"].replace("0.21s", "0.11s")
            step["observation"]["content"] = step["observation"]["content"].replace("0.21s", "0.11s")
            trace = {"header": session.header, "tools": session.tools, "steps": [step], "replay_resources":box.replay_resources}
            new = Session(self.task, Scripted(), box)
            self.assertIsNone(replay(new, trace, 1))
            self.assertEqual(new.visible()[-1], step["observation"])
            self.assertEqual(len(new.replay_notes), 1)

    def test_verified_prefix_is_kept_once_before_any_correction(self):
        from unittest.mock import Mock
        from verify import grade as native_grade
        with fresh_box(self.task,"actor") as box:
            session=Session(self.task,Scripted(),box)
            session.step(tool("str_replace_editor",{"command":"view","path":NAME}))
            session.step(edit("return n","return n + 1"))
            session.step(edit("return n + 1","return n"))
            source={**session.snapshot("fixture"),"id":"base","original":"base"}
        models=Mock();models.flash=FLASH
        models.diagnose.return_value=json.dumps({"error_step":3,"error_analysis":"reversed edit","error_reason":"undo","suggested_action":"review"})
        dest=self.folder/"successful_checkpoints"
        with patch("retention.grade", wraps=native_grade) as grade_call:
            first=repair_round(self.task,models,source,None,"branch1",fresh_box,prefix_directory=dest)
            second=repair_round(self.task,models,source,None,"branch2",fresh_box,prefix_directory=dest)
        self.assertEqual((first["status"],second["status"]),("verified_prefix","verified_prefix"))
        self.assertEqual(first["checkpoint"],second["checkpoint"])
        self.assertEqual(grade_call.call_count,1)
        for method in (models.action,models.correct,models.audit):method.assert_not_called()
        data=read(ROOT/first["checkpoint"]["directory"]/"trajectory.json")
        self.assertTrue(data["score"]["passed"])
        self.assertEqual((data["stop"],data["steps"]),("verified_prefix",source["steps"][:2]))
        self.assertIsNotNone(data["steps"][-1]["observation"])

    def test_failed_prefix_proceeds_to_real_repair(self):
        from unittest.mock import Mock
        with fresh_box(self.task,"actor") as box:
            session=Session(self.task,Scripted(),box)
            session.step(tool("str_replace_editor",{"command":"view","path":NAME}))
            session.step(tool("finish",{}))
            source={**session.snapshot("fixture"),"id":"base","original":"base"}
        models=Mock();models.flash=FLASH
        models.diagnose.return_value=json.dumps({"error_step":2,"error_analysis":"early submit","error_reason":"unfinished","suggested_action":"fix"})
        models.correct.return_value=edit("return n","return n + 1")
        models.audit.return_value=audit_text("The prefix contains the affected function.","Natural Continuation")
        models.action.return_value=tool("finish",{})
        directory=self.folder/"failed_checkpoints"
        not_yet_seen={"source_step":3,"argv":["echo","not-yet"],"passed_lines":["not-yet"]}
        result=repair_round(self.task,models,source,None,"round1",fresh_box,prefix_directory=directory,
                            public_check=not_yet_seen,watch_directory=self.folder/"unobserved_public_check")
        self.assertFalse(result["audit"][-1]["public_watch_enabled"])
        self.assertFalse((self.folder/"unobserved_public_check"/"checks.json").exists())
        self.assertEqual(result["status"],"recovered")
        receipt=next(directory.glob("*/receipt.json"))
        self.assertFalse(read(receipt)["passed"]);self.assertFalse((receipt.parent/"trajectory.json").exists())
        models.correct.assert_called_once()

    def test_public_results_are_checked_outside_the_displayed_log_tail(self):
        with fresh_box(self.task, "verify") as box:
            seen=box.call("test", argv=["/usr/bin/python3","-c","print('first public pass');print('z'*5500)"],
                          pass_lines=["first public pass","absent public result"])
        self.assertEqual(seen["code"],0)
        self.assertGreater(seen["log_bytes"],4000)
        self.assertNotIn("first public pass",seen["log"])
        self.assertEqual(seen["missing_passing_markers"],["absent public result"])

    def test_public_regression_feedback_uses_observed_tests_and_replays(self):
        import shlex
        from retention import PublicRegressionWatch, evidenced_public_check
        from native import messages_before
        from workflow import replay_box
        argv=["/usr/bin/python3","-c","from count import next_value; ok=next_value(1)==2; print('public_ok' if ok else 'public_failed'); raise SystemExit(0 if ok else 1)"]
        spec={"source_step":2,"argv":argv,"passed_lines":["public_ok"]}
        with fresh_box(self.task,"actor") as box:
            session=Session(self.task,Scripted(),box)
            session.step(edit("return n","return n + 1"))
            session.step(tool("execute_bash",{"command":shlex.join(argv)}))
            source=session.snapshot("recorded")
            with self.assertRaises(ValueError):
                evidenced_public_check(source,2,{**spec,"argv":["/usr/bin/python3","private_oracle_check.py"]})
            with self.assertRaises(ValueError):
                evidenced_public_check(source,2,{**spec,"passed_lines":["never_observed"]})
            watch=PublicRegressionWatch(self.task,source,2,spec,self.folder/"public_watch")
            self.assertTrue(watch.attach(session))
            session.step(edit("return n + 1","return n"))
            self.assertFalse(watch.events[-1]["passed"])
            self.assertIn("public_failed",session.visible()[-1]["content"])
            session.step(edit("return n","return n + 1"))
            self.assertTrue(watch.events[-1]["passed"])
            session.step(tool("finish",{}))
            trace=session.snapshot("finish")
            self.assertEqual([e["after_step"] for e in trace["public_notices"]],[2,3,4])
            self.assertNotIn("private_oracle_check",str(trace["public_notices"]))
        with replay_box(self.task,trace,4) as box:
            other=Session(self.task,Scripted(),box)
            self.assertIsNone(replay(other,trace,4))
            self.assertEqual(other.public_notices,trace["public_notices"])
            self.assertEqual([m["content"] for m in messages_before(trace,4) if m["role"]=="user"],
                             [m["content"] for m in other.visible() if m["role"]=="user"])

    def test_state_receipts_capture_nested_allocations_and_rebuild_a_prefix(self):
        from replay_contract import FORMAT, checked_contract, restore_code_state
        from workflow import replay_box
        with fresh_box(self.task,"actor") as box:
            session=Session(self.task,Scripted(),box)
            session.step(tool("execute_bash",{"command":"mkdir work && cd work && umask 027 && export MARK=actual && d=$(mktemp -d -p /tmp replay.XXXXXX) && f=$(mktemp -p \"$d\" entry.XXXXXX) && printf original > \"$f\""}))
            session.step(tool("execute_bash",{"command":"cat \"$f\" && printf '\\n' && printf first > tracked.txt"}))
            session.add_public_notice("public_test","[Public test check] This is a recorded fixture.")
            session.step(tool("execute_bash",{"command":"printf second > tracked.txt && printf '%s' \"$MARK\""}))
            trace=session.snapshot("step_limit")
        self.assertEqual(trace["replay_format"],FORMAT)
        evidence=checked_contract(trace,self.task,3)
        self.assertEqual(len(evidence["records"][0]["state"]["allocations"]),2)
        self.assertTrue(evidence["records"][1]["state"]["writable_layer"]["complete"])
        self.assertNotEqual(evidence["records"][1]["patch"]["sha256"],evidence["records"][2]["patch"]["sha256"])
        patch,tree=restore_code_state(self.task,trace,2,fresh_box)
        self.assertIn("+first",patch);self.assertEqual(tree,trace["steps"][1]["tree"])
        with replay_box(self.task,trace,3) as box:
            fresh=Session(self.task,Scripted(),box)
            self.assertIsNone(replay(fresh,trace,3))
            self.assertEqual(fresh.public_notices,trace["public_notices"])
            self.assertEqual(fresh.steps,trace["steps"])
            self.assertIsNotNone(checked_contract(fresh.snapshot("step_limit"),self.task,3))

    def test_corrupt_or_removed_new_contract_and_notices_are_rejected(self):
        from replay_contract import checked_contract
        import copy
        with fresh_box(self.task,"actor") as box:
            s=Session(self.task,Scripted(),box)
            s.step(tool("execute_bash",{"command":"printf ok"}))
            s.add_public_notice("public_test","[Public test check] Observed success.")
            trace=s.snapshot("fixture")
        for mode in ("receipt","notice","missing","downgrade"):
            with self.subTest(mode=mode):
                bad=copy.deepcopy(trace)
                if mode=="receipt":bad["replay_contract"]["records"][0]["status"]["exit_code"]=17
                if mode=="notice":bad["public_notices"][0]["message"]["content"]="a different message"
                if mode in ("missing","downgrade"):
                    del bad["replay_contract"]
                    if mode=="downgrade":bad.pop("replay_format")
                with self.assertRaises(ValueError):checked_contract(bad,self.task,1)

    def test_identical_visible_output_cannot_hide_changed_state(self):
        from workflow import replay_box
        cases={
            "temporary_contents_changed":"head -c 16 /dev/urandom > /tmp/replay-state-probe && printf identical",
            "shell_state_changed":"export UNPRINTED_STATE=$(cat /proc/sys/kernel/random/uuid); printf identical",
            "writable_layer_changed":"printf '\\nignored-probe\\n' >> .git/info/exclude && head -c 16 /dev/urandom > ignored-probe && printf identical",
            "clipped_stream_changed":"/usr/bin/python3 -B -c \"import os; print('a'*35000+os.urandom(20).hex()+'z'*35000)\"",
        }
        for reason,cmd in cases.items():
            with self.subTest(reason=reason):
                with fresh_box(self.task,"actor") as box:
                    s=Session(self.task,Scripted(),box);s.step(tool("execute_bash",{"command":cmd}));trace=s.snapshot("fixture")
                with replay_box(self.task,trace,1) as box:
                    other=Session(self.task,Scripted(),box);issue=replay(other,trace,1,allow_recorded_files=False)
                    self.assertIsNotNone(issue)
                    self.assertEqual((issue["reason"],issue["step"]),(reason,1))
                    self.assertEqual(other.steps[0]["tree"],trace["steps"][0]["tree"])
                    self.assertEqual(other.steps[0]["observation"],trace["steps"][0]["observation"])

    def test_live_background_process_is_code_only(self):
        from workflow import replay_box
        from replay_contract import restore_code_state
        with fresh_box(self.task,"actor") as box:
            s=Session(self.task,Scripted(),box)
            s.step(tool("execute_bash",{"command":"printf draft > result.txt; sleep 60 </dev/null >/dev/null 2>&1 &"}))
            trace=s.snapshot("fixture")
            box.call("tool",name="execute_bash",args={"command":"kill \"$!\"; wait \"$!\" 2>/dev/null; true"})
        with replay_box(self.task,trace,1) as box:
            fresh=Session(self.task,Scripted(),box)
            self.assertEqual(replay(fresh,trace,1)["reason"],"live_or_unobserved_session")
            self.assertEqual(fresh.steps,[])
        patch,tree=restore_code_state(self.task,trace,1,fresh_box)
        self.assertIn("+draft",patch);self.assertEqual(tree,trace["steps"][0]["tree"])

    def test_recorded_small_ignored_file_can_be_restored_as_real_bytes(self):
        from workflow import replay_box
        with fresh_box(self.task,"actor") as box:
            s=Session(self.task,Scripted(),box)
            s.step(tool("execute_bash",{"command":"printf '\\nignored-token\\n' >> .git/info/exclude; head -c 16 /dev/urandom > ignored-token; printf ready"}))
            s.step(tool("execute_bash",{"command":"sha256sum ignored-token"}))
            trace=s.snapshot("fixture")
        with replay_box(self.task,trace,2) as box:
            other=Session(self.task,Scripted(),box)
            self.assertIsNone(replay(other,trace,2))
            self.assertEqual(other.steps[1]["tool_output"],trace["steps"][1]["tool_output"])
            restored=[x for x in other.replay_notes if x["kind"]=="restored_recorded_data"]
            self.assertEqual(restored[0]["step"],1)
            self.assertIn("testbed/ignored-token",restored[0]["paths"])

    def test_verified_code_only_does_not_become_a_training_trajectory(self):
        from workflow import checkpoint_prefix
        with fresh_box(self.task,"actor") as box:
            s=Session(self.task,Scripted(),box)
            s.step(edit("return n","return n + 1"))
            s.step(tool("execute_bash",{"command":"sleep 60 </dev/null >/dev/null 2>&1 &"}))
            trace={**s.snapshot("fixture"),"id":"base","original":"base"}
            box.call("tool",name="execute_bash",args={"command":'kill "$!"; wait "$!" 2>/dev/null; true'})
        receipt=checkpoint_prefix(self.task,trace,2,self.folder/"only-code-verified")
        self.assertEqual(receipt["kind"],"code_only")
        self.assertEqual(receipt["replay_mismatch"]["reason"],"live_or_unobserved_session")
        self.assertTrue(receipt["passed"])
        self.assertFalse((ROOT/receipt["directory"]/"trajectory.json").exists())

    def test_new_ephemeral_files_are_restored_by_checkpoint_without_following_a_guessed_name(self):
        from workflow import replay_box
        cmd=("printf '\\n.ephemeral/\\n' >> .git/info/exclude; mkdir .ephemeral; "
             "/usr/bin/python3 -B -c \"import os,pathlib;p=pathlib.Path('.ephemeral')/os.urandom(12).hex();p.write_text('snapshot')\"; printf ready")
        with fresh_box(self.task,"actor") as box:
            s=Session(self.task,Scripted(),box);s.step(tool("execute_bash",{"command":cmd}))
            s.step(tool("execute_bash",{"command":"ls .ephemeral; cat .ephemeral/*"}))
            trace=s.snapshot("fixture")
        with replay_box(self.task,trace,2) as box:
            other=Session(self.task,Scripted(),box);self.assertIsNone(replay(other,trace,2))
            self.assertEqual(other.steps[1]["tool_output"], trace["steps"][1]["tool_output"])
            note=next(r for r in other.replay_notes if r["kind"]=="restored_recorded_data")
            self.assertEqual(sorted(r["operation"] for r in note["operations"]),["create","remove"])

    def test_image_entrypoint_data_is_restored_before_reading(self):
        from dataclasses import replace
        from workflow import replay_box
        task=replace(self.task,image_config={"entrypoint":["/bin/sh","-c",
                    'cat /proc/sys/kernel/random/uuid > /root/replay-startup.log; exec "$@"',"replay-entrypoint"]})
        with fresh_box(task,"actor") as box:
            s=Session(task,Scripted(),box);s.step(tool("execute_bash",{"command":"cat /root/replay-startup.log"}))
            trace=s.snapshot("fixture")
        with replay_box(task,trace,1) as box:
            other=Session(task,Scripted(),box);self.assertIsNone(replay(other,trace,1))
            self.assertEqual(other.steps[0]["tool_output"],trace["steps"][0]["tool_output"])
            self.assertTrue(any(r["kind"]=="restored_bootstrap_data" for r in other.replay_notes))

    def test_a_changed_program_value_does_not_become_an_equivalent_report(self):
        from workflow import replay_box
        with fresh_box(self.task,"actor") as box:
            s=Session(self.task,Scripted(),box);s.step(tool("execute_bash",{"command":"cat /proc/sys/kernel/random/uuid"}))
            trace=s.snapshot("fixture")
        with replay_box(self.task,trace,1) as box:
            other=Session(self.task,Scripted(),box);detail=replay(other,trace,1)
            self.assertEqual((detail["reason"],detail["step"]),("prefix_replay_mismatch",1))
            self.assertNotEqual(other.steps[0]["observation"],trace["steps"][0]["observation"])

    def test_optin_python_seed_has_independent_rollouts_and_repeatable_substreams(self):
        import os
        from workflow import replay_box
        command="/usr/bin/python3 -c 'import random;print(random.getrandbits(128))'"
        with patch.dict(os.environ,{"TRAJFIX_REPLAY_PYTHON_RNG":"1"}):
            with fresh_box(self.task,"actor") as box:
                s=Session(self.task,Scripted(),box)
                row=s.step(tool("execute_bash",{"command":command+" && "+command}))
                values=row["tool_output"].splitlines()
                self.assertEqual(len(values),2);self.assertNotEqual(*values)
                trace=s.snapshot("fixture")
            with fresh_box(self.task,"actor") as other:
                self.assertNotEqual(other.replay_resources["python_rng"],trace["replay_resources"]["python_rng"])
        state=trace["replay_contract"]["records"][0]["state"]
        self.assertEqual(sum(state["python_seed_calls"].values()),2)
        with replay_box(self.task,trace,1) as box:
            other=Session(self.task,Scripted(),box)
            self.assertIsNone(replay(other,trace,1))
            self.assertEqual(other.steps[0]["tool_output"],row["tool_output"])

    def test_clean_shell_exit_is_a_restorable_boundary(self):
        from workflow import replay_box
        with fresh_box(self.task,"actor") as box:
            s=Session(self.task,Scripted(),box)
            s.step(tool("execute_bash",{"command":"echo exited-file >> .git/info/exclude; head -c 16 /dev/urandom > exited-file; printf before-exit; exit 3"}))
            s.step(tool("execute_bash",{"command":"sha256sum exited-file; printf new-shell"}))
            trace=s.snapshot("fixture")
        shell=trace["replay_contract"]["records"][0]["state"]["shell"]
        self.assertTrue(shell["quiescent"]);self.assertEqual(shell["exited"],3)
        with replay_box(self.task,trace,2) as box:
            other=Session(self.task,Scripted(),box);self.assertIsNone(replay(other,trace,2))

    def test_collection_inventory_detects_a_stripped_state_format(self):
        from replay_contract import collection_inventory,verify_inventory
        from task import digest,save
        folder=self.folder/"inventory";folder.mkdir()
        save(folder/"base.json",{"steps":[],"replay_format":"openhands-state-v2","replay_contract":{"version":"openhands-state-v2"}})
        inventory=collection_inventory(folder);save(folder/"replay_inventory.json",inventory)
        summary={"replay_inventory_sha256":digest(inventory)}
        verify_inventory(folder,summary)
        save(folder/"base.json",{"steps":[]})
        with self.assertRaises(ValueError):verify_inventory(folder,summary)

    def test_display_metadata_keeps_real_test_values(self):
        from workflow import stable_observation
        def norm(text,cmd):return stable_observation({"content":text},cmd)["content"]
        cargo="    Finished "+chr(96)+"test"+chr(96)+" profile [unoptimized] target(s) in "
        self.assertEqual(norm(cargo+"25.1s","cargo test"),norm(cargo+"1m 31s","cargo test"))
        self.assertNotEqual(norm("tensor([[0.125]])","python"),norm("tensor([[0.126]])","python"))
        a="self = <package.SGD object at 0xabc>, another = <package.SGD object at 0xabc>"
        self.assertEqual(norm(a,"pytest"),norm(a.replace("0xabc","0xdef"),"pytest"))
        self.assertNotEqual(norm(a,"pytest"),norm(a.replace("0xabc","0xdef",1),"pytest"))
        self.assertNotEqual(norm("assert 0xabc == 5","pytest"),norm("assert 0xdef == 5","pytest"))

    def test_stable_build_profile_belongs_to_the_actor_only(self):
        import os
        from workflow import replay_box
        with patch.dict(os.environ,{"TRAJFIX_REPLAY_STABLE_BUILD":"1"}):
            with fresh_box(self.task,"actor") as box:
                s=Session(self.task,Scripted(),box)
                s.step(tool("execute_bash",{"command":'printf "%s|%s|%s" "$CARGO_INCREMENTAL" "$RUST_TEST_THREADS" "$SOURCE_DATE_EPOCH"'}))
                trace=s.snapshot("fixture")
            with fresh_box(self.task,"verify") as box:
                v=box.call("test",argv=["/bin/sh","-c",'printf "%s|%s" "$CARGO_INCREMENTAL" "$RUST_TEST_THREADS"'])
            self.assertEqual(v["log"],"|")
        self.assertRegex(trace["steps"][0]["tool_output"],r"^0[|]1[|][0-9]+$")
        self.assertEqual(trace["replay_resources"]["stable_build"],"source-date-serial-rust-v1")
        with replay_box(self.task,trace,1) as box:
            s=Session(self.task,Scripted(),box)
            self.assertIsNone(replay(s,trace,1))

    def test_initial_success_skips_repair_and_resampling(self):
        models = Scripted()
        models.starts = 1
        output = self.folder / "direct"
        result = collect(self.task, models, output)
        self.assertEqual(result["sets"], {"Solved": ["base"], "Recovered": [], "Unrepaired": [], "Resampled": []})
        self.assertEqual((models.starts, models.corrections, models.audits), (2, 0, 0))
        self.assertEqual(list(examples(output, "Solved"))[0]["stop"], "finish")

    def test_ten_rejected_proposals_do_not_start_a_continuation(self):
        source = {"id":"base", "original":"base", "header":[], "replay_resources":actor_resources({}), "steps":[{"action":tool("finish",{}), "observation":None}],
                  "tools":[{"type":"function","function":{"name":"finish","parameters":{"type":"object","properties":{}}}}]}
        m = Scripted()
        def diag(_):
            return json.dumps(dict(error_step=1, error_analysis="Missing inspection.", error_reason="Premature finish.",
                                   suggested_action="Inspect the source."))
        def correction(_, tools):
            return tool("finish", {})
        def reject(_):
            m.audits += 1
            return audit_text("The prior steps did not establish that diagnosis.", "Reasoning Jump")
        m.diagnose, m.correct, m.audit = diag, correction, reject
        result = repair_round(self.task, m, source, None, "repair1_round1",
                              lambda *a: self.fail("A rejected action opened a sandbox"))
        self.assertEqual((m.audits, result["status"]), (10, "no_admissible_step"))

    def test_request_models_and_native_protocol_offline(self):
        import httpx
        import os
        from openai import OpenAI
        from models import Models
        from task import FLASH, PRO
        requests = []
        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            message = tool("finish", {}) if "tools" in body else {"role": "assistant", "content": audit_text("Consistent with the public prefix.", "Natural Continuation")}
            if "available_tools" in body["messages"][-1]["content"]:
                public = {"step_number":1, "reasoning":"The prefix supports inspection.",
                          "tool_call":{"name":"finish", "arguments":{}}, "rationale":"PRIVATE_RATIONALE"}
                message = {"role":"assistant", "content":json.dumps(public), "reasoning_content":"PRIVATE_SCRATCH"}
            if "tools" in body:
                message["tool_calls"][0]["id"] = "mock"
                message["reasoning_content"] = "An observed completion."
            return httpx.Response(200, json={"id": "offline", "object": "chat.completion", "created": 1,
                                            "model": body["model"], "choices": [{"index": 0, "message": message,
                                            "finish_reason": "tool_calls" if "tools" in body else "stop"}]})
        def client(**kwargs):
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))
        env = {"TRAJFIX_TEACHER_MODEL": FLASH, "TRAJFIX_AUDITOR_MODEL": PRO,
               "TRAJFIX_TEACHER_API_KEY": "offline", "TRAJFIX_TEACHER_BASE_URL": "https://offline.invalid/v1"}
        with patch.dict(os.environ, env), patch("models.OpenAI", side_effect=client):
            models = Models()
            schema = [{"type":"function", "function":{"name":"finish","parameters":{"type":"object","properties":{}}}}]
            self.assertTrue(models.action([{"role":"user","content":"fixture"}], schema)["tool_calls"])
            models.diagnose({"reference_patch":"PRIVATE_TEST", "test_patch":"PRIVATE_CHECK"})
            proposal = models.correct({"prefix":[], "step":1, "error_reason":"PRIVATE_DIAG"}, schema)
            self.assertEqual(proposal["reasoning_content"], "The prefix supports inspection.")
            self.assertNotIn("PRIVATE_", json.dumps(proposal))
            models.audit({"prefix":[], "proposed_step":tool("finish",{})})
            self.assertEqual([q["model"] for q in requests], [FLASH, FLASH, FLASH, PRO])
            self.assertTrue(all((q["temperature"], q["top_p"], q["max_tokens"]) == (1.0, .95, 32768) for q in requests))
            self.assertNotIn("PRIVATE_", json.dumps(requests[-1]))
            models.actor.close()
            models.auditor.close()

    def test_repository_exclusion(self):
        with self.assertRaisesRegex(ValueError, "Evaluation repository"):
            Task.load(self.path, {"offline/example"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
