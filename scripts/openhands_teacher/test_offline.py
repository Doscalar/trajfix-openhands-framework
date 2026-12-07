"""Offline acceptance test. All task files, scores and example exports live in one temporary directory."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from box import fresh_box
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
        source = {"id": "base", "header": [], "steps": [{"action": step}], "tools": schema}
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
        source = {"id": "base", "header": [], "steps": [{"action": tool("finish", {}), "observation": None}],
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

    def test_collection_repair_controls_and_export(self):
        results = self.folder / "results"
        runs = results / "offline" / "cases" / self.task.id
        excluded = self.folder / "excluded.json"
        save(excluded, {g: ["held/out"] for g in ("verified", "multilingual", "pro")})
        args = SimpleNamespace(run="offline", task=str(self.path), excluded_repos=str(excluded))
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
        collect(self.task, models, runs)
        self.assertEqual((models.starts, models.corrections, models.audits), calls)

    def test_scope_replay_and_total_budget(self):
        m = Scripted()
        with fresh_box(self.task, "actor") as box:
            session = Session(self.task, m, box)
            step = session.step(tool("execute_bash", {"command": "pwd"}))
            base_tree = step["tree"]
            session.step(edit("return n", "return n + 1"))
            self.assertTrue(box.call("scope", before=base_tree)["ok"])
            session.step(edit("return text", "return text.upper()"))
            self.assertFalse(box.call("scope", before=base_tree)["ok"])
            session.step(tool("execute_bash", {"command": "touch second.txt"}))
            self.assertEqual(box.call("scope", before=base_tree)["files"], 2)
            trace = {"header": session.header, "tools": session.tools, "steps": [step]}
        with fresh_box(self.task, "actor") as box, patch("native.MAX_STEPS", 2):
            session = Session(self.task, m, box)
            self.assertIsNone(replay(session, trace, 1))
            session.step(edit("return n", "return n + 1"))
            saved = session.rollout()
            self.assertEqual((saved["stop"], len(saved["steps"]), m.starts), ("step_limit", 2, 0))
        self.assertEqual(stable_observation({"content":"1 passed in 0.25s"}), stable_observation({"content":"1 passed in 0.33s"}))
        self.assertNotEqual(stable_observation({"content":"answer 1.25"}), stable_observation({"content":"answer 1.33"}))
        with fresh_box(self.task, "actor") as box:
            trace["steps"][0] = {**step, "tree": "0" * 40}
            self.assertEqual(replay(Session(self.task, m, box), trace, 1)["reason"], "prefix_replay_mismatch")

    def test_timing_only_replay_keeps_historical_observation(self):
        with fresh_box(self.task, "actor") as box:
            session = Session(self.task, Scripted(), box)
            step = session.step(tool("execute_bash", {"command": "echo '1 passed in 0.21s'"}))
            step["tool_output"] = step["tool_output"].replace("0.21s", "0.11s")
            step["observation"]["content"] = step["observation"]["content"].replace("0.21s", "0.11s")
            trace = {"header": session.header, "tools": session.tools, "steps": [step]}
            new = Session(self.task, Scripted(), box)
            self.assertIsNone(replay(new, trace, 1))
            self.assertEqual(new.visible()[-1], step["observation"])
            self.assertEqual(len(new.replay_notes), 1)

    def test_initial_success_skips_repair_and_resampling(self):
        models = Scripted()
        models.starts = 1
        output = self.folder / "direct"
        result = collect(self.task, models, output)
        self.assertEqual(result["sets"], {"Solved": ["base"], "Recovered": [], "Unrepaired": [], "Resampled": []})
        self.assertEqual((models.starts, models.corrections, models.audits), (2, 0, 0))
        self.assertEqual(list(examples(output, "Solved"))[0]["stop"], "finish")

    def test_ten_rejected_proposals_do_not_start_a_continuation(self):
        source = {"id":"base", "original":"base", "header":[], "steps":[{"action":tool("finish",{}), "observation":None}],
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
