"""Offline checks for prompt selection, including repairs of legacy archives."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

from task import Task, LEGACY_SUBMISSION_RULE, SUBMISSION_RULE, digest, require_submission_rule
from replay_contract import FORMAT, checked_contract, row_identity, task_key
from paper_repair import original_failure
from models import Models
import cli


class SubmissionPolicy(TestCase):
    def setUp(self):
        self.task = Task("p__x-1", "p/x", "1"*40, "Example: " + LEGACY_SUBMISSION_RULE,
                         [], "fix", "test", {}, {}, "sample-digest")
        self.legacy = replace(self.task, submission_rule=LEGACY_SUBMISSION_RULE)
        h = [{"role": "system", "content": "instructions"},
             {"role": "user", "content": self.legacy.public_prompt()}]
        step = {"action": {"role": "assistant"}, "observation": None, "tree": "2"*40}
        self.trace = dict(header=h, tools=[], steps=[step], id="base", parent=None, original="base",
                          stop="finish", score={"passed": False})

    def test_fresh_prompt_and_protocol(self):
        self.assertEqual(cli.protocol()["submission_rule"], SUBMISSION_RULE)
        self.assertIn(SUBMISSION_RULE, self.task.public_prompt())
        self.assertIn("every response must include at least one tool call", SUBMISSION_RULE.lower())
        self.assertIn("must call the finish tool", SUBMISSION_RULE)
        self.assertIn("plain-text response alone", SUBMISSION_RULE)

    def test_source_normalization_is_local_and_idempotent(self):
        original = deepcopy(self.trace)
        with patch("paper_repair.require_isolated_trace") as verify:
            base = original_failure(self.task, self.trace)
            verify.assert_called_once_with(self.trace)
        self.assertEqual(self.trace, original)
        self.assertEqual(base["header"][1]["content"], self.task.public_prompt())
        self.assertEqual(base["header"][0], original["header"][0])
        self.assertEqual(base["steps"], original["steps"])
        self.assertEqual(base["score"], original["score"])
        self.assertEqual(base["prompt_migration"]["source_header_sha256"], digest(original["header"]))
        self.assertIs(self.task.experiment_trace(base), base)
        self.assertEqual(self.task.for_replay(base), self.task)
        require_submission_rule(base["header"])

    def test_historical_audit_retains_archived_prompt(self):
        self.assertEqual(self.task.for_replay(self.trace), self.legacy)
        self.assertEqual(self.legacy.public_prompt(), self.trace["header"][1]["content"])

    def test_unrelated_prompt_changes_rejected(self):
        self.trace["header"][1]["content"] += " Additional unverified text."
        with self.assertRaises(ValueError):
            self.task.experiment_trace(self.trace)

    def test_guard_blocks_legacy_network_request(self):
        m = Models.__new__(Models)
        m.flash = 'unused'
        m.actor = Mock()
        with self.assertRaisesRegex(ValueError, "current submission rule"):
            m.action(self.trace["header"], [])
        m.actor.chat.completions.create.assert_not_called()

    def test_sealed_trace_validated_before_deriving_a_new_view(self):
        trace = self.trace
        ident = dict(task_key(self.task), header=digest(trace["header"]), tools=digest([]),
                     resources=digest(None))
        data = dict(public=row_identity(trace["steps"][0]), notices=[])
        link = digest([digest([FORMAT,ident]), data])
        trace["replay_format"] = FORMAT
        trace["replay_contract"] = dict(version=FORMAT,identity=ident,
                                        records=[dict(data,link=link)],last_link=link)
        old = deepcopy(trace)
        updated = self.task.experiment_trace(trace)
        self.assertEqual(trace,old)
        parent = checked_contract(trace,self.legacy,1)
        child = checked_contract(updated,self.task,1)
        self.assertEqual(child["identity"]["parent_last_link"],parent["last_link"])
        self.assertNotEqual(parent["last_link"],child["last_link"])
        trace["steps"][0]["tree"] = "f"*40
        with self.assertRaises(ValueError):
            self.task.experiment_trace(trace)
