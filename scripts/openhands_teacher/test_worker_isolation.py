"""Model-free checks of the worker boundary and clean replay admission."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import replay_state
from box import fresh_box, WorkerError
from paper_repair import original_failure, round_once
from replay_state import ISOLATION_PROFILE, actor_resources, prefix_resources
from task import RUNTIME, Task
from test_offline import make_task
from verify import grade


class WorkerIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=RUNTIME/"openhands_teacher")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder=Path(cls.tmp.name)
        cls.task=Task.load(make_task(cls.folder),set())
        # These emulate a dirty task image, independently of the files that the host binds.
        for dest in ("tests/test.patch","solution/gold.patch","logs/verifier/report.json","run/trajfix/worker.py"):
            path=cls.task.layers[0]/dest
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text("isolation-canary\n")

    def test_plain_and_journalled_actors_only_see_public_tools(self):
        for plan in ({},None):
            with self.subTest(plain=plan=={}), fresh_box(self.task,"actor",replay_plan=plan) as box:
                resp=box.call("tool",name="execute_bash",args={"command":
                    'for f in /tests/test.patch /solution/gold.patch /logs/verifier/report.json '
                    '/run/trajfix/worker.py /run/trajfix/verifier_worker.py /run/trajfix/function_scope.py '
                    '/run/trajfix/q3_inside.py /run/trajfix/site/openhands /run/trajfix/site/openhands_aci/indexing; '
                    'do test ! -r "$f" || exit 9; done; test -r /run/trajfix/actor_worker.py && test -r count.py'})
                self.assertEqual(resp["rc"],0,resp["content"])
                self.assertEqual(box.replay_resources["isolation_profile"],ISOLATION_PROFILE)
                initial=box.initial_tree
                write=box.call("tool",name="str_replace_editor",args={"command":"str_replace",
                    "path":"/testbed/count.py","old_str":"return n","new_str":"return n + 1"})
                self.assertEqual(write["rc"],0)
                self.assertNotEqual(write["tree"],initial)
                self.assertIn("+    return n + 1",box.call("export")["patch"])
                with self.assertRaises(WorkerError):
                    box.call("test",argv=["true"])

    def test_private_checks_run_on_the_other_checkout(self):
        with fresh_box(self.task,"verify") as box:
            result=box.call("test",argv=["/bin/sh","-c",
                "test -r /tests/test.patch && test -r /run/trajfix/verifier_worker.py && "
                "test -r /run/trajfix/function_scope.py && test ! -e /run/trajfix/actor_worker.py"])
            self.assertEqual(result["code"],0)
            with self.assertRaises(WorkerError):
                box.call("tool",name="execute_bash",args={"command":"pwd"})
        self.assertFalse(grade(self.task,"")["passed"])
        self.assertTrue(grade(self.task,self.task.gold)["passed"])

    def test_untrusted_history_is_rejected_before_any_model_or_sandbox(self):
        old={"id":"base","steps":[]}
        with self.assertRaisesRegex(ValueError,"comparison only"):
            prefix_resources(old,0)
        with self.assertRaisesRegex(ValueError,"comparison only"):
            original_failure(self.task,old)
        client=Mock();factory=Mock(side_effect=AssertionError("opened a legacy actor"))
        with self.assertRaisesRegex(ValueError,"comparison only"):
            round_once(self.task,client,old,None,"x",self.folder/"never-used",factory)
        self.assertEqual(client.mock_calls,[])
        factory.assert_not_called()

    def test_previously_registered_public_version_replays_only_from_the_isolated_archive(self):
        with tempfile.TemporaryDirectory(dir=self.folder) as td:
            tmp=Path(td);mix=tmp/"old-cache";approved=mix/ISOLATION_PROFILE
            installed=tmp/"actor.py";installed.write_text("public actor v1")
            with patch.object(replay_state,"ISOLATED_CACHE",approved), patch.dict(replay_state.SOURCES,{"actor_worker.py":installed}):
                first=actor_resources({})
                v1=first["sources"]["actor_worker.py"]
                installed.write_text("public actor v2")
                second=actor_resources({})
                self.assertNotEqual(v1,second["sources"]["actor_worker.py"])
                self.assertEqual(actor_resources(first)["sources"],first["sources"])
                self.assertEqual(replay_state.source_path("actor_worker.py",v1).read_text(),"public actor v1")
                mixed=b"old mixed worker with private fixture code"
                stamp=hashlib.sha256(mixed).hexdigest()
                archived=mix/stamp/"actor_worker.py";archived.parent.mkdir(parents=True);archived.write_bytes(mixed)
                with self.assertRaises(ValueError):
                    actor_resources({**first,"sources":{**first["sources"],"actor_worker.py":stamp}})
                with self.assertRaises(ValueError):
                    replay_state.archive_source("actor_worker.py",archived)

    def test_cached_mktemp_adapter_recovers_its_executable_bit(self):
        name = "actor_effects.py"
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp, patch.object(replay_state, "ISOLATED_CACHE", Path(tmp)):
            stamp = replay_state.archive_source(name, replay_state.SOURCES[name])
            archived = Path(tmp) / stamp / name
            archived.chmod(0o600)
            self.assertEqual(replay_state.source_path(name, stamp).stat().st_mode & 0o777, 0o700)
            archived.write_bytes(b"changed source")
            archived.chmod(0o600)
            with self.assertRaises(ValueError):
                replay_state.source_path(name, stamp)
            self.assertFalse(archived.stat().st_mode & 0o100)

    def test_relabeling_an_old_or_foreign_worker_cannot_authorize_a_mount(self):
        good=actor_resources({})
        bad={"worker.py":"f"*64,"q3_inside.py":"e"*64}
        for metadata in ({"sources":bad,"temps":{}},{**good,"sources":bad}):
            with self.assertRaises(ValueError):
                actor_resources(metadata)
        wrong=hashlib.sha256(Path(__file__).with_name("verifier_worker.py").read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            actor_resources({**good,"sources":{**good["sources"],"actor_worker.py":wrong}})
