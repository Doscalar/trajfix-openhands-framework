"""One immutable prepared image, a new overlay and no host network for every use."""
import json
import os
import select
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from task import ACTION_SECONDS, RUNTIME, SESSION_SECONDS


class Box:
    def __init__(self, process):
        self.p = process
        self.deadline = time.monotonic() + SESSION_SECONDS
        hello = self.receive(85)
        if not hello.get("ready"):
            raise RuntimeError("Isolated checkout did not initialize")
        self.initial_tree = hello["tree"]

    def receive(self, timeout):
        wait = min(timeout, self.deadline - time.monotonic())
        if wait <= 0 or not select.select([self.p.stdout], [], [], wait)[0]:
            raise TimeoutError("Isolated session or tool timed out")
        data = self.p.stdout.readline()
        if not data:
            raise RuntimeError("Isolated worker exited unexpectedly")
        data = json.loads(data)
        if "infrastructure_error" in data:
            raise RuntimeError(data["infrastructure_error"])
        return data

    def call(self, op, **fields):
        self.p.stdin.write(json.dumps({"op": op, **fields}, ensure_ascii=True).encode() + b"\n")
        self.p.stdin.flush()
        return self.receive(ACTION_SECONDS + 5)


@contextmanager
def fresh_box(task, mode):
    if mode not in ("actor", "verify"):
        raise ValueError(mode)
    parent = RUNTIME / "openhands_teacher" / "overlays"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        state = Path(directory)
        for name in ("upper", "work", "merged"):
            (state / name).mkdir()
        command = ["unshare", "--user", "--map-root-user", "--mount", "--net", "--fork", "--kill-child",
                   "bash", str(Path(__file__).with_name("isolate.sh")), ":".join(map(str, task.layers)),
                   str(state), mode, task.head]
        with (state / "worker.log").open("w+b") as log:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                    env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}, start_new_session=True)
            try:
                try:
                    box = Box(proc)
                except Exception as exc:
                    log.seek(0)
                    raise RuntimeError("Sandbox initialization failed: " + log.read()[-1600:].decode(errors="replace")) from exc
                yield box
            finally:
                try:
                    if proc.poll() is None:
                        proc.stdin.write(b'{"op":"close"}\n')
                        proc.stdin.flush()
                        proc.wait(timeout=4)
                except (OSError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                finally:
                    proc.wait()
                    proc.stdin.close()
                    proc.stdout.close()
