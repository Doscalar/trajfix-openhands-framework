"""Git checkout and JSON transport shared by the two sandbox processes."""
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile


class Repository:
    def __init__(self, head, workdir, native):
        self.head = head
        self.root = Path(workdir)
        status = ["status", "--porcelain"]
        if native:
            status.append("--untracked-files=no")
        if self.git("rev-parse", "HEAD").stdout.decode().strip() != head or self.git(*status).stdout:
            raise RuntimeError("Prepared image does not contain a clean checkout of the declared parent commit")
        self.index_dir = tempfile.TemporaryDirectory(dir="/tmp")
        self.index_env = dict(os.environ, GIT_INDEX_FILE=self.index_dir.name + "/index")
        self.git("read-tree", head, env=self.index_env)
        self.export_base = self.tree() if native else head

    def git(self, *args, data=None, env=None, check=True):
        return subprocess.run(["git", "-C", str(self.root), *args], input=data, capture_output=True,
                              check=check, env=env, timeout=295)

    def tree(self):
        self.git("add", "-A", "--", ".", env=self.index_env)
        return self.git("write-tree", env=self.index_env).stdout.decode().strip()

    def ready(self):
        return {"ready": True, "tree": self.tree()}


def serve(checkout_type):
    head, workdir, profile = sys.argv[1:]
    available = sorted(os.sched_getaffinity(0))
    slot = int(head[:8], 16) % len(available)
    os.sched_setaffinity(0, {available[slot], available[(slot + 1) % len(available)]})
    resource.setrlimit(resource.RLIMIT_AS, (8 * 2**30, 8 * 2**30))
    signal.alarm(3600)
    box = checkout_type(head, workdir, profile == "v21")
    print(json.dumps(box.ready()), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req["op"] == "close":
            return
        try:
            response = box.handle(req)
        except Exception as exc:
            response = {"infrastructure_error": type(exc).__name__ + ": " + str(exc)}
        print(json.dumps(response, ensure_ascii=True), flush=True)
