"""Private line protocol between the three existing Python environments."""
import json
import os
import signal
import subprocess
import sys


class Peer:
    def __init__(self, command, stderr=None, own_group=False):
        self.own_group = own_group
        self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=stderr, start_new_session=own_group)

    def call(self, payload):
        self.child.stdin.write((json.dumps(payload, ensure_ascii=True) + "\n").encode())
        self.child.stdin.flush()
        line = self.child.stdout.readline()
        if not line:
            raise RuntimeError("Worker exited before answering; see worker.log")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["value"]

    def close(self):
        self.child.stdin.close()
        try:
            self.child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            def stop(sig):
                if self.own_group:
                    os.killpg(self.child.pid, sig)
                else:
                    self.child.send_signal(sig)
            stop(signal.SIGTERM)
            try:
                self.child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                stop(signal.SIGKILL)
                self.child.wait()
        self.child.stdout.close()


def serve(handler, stream=None):
    sink = stream or sys.stdout
    sys.stdout = sys.stderr
    for line in sys.stdin.buffer:
        try:
            result = {"value": handler(json.loads(line))}
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            result = {"error": f"{type(exc).__name__}: {exc}"}
        sink.write(json.dumps(result, ensure_ascii=True) + "\n")
        sink.flush()
