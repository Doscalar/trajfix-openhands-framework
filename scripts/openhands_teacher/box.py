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

from task import ACTION_SECONDS, RUNTIME, SESSION_SECONDS, OH, ROOT

NATIVE_NETWORK_PROFILE = "isolated-docker-localhosts-v1"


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



def image_identity(task):
    spec = task.image_config or {}
    user = spec.get("image_user", "")
    if not user or user in ("root", "0", "0:0", "root:root"):
        return 0, 0, "/root"
    root = task.layers[0].resolve()
    def records(name):
        path = (root / "etc" / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Invalid image account file")
        if not path.is_file():
            return []
        return [line.split(":") for line in path.read_text(errors="replace").splitlines() if line and not line.startswith("#")]
    username, _, group = user.partition(":")
    pw = next((p for p in records("passwd") if len(p) >= 7 and username in (p[0], p[2])), None)
    if pw:
        uid, gid, home = int(pw[2]), int(pw[3]), pw[5]
    elif username.isdecimal():
        uid, gid, home = int(username), 0, "/"
    else:
        raise ValueError("Unknown OCI image user " + user)
    if group:
        if group.isdecimal():
            gid = int(group)
        else:
            entry = next((g for g in records("group") if len(g) > 2 and g[0] == group), None)
            if entry is None:
                raise ValueError("Unknown OCI image group " + group)
            gid = int(entry[2])
    return uid, gid, home


def sandbox_command(task, state, program, mounts=()):
    for node in ("upper", "work", "merged"):
        (state / node).mkdir()
    uid, gid, home = image_identity(task)
    env = {"HOME": home, "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
    if task.v21:
        from rebench_v21.profile import env_pairs
        for item in task.image_config["image_env"]:
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError("Malformed OCI environment setting")
            env[key] = value
        env.update(env_pairs(task.v21["env"]))
    else:
        env.update(PATH="/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin",
                   LANG="C.UTF-8", PAGER="cat", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    bwrap = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--hostname", "trajfix",
             "--bind", str(state / "merged"), "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/dev/shm"]
    if task.v21:
        # OCI image layers do not include Docker's generated hosts files. Keep egress isolated
        # and provide the local names that offline HTTP servers and test clients rely on.
        hostfile, hostname = state / "docker-hosts", state / "docker-hostname"
        hostfile.write_text("127.0.0.1 localhost trajfix\n::1 localhost ip6-localhost ip6-loopback\n"
                            "fe00:: ip6-localnet\nff00:: ip6-mcastprefix\nff02::1 ip6-allnodes\nff02::2 ip6-allrouters\n")
        hostname.write_text("trajfix\n")
        hostfile.chmod(0o644)
        hostname.chmod(0o644)
        bwrap += ["--ro-bind", str(hostfile), "/etc/hosts", "--ro-bind", str(hostname), "/etc/hostname"]
        env.setdefault("HOSTNAME", "trajfix")
    else:
        bwrap += ["--tmpfs", "/tmp"]
    if uid or gid:
        bwrap += ["--uid", str(uid), "--gid", str(gid)]
    bwrap += [*mounts, "--chdir", task.workdir, "--clearenv"]
    for key, value in env.items():
        bwrap += ["--setenv", key, value]
    entry = (task.image_config or {}).get("entrypoint") or []
    return ["unshare", "--user", "--map-root-user", "--mount", "--net", "--fork", "--kill-child",
            "bash", str(Path(__file__).with_name("isolate.sh")), ":".join(map(str, task.layers)), str(state),
            *bwrap, "--", *entry, *program]

@contextmanager
def fresh_box(task, mode):
    if mode not in ("actor", "verify"):
        raise ValueError(mode)
    parent = RUNTIME / "openhands_teacher" / "overlays"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        state = Path(directory)
        mounts = ["--dir", "/run/trajfix", "--ro-bind", str(OH / "python"), "/run/trajfix/python",
                  "--ro-bind", str(OH / "ohvenv/lib/python3.12/site-packages"), "/run/trajfix/site",
                  "--ro-bind", str(ROOT / "scripts/q3add36/inside.py"), "/run/trajfix/q3_inside.py",
                  "--ro-bind", str(Path(__file__).with_name("worker.py")), "/run/trajfix/worker.py"]
        program = ["/run/trajfix/python/bin/python3.12", "-B", "-u", "/run/trajfix/worker.py",
                   mode, task.head, task.workdir, "v21" if task.v21 else "legacy"]
        command = sandbox_command(task, state, program, mounts)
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
