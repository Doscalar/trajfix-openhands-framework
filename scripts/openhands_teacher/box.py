"""One immutable prepared image, a new overlay and no host network for every use."""
import json
import base64
import os
import select
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from task import ACTION_SECONDS, RUNTIME, SESSION_SECONDS
from worker_mounts import RUNTIME as TOOL_DIR, runtime_mounts

NATIVE_NETWORK_PROFILE = "isolated-docker-localhosts-v1"


class WorkerError(RuntimeError):
    pass


class Box:
    def __init__(self, process, *, writable_layer=None, actor_task=None):
        self.p = process
        self.actor_task = actor_task
        self.writable_layer = writable_layer
        self.deadline = time.monotonic() + SESSION_SECONDS
        hello = self.receive(85)
        if not hello.get("ready"):
            raise RuntimeError("Isolated checkout did not initialize")
        self.initial_tree = hello["tree"]
        self.data_recovery_operations = set(hello.get("data_recovery_operations", ["replace"]))
        self.bulk_recovery = bool(hello.get("bulk_data_recovery"))
        self.last_data_operations = []
        self.initial_replay_state = hello.get("initial_replay_state")
        if self.writable_layer is not None and self.initial_replay_state is not None:
            self.writable_layer.overlay_tmp = bool(self.initial_replay_state.get("temp",{}).get("overlay_tmp"))
            self.initial_replay_state["writable_layer"] = self.writable_layer.capture()
            if self.initial_replay_state["writable_layer"]["complete"]:
                self.initial_replay_state["bootstrap_objects"] = self.initial_replay_state["writable_layer"].get("objects",{})

    def restore_data(self, expected, objects, *, bootstrap=False, previous_names=None):
        """Restore bounded recorded files only after validating the complete observed change set."""
        from layer_evidence import MAX_INIT_TOTAL_BYTES
        self.last_data_operations=[]
        if self.writable_layer is None:return []
        layer=self.writable_layer;live=layer.previous
        staged=[];total=0
        for name in sorted(expected.keys() | live.keys()):
            old,now=expected.get(name),live.get(name)
            if json.dumps(old,sort_keys=True)==json.dumps(now,sort_keys=True):continue
            op="replace" if old is not None and now is not None else "create" if old is not None else "remove"
            if op not in self.data_recovery_operations:return []
            if ((old is not None and not layer.restorable_name(name,old)) or
                    (now is not None and not layer.restorable_name(name,now))):return []
            if op=="replace":
                if json.dumps(old[:5])!=json.dumps(now[:5]) or old[7:]!=now[7:]:return []
            else:
                # These are new single-link regular data files of this isolated step. Never
                # unlink pre-existing files, directories or paths backed by a lower image.
                entry=old if old is not None else now
                if previous_names is None or name in previous_names or entry[4] or not layer.absent_from_image(name):return []
            request={"operation":op,"name":name}
            if now is not None:
                request["current"]=now[6]
                total+=now[5]
            if old is not None:
                if objects.get(name)!=old[6]:return []
                total+=old[5]
                if total>2*MAX_INIT_TOTAL_BYTES:return []
                request.update(wanted=old[6],data=base64.b64encode(layer.initial_bytes(old[6])).decode(),mode=old[1])
            if total>2*MAX_INIT_TOTAL_BYTES or len(staged)>=layer.max_entries:return []
            staged.append(request)
        if staged and self.bulk_recovery:
            self.call("restore_data_batch",bootstrap=bootstrap,records=staged)
        else:
            for request in staged:
                self.call("restore_boot_file" if bootstrap else "restore_state_file",**request)
        self.last_data_operations=[{k:v for k,v in r.items() if k!="data"} for r in staged]
        return [r["name"] for r in staged]

    def restore_bootstrap(self, reference):
        current=self.initial_replay_state
        if not reference.get("writable_layer",{}).get("complete") or not current.get("writable_layer",{}).get("complete"):
            return []
        old=reference["writable_layer"]
        names=self.restore_data(old["delta"],reference.get("bootstrap_objects",old.get("objects",{})),bootstrap=True)
        if names:
            boundary=self.call("tree",boundary=True)
            if boundary["tree"]!=self.initial_tree:raise ValueError("Restoring bootstrap data modified the initial Git tree")
            self.initial_replay_state=boundary["replay_state"]
            if self.initial_replay_state["temp"]["sha256"] == reference["temp"]["sha256"]:
                self.initial_replay_state["temp"]["delta"] = dict(reference["temp"]["delta"])
            layer=self.initial_replay_state["writable_layer"]
            if not layer.get("complete"):raise ValueError("Restored initial layer is unobservable")
            layer["delta"]=dict(self.writable_layer.previous)
            self.initial_replay_state["bootstrap_objects"]=self.writable_layer.archive_files(layer["delta"])
        return names

    def receive(self, timeout):
        wait = min(timeout, self.deadline - time.monotonic())
        if wait <= 0 or not select.select([self.p.stdout], [], [], wait)[0]:
            raise TimeoutError("Isolated session or tool timed out")
        data = self.p.stdout.readline()
        if not data:
            raise RuntimeError("Isolated worker exited unexpectedly")
        data = json.loads(data)
        if "infrastructure_error" in data:
            raise WorkerError(data["infrastructure_error"])
        return data

    def call(self, op, **fields):
        if op == "scope" and self.actor_task is not None:
            # Enhanced callers still get their existing result, but no scope logic runs in the actor.
            before = self.call("export", tree=fields["before"])
            after = self.call("export")
            if before["tree"] == after["tree"]:
                return {"ok":True, "files":0}
            with fresh_box(self.actor_task, "verify") as inspector:
                return inspector.call("legacy_scope", before=before, after=after)
        self.p.stdin.write(json.dumps({"op": op, **fields}, ensure_ascii=True).encode() + b"\n")
        self.p.stdin.flush()
        try:
            result = self.receive(ACTION_SECONDS + 5)
            if self.writable_layer is not None and result.get("replay_state") is not None:
                result["replay_state"]["writable_layer"] = self.writable_layer.capture()
            return result
        except WorkerError as exc:
            # Older pinned actors returned ACI edit rejections on the infrastructure channel.
            error_type, _, message = str(exc).partition(": ")
            if (op != "tool" or fields.get("name") != "str_replace_editor"
                    or error_type not in {"ToolError", "FileValidationError", "EditorToolParameterMissingError",
                                          "EditorToolParameterInvalidError"}):
                raise
            return {"content": message, "rc": 1, "tool_error": True, "tree": self.call("tree")["tree"]}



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


def sandbox_command(task, state, program, mounts=(), *, actor_runtime=False):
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
    bwrap.extend(mounts)
    if actor_runtime:
        bwrap += ["--remount-ro", TOOL_DIR]
    bwrap += ["--chdir", task.workdir, "--clearenv"]
    for key, value in env.items():
        bwrap += ["--setenv", key, value]
    entry = (task.image_config or {}).get("entrypoint") or []
    return ["unshare", "--user", "--map-root-user", "--mount", "--net", "--fork", "--kill-child",
            "bash", str(Path(__file__).with_name("isolate.sh")), ":".join(map(str, task.layers)), str(state),
            *(["--actor-root",task.workdir] if actor_runtime else []), *bwrap, "--", *entry, *program]

@contextmanager
def fresh_box(task, mode, *, replay_plan=None):
    if mode not in ("actor", "verify"):
        raise ValueError(mode)
    parent = RUNTIME / "openhands_teacher" / "overlays"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        state = Path(directory)
        resources = {}
        args = [task.head, task.workdir, "v21" if task.v21 else "legacy"]
        python = TOOL_DIR+"/python/bin/python3.12"
        if mode == "actor":
            from replay_state import actor_resources
            resources = actor_resources(replay_plan)
            mounts = runtime_mounts("actor", resources["sources"])
            names = dict(resources["temps"])
            if resources.get("journal_version") == 2:
                names["__journal_version__"] = 2
            if resources.get("stable_build"):
                names["__stable_build__"] = resources["stable_build"]
            if resources.get("python_rng"):
                names["__python_rng__"] = resources["python_rng"]["seed"]
            program = [python,"-B","-u",TOOL_DIR+"/replay_bootstrap.py",json.dumps(names,separators=(",",":")),
                       TOOL_DIR+"/actor_worker.py", *args]
        else:
            mounts = runtime_mounts("verify")
            program = [python,"-B","-u",TOOL_DIR+"/verifier_worker.py", *args]
        command = sandbox_command(task, state, program, mounts, actor_runtime=(mode=="actor"))
        with (state / "worker.log").open("w+b") as log:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                    env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}, start_new_session=True)
            try:
                try:
                    from layer_evidence import WritableLayer
                    layer = WritableLayer(state/"upper",task.workdir,overlay_tmp=bool(task.v21),private_index=resources["temps"]["git_index"],lowerdirs=task.layers,profile=resources.get("io_profile","standard")) if resources.get("journal_version")==2 else None
                    box = Box(proc,writable_layer=layer,actor_task=task if mode=="actor" else None)
                    box.replay_resources = resources
                    if resources.get("journal_version")==2 and box.initial_replay_state is None:
                        raise RuntimeError("Pinned actor did not initialize its replay journal")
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
