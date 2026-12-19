"""OpenHands actor runtime: Bash, the native editor and Git snapshots."""
from contextlib import redirect_stdout
import hashlib
import os
import re
import sys

sys.path.insert(0, "/run/trajfix/site")
from openhands_aci.editor.editor import OHEditor
from openhands_aci.editor.exceptions import ToolError

from actor_terminal import Terminal
from runtime_common import Repository, serve


class Checkout(Repository):
    def __init__(self, head, workdir, native):
        os.environ.update(PAGER="cat", GIT_PAGER="cat")
        super().__init__(head, workdir, native)
        self.terminal = None
        self.editor = None
        self.journal = None
        if os.environ.pop("TRAJFIX_ACTOR_STABLE_BUILD",""):
            timestamp=self.git("show","-s","--format=%ct",head).stdout.decode("ascii").strip()
            if not timestamp.isdecimal():raise ValueError("No commit timestamp for the build profile")
            os.environ.setdefault("SOURCE_DATE_EPOCH",timestamp)
            os.environ["CARGO_INCREMENTAL"]="0"
            os.environ["RUST_TEST_THREADS"]="1"
        if os.environ.pop("TRAJFIX_ACTOR_JOURNAL","")=="2":
            import actor_effects
            self.effects = actor_effects
            self.journal=actor_effects.ActorJournal(self.root,self.index_dir.name,overlay_tmp=native)
            self.terminal_class=actor_effects.terminal_type(Terminal)
            os.environ["PATH"]=actor_effects.BIN+os.pathsep+os.environ["PATH"]
        else:
            self.terminal_class=Terminal

    def state_receipt(self, *, finish=False):
        state = self.journal.state(self.terminal, finish=finish)
        staged = self.git("ls-files","--stage","-v","-z").stdout
        undo = self.git("ls-files","--resolve-undo","-z").stdout
        state["git_index"] = hashlib.sha256(staged + b"\x00" + undo).hexdigest()
        return state

    def ready(self):
        hello = super().ready()
        if self.journal is not None:
            hello["initial_replay_state"] = self.state_receipt()
            hello["data_recovery_operations"] = ["replace","create","remove"]
            hello["bulk_data_recovery"] = True
        return hello

    def handle(self, req):
        op = req["op"]
        if op == "context_fingerprint":
            # Supervisor-only metadata. Expose no extra agent tool or dialogue.
            import stat
            from pathlib import Path
            sig = hashlib.sha256()
            for p in sorted(Path("/tmp").rglob("*")):
                if p == Path(self.index_dir.name) or Path(self.index_dir.name) in p.parents:
                    continue
                st = p.lstat()
                sig.update(str((str(p),st.st_mode)).encode())
                if stat.S_ISREG(st.st_mode):
                    with p.open("rb") as f:
                        for block in iter(lambda:f.read(262144),b""):
                            sig.update(block)
                elif stat.S_ISLNK(st.st_mode):
                    sig.update(os.fsencode(os.readlink(p)))
            term = self.terminal
            return {"tree": self.tree(), "tmp": sig.hexdigest(),
                    "busy": bool(term and term.running),
                    "cwd": os.readlink(f"/proc/{term.proc.pid}/cwd") if term else str(self.root)}
        if self.journal is not None and op.startswith("restore_"):
            return self.effects.restore_data(self, req)
        if op == "tree":
            out={"tree":self.tree()}
            if req.get("boundary") and self.journal is not None:
                out["replay_state"]=self.state_receipt()
            return out
        if op == "export":
            current = req.get("tree")
            if current is None:
                current = self.tree()
            elif not re.fullmatch(r"[0-9a-f]{40}", current) or self.git("cat-file","-t",current).stdout.strip()!=b"tree":
                raise ValueError("Invalid saved Git tree")
            diff = self.git("diff","--binary","--no-ext-diff",self.export_base,current).stdout
            return {"patch":diff.decode("utf-8","surrogateescape"),"tree":current}
        if op == "tool":
            args = dict(req["args"])
            if self.journal is not None:self.journal.begin(req.get("replay_allocations"))
            if req["name"] == "execute_bash":
                if self.terminal is None:
                    self.terminal = self.terminal_class(self.root)
                args["timeout"] = min(300, float(args.get("timeout") or 300))
                response = self.terminal.execute(args)
            elif req["name"] == "str_replace_editor":
                try:
                    if self.editor is None:
                        self.editor = OHEditor(workspace_root=str(self.root))
                    with redirect_stdout(sys.stderr):
                        ans = self.editor(**args)
                    response = {"content": ans.output or ans.error or "", "rc": 1 if ans.error else 0}
                except (ToolError, ValueError, OSError) as ex:
                    response = {"content": str(ex), "rc": 1, "tool_error": True}
            else:
                raise ValueError("Unknown actor tool")
            response["tree"] = self.tree()
            if self.journal is not None:
                response["replay_state"]=self.state_receipt(finish=True)
                if req["name"] == "execute_bash":
                    response["replay_state"]["terminal_stream"]=response.get("stream")
            return response
        raise ValueError("Unknown actor operation")


if __name__ == "__main__":
    serve(Checkout)
