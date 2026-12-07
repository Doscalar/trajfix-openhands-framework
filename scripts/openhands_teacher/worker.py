"""JSON worker inside an isolated, disposable /testbed checkout."""
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, "/run/trajfix/site")
import q3_inside
from q3_inside import Terminal
from openhands_aci.editor.editor import OHEditor
from openhands_aci.editor.exceptions import ToolError

REPO = Path("/testbed")


def git(*args, data=None, env=None, check=True):
    return subprocess.run(["git", "-C", str(REPO), *args], input=data, capture_output=True,
                          check=check, env=env, timeout=295)


LANG = {".py": "python", ".go": "go", ".js": "javascript", ".jsx": "javascript",
        ".ts": "typescript", ".tsx": "tsx", ".rs": "rust", ".java": "java", ".php": "php",
        ".rb": "ruby", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp"}
FUNCTION_NODES = {"function_definition", "function_declaration", "function_item", "method_declaration",
                  "method_definition", "method", "singleton_method", "constructor_declaration",
                  "generator_function_declaration", "arrow_function", "function_expression", "lambda"}


def changed_functions(body, spans, language):
    if not body or not spans:
        return set()
    from tree_sitter_language_pack import get_parser

    tree = get_parser(language).parse(body)
    lines = body.splitlines()
    functions = set()
    for start, count in spans:
        for row in range(start - 1, start - 1 + count):
            if row < 0 or row >= len(lines) or not lines[row].strip():
                continue
            col = len(lines[row]) - len(lines[row].lstrip())
            node = tree.root_node.descendant_for_point_range((row, col), (row, col + 1))
            while node and node.type not in FUNCTION_NODES:
                node = node.parent
            if node:
                functions.add((node.start_byte, node.end_byte))
            if len(functions) > 1:
                return functions
    return functions


def scope(before, after):
    names = git("diff", "--no-renames", "--name-only", "-z", before, after).stdout.split(b"\0")[:-1]
    if not names:
        return {"ok": True, "files": 0}
    if len(names) != 1:
        return {"ok": False, "files": len(names)}
    name = os.fsdecode(names[0])
    patch = git("diff", "--no-ext-diff", "--no-color", "--unified=0", before, after, "--", name).stdout
    if b"GIT binary patch" in patch or b"Binary files " in patch:
        return {"ok": False, "files": 1, "reason": "binary edit"}
    language = LANG.get(Path(name).suffix.lower())
    if language:
        hunks = re.findall(rb"(?m)^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", patch)
        for offset, tree_id in [(0, before), (2, after)]:
            content = git("show", tree_id + ":" + name, check=False).stdout
            spans = [(int(h[offset]), int(h[offset+1] or 1)) for h in hunks]
            if len(changed_functions(content, spans, language)) > 1:
                return {"ok": False, "files": 1, "reason": "multiple functions"}
    return {"ok": True, "files": 1, "language": language}


class Checkout:
    def __init__(self, mode, head, native=False):
        self.mode = mode
        self.head = head
        actual = git("rev-parse", "HEAD").stdout.decode().strip()
        cleanliness = ["status", "--porcelain"]
        if native:
            cleanliness.append("--untracked-files=no")
        if actual != head or git(*cleanliness).stdout:
            raise RuntimeError("Prepared image does not contain a clean checkout of the declared parent commit")
        self.index_dir = tempfile.TemporaryDirectory(dir="/tmp")
        self.index_env = dict(os.environ, GIT_INDEX_FILE=self.index_dir.name + "/index")
        git("read-tree", head, env=self.index_env)
        self.export_base = self.tree() if native else head
        self.terminal = None
        self.editor = None

    def tree(self):
        git("add", "-A", "--", ".", env=self.index_env)
        return git("write-tree", env=self.index_env).stdout.decode().strip()

    def handle(self, req):
        op = req["op"]
        if op == "tree":
            return {"tree": self.tree()}
        if op == "scope" and self.mode == "actor":
            return scope(req["before"], self.tree())
        if op == "export" and self.mode == "actor":
            diff = git("diff", "--binary", "--no-ext-diff", self.export_base, self.tree()).stdout
            return {"patch": diff.decode("utf-8", "surrogateescape")}
        if op == "tool" and self.mode == "actor":
            args = dict(req["args"])
            if req["name"] == "execute_bash":
                if self.terminal is None:
                    self.terminal = Terminal()
                args["timeout"] = min(300, float(args.get("timeout") or 300))
                response = self.terminal.execute(args)
            elif req["name"] == "str_replace_editor":
                try:
                    if self.editor is None:
                        self.editor = OHEditor(workspace_root=str(REPO))
                    with redirect_stdout(sys.stderr):
                        ans = self.editor(**args)
                    response = {"content": ans.output or ans.error or "", "rc": 1 if ans.error else 0}
                except (ToolError, ValueError, OSError) as ex:
                    response = {"content": str(ex), "rc": 1, "tool_error": True}
            else:
                raise ValueError("Unknown actor tool")
            response["tree"] = self.tree()
            return response
        if op == "apply" and self.mode == "verify":
            patch = req["patch"].encode("utf8", "surrogateescape")
            before = self.tree()
            process = git("apply", "--whitespace=nowarn", "-", data=patch, check=False)
            if process.returncode:
                return {"applied": False, "log": process.stderr.decode(errors="replace")[-2000:]}
            after = self.tree()
            changed = set(git("diff", "--no-renames", "--name-only", "-z", before, after).stdout.split(b"\0")[:-1])
            if req["kind"] == "tests":
                self.test_paths = changed
                self.test_hunks = git("diff", "--binary", "--unified=0", before, after).stdout
            elif self.test_paths & changed:
                # Projects may keep production code and tests in the same file.
                intact = git("apply", "--reverse", "--check", "--unidiff-zero", "-", data=self.test_hunks, check=False)
                if intact.returncode:
                    return {"applied": False, "log": "Solution modifies authoritative test hunks"}
            return {"applied": True, "log": ""}
        if op == "test" and self.mode == "verify":
            with tempfile.TemporaryFile(dir="/tmp") as log:
                proc = subprocess.run(req["argv"], cwd=REPO, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=295)
                log.seek(max(0, log.tell() - 4000))
                return {"code": proc.returncode, "log": log.read().decode(errors="replace")}
        raise ValueError("Invalid operation for this sandbox role")


def main():
    global REPO
    mode, head, workdir, profile = sys.argv[1:5]
    REPO = Path(workdir)
    if mode == "actor":
        os.environ.update(PAGER="cat", GIT_PAGER="cat")
    q3_inside.ROOT = REPO
    available = sorted(os.sched_getaffinity(0))
    slot = int(head[:8], 16) % len(available)
    os.sched_setaffinity(0, {available[slot], available[(slot + 1) % len(available)]})
    resource.setrlimit(resource.RLIMIT_AS, (8 * 2**30, 8 * 2**30))
    signal.alarm(3600)
    box = Checkout(mode, head, native=(profile == 'v21'))
    print(json.dumps({"ready": True, "tree": box.tree()}), flush=True)
    for line in sys.stdin:
        data = json.loads(line)
        if data["op"] == "close":
            return
        try:
            response = box.handle(data)
        except Exception as ex:
            response = {"infrastructure_error": type(ex).__name__ + ": " + str(ex)}
        print(json.dumps(response, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
