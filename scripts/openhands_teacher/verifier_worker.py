"""Private patch, scope and test operations in the scoring sandbox."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, "/run/trajfix/site")
from runtime_common import Repository, serve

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


def scope(git, before, after):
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


class Checkout(Repository):
    def handle(self, req):
        op = req["op"]
        if op == "tree":
            return {"tree": self.tree()}
        if op in ("correction_scope", "legacy_scope"):
            from function_scope import inspect_trees, recover_tree
            if op == "correction_scope":
                return inspect_trees(self.git, self.export_base, req)
            before = recover_tree(self.git, self.export_base, req["before"])
            after = recover_tree(self.git, self.export_base, req["after"])
            return scope(self.git, before, after)
        if op == "apply":
            kind = req["kind"]
            if kind not in ("tests", "solution", "public_candidate"):
                raise ValueError("Unknown patch type")
            if kind == "public_candidate" and (hasattr(self,"test_paths") or getattr(self,"public_only",False)):
                raise ValueError("A public check requires a fresh checkout")
            if kind != "public_candidate" and getattr(self,"public_only",False):
                raise ValueError("A public check cannot be mixed with private verification")
            patch = req["patch"].encode("utf8", "surrogateescape")
            before = self.tree()
            process = self.git("apply", "--whitespace=nowarn", "-", data=patch, check=False)
            if process.returncode:
                return {"applied": False, "log": process.stderr.decode(errors="replace")[-2000:]}
            after = self.tree()
            changed = set(self.git("diff", "--no-renames", "--name-only", "-z", before, after).stdout.split(b"\0")[:-1])
            if req["kind"] == "tests":
                self.test_paths = changed
                self.test_hunks = self.git("diff", "--binary", "--unified=0", before, after).stdout
            elif kind == "public_candidate":
                self.public_only = True
            elif self.test_paths & changed:
                # Projects may keep production code and tests in the same file.
                intact = self.git("apply", "--reverse", "--check", "--unidiff-zero", "-", data=self.test_hunks, check=False)
                if intact.returncode:
                    return {"applied": False, "log": "Solution modifies authoritative test hunks"}
            return {"applied": True, "log": ""}
        if op == "test":
            with tempfile.TemporaryFile(dir="/tmp") as log:
                proc = subprocess.run(req["argv"], cwd=self.root, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=295)
                size = log.tell()
                evidence = {}
                if "pass_lines" in req:
                    if hasattr(self, "test_paths"):
                        raise ValueError("Public evidence cannot be collected from a private test overlay")
                    markers = req["pass_lines"]
                    missing = {m.encode("utf8") for m in markers}
                    log.seek(0)
                    for line in log:
                        missing.discard(line.rstrip(b"\r\n"))
                        if not missing:
                            break
                    evidence = {"missing_passing_markers": [m for m in markers if m.encode("utf8") in missing],
                                "log_bytes": size}
                log.seek(max(0, size - 4000))
                return {"code": proc.returncode, "log": log.read().decode(errors="replace"), **evidence}
        raise ValueError("Unknown verification operation")


if __name__ == "__main__":
    serve(Checkout)
