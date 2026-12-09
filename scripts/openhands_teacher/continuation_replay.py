"""Project the live layer onto the recorded task state, allowing known rebuildable tool metadata."""
import collections
import hashlib
import json
import re
import shlex

from layer_evidence import fingerprint

_EMPTY = hashlib.sha256(b"").hexdigest()
_YES = hashlib.sha256(b"y").hexdigest()


def cargo_commands(action):
    fn = action["tool_calls"][0]["function"]
    if fn["name"] != "execute_bash":
        return set()
    command = json.loads(fn["arguments"])["command"]
    if "cargo" not in command:
        return set()
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
    lex.whitespace_split = True
    segment = []
    commands = set()
    try:
        for word in [*lex, ";"]:
            if word and all(char in ";&|()" for char in word):
                if segment and segment[0] in ("cargo", "/usr/bin/cargo", "/usr/local/cargo/bin/cargo"):
                    args = segment[1:]
                    if args and args[0].startswith("+"):
                        args = args[1:]
                    if args and args[0] in ("build","check","test","bench","run","rustc","clippy","doc","fmt","metadata"):
                        commands.add(args[0])
                segment.clear()
            else:
                segment.append(word)
    except ValueError:
        return set()
    return commands


class ContinuationCaches:
    """Grant new differences only to a cache-producing action. Keep the actual measured layer."""
    def __init__(self, workdir):
        self.target = workdir.strip("/") + "/target/"
        self.previous = {}

    def category(self, path):
        if path in ("usr/local/cargo/.global-cache", "root/.cargo/.global-cache"):
            return "cargo_global_metadata"
        if not path.startswith(self.target):
            return None
        rel = path[len(self.target):]
        if rel == ".rustc_info.json":
            return "cargo_compiler_metadata"
        # The producer may build for an explicit target triple.
        parts = rel.split("/")
        if len(parts) >= 2 and "-" in parts[0] and re.fullmatch(r"[\w.-]+",parts[0]):
            parts = parts[1:]
        if (len(parts)==3 and parts[0] in ("debug","release") and parts[1]=="deps"
                and re.fullmatch(r"lib[\w-]+-[0-9a-f]{16}\.(?:rlib|rmeta)",parts[2])):
            return "cargo_tested_rlib" if parts[2].endswith(".rlib") else "cargo_metadata_links"
        if len(parts) < 4 or parts[0] not in ("debug", "release"):
            return None
        if parts[1] == "incremental" and parts[3].startswith("s-"):
            return "cargo_incremental_sessions"
        if parts[1] == ".fingerprint" and len(parts) == 4 and parts[3].startswith("dep-"):
            return "cargo_dependency_metadata"
        return None

    @staticmethod
    def safe_entries(old, live, path, kind, absent_from_image):
        for entry in (old, live):
            if entry is None:
                continue
            if entry[0] not in ("dir", "file") or (entry[0] == "file" and entry[1] & 0o7111):
                return False
            for key, value in entry[4]:
                if key == "user.overlay.origin" and value == _EMPTY:
                    continue
                # The overlay can mark a freshly created compiler-session directory opaque.
                # In that case verify there is no lower-image path for the marker to hide.
                if (kind == "cargo_incremental_sessions" and entry[0] == "dir"
                    and key in ("user.overlay.impure", "user.overlay.opaque") and value == _YES
                    and absent_from_image is not None and absent_from_image(path)):
                    continue
                return False
        if old is None or live is None:
            return True
        old_attrs = [tuple(a) for a in old[4] if a[0]!="user.overlay.impure"]
        live_attrs = [tuple(a) for a in live[4] if a[0]!="user.overlay.impure"]
        return old[:4]==live[:4] and old_attrs==live_attrs

    @staticmethod
    def continuation_signature(entry, raw_hash):
        # Merely listing an already-admitted fresh session directory can clear OverlayFS's
        # impure bit. safe_entries has already proved that this directory hides no image path.
        if entry and entry[0]=="dir" and any(k=="user.overlay.impure" for k,_ in entry[4]):
            attrs = [a for a in entry[4] if a[0]!="user.overlay.impure"]
            return fingerprint([*entry[:4],attrs,*entry[5:]])
        return raw_hash

    def matching_test_program(self, expected, live, output):
        # A successful driver exit alone is insufficient (the command can end in a pipe to tail).
        if (not re.search(r"(?m)^test \S+ \.\.\. ok\s*$",output)
                or not re.search(r"(?m)^test result: ok\. [1-9]\d* passed; 0 failed\b",output)
                or re.search(r"(?m)^test result: FAILED\b|^test \S+ \.\.\. FAILED",output)):
            return False
        binaries = re.findall(r"(?m)^\s*Running [^\n]+ \((target/[\w./-]+/deps/[\w-]+)\)\s*$", output)
        if not binaries:
            return False
        for name in binaries:
            if ".." in name.split("/"):
                return False
            path = self.target + name[len("target/"):]
            a,b = expected.get(path), live.get(path)
            if not a or not b or a[0]!="file" or not a[1] & 0o111 or fingerprint(a)!=fingerprint(b):
                return False
        return True

    def external_links(self, files, path, entry):
        if len(entry)<9:
            return {path}
        return {name for name,value in files.items() if len(value)>8 and value[0]=="file"
                and value[8]==entry[8] and self.category(name)!="cargo_incremental_sessions"}

    def project(self, expected, live, action, absent_from_image=None, *, successful_output=""):
        args = json.loads(action["tool_calls"][0]["function"]["arguments"])
        operand = (args.get("path","") + " " + args.get("command",""))
        consumed = {kind for kind, token in (("cargo_dependency_metadata",".fingerprint/"),
                    ("cargo_incremental_sessions","incremental/"),
                    ("cargo_global_metadata",".global-cache"),("cargo_compiler_metadata",".rustc_info.json"),
                    ("cargo_tested_rlib",".rlib"),("cargo_metadata_links",".rmeta"))
                    if token in operand}
        producers = cargo_commands(action)
        tested = "test" in producers and self.matching_test_program(expected,live,successful_output)
        target = expected.copy()
        allowed = {}
        counts = collections.Counter()
        for path in expected.keys() | live.keys():
            kind = self.category(path)
            if kind is None or kind in consumed:
                continue
            old, now = expected.get(path), live.get(path)
            if old == now or not self.safe_entries(old, now, path, kind, absent_from_image):
                continue
            raw = (fingerprint(old), fingerprint(now))
            pair = (self.continuation_signature(old,raw[0]), self.continuation_signature(now,raw[1]))
            prior = self.previous.get(path) == pair
            if raw[0] == raw[1] or (not producers and not prior):
                continue
            if kind in ("cargo_tested_rlib","cargo_metadata_links"):
                if not old or not now or old[0]!="file" or old[5]!=now[5] or old[7]!=now[7]:
                    continue
                if kind=="cargo_metadata_links":
                    if old[6]!=now[6] or self.external_links(expected,path,old)!=self.external_links(live,path,now):
                        continue
                elif not prior:
                    metadata = path[:-5]+".rmeta"
                    ref, actual = expected.get(metadata), live.get(metadata)
                    if (not tested or not ref or not actual or ref[0]!="file" or actual[0]!="file"
                            or ref[6]!=actual[6] or old[7:]!=now[7:]):
                        continue
            allowed[path] = pair
            counts[kind] += 1
            if now is None:
                target.pop(path, None)
            else:
                target[path] = now
        self.previous = allowed
        return target, dict(sorted(counts.items()))
