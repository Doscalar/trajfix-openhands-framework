"""Archive the actor programs and restore repeatable sandbox-local temporary allocations."""
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import string
import tempfile
from pathlib import Path

from task import ROOT, RUNTIME

ISOLATION_PROFILE = "actor-tools-only-v1"
SOURCES = {
    "actor_worker.py": Path(__file__).with_name("worker.py"),
    "actor_terminal.py": Path(__file__).with_name("actor_terminal.py"),
    "runtime_common.py": Path(__file__).with_name("runtime_common.py"),
    "replay_bootstrap.py": Path(__file__).with_name("replay_bootstrap.py"),
    "actor_effects.py": Path(__file__).with_name("actor_effects.py"),
    "python_seed_site.py": Path(__file__).with_name("python_seed_site.py"),
}
CACHE = RUNTIME / "openhands_teacher/replay_sources"
ISOLATED_CACHE = CACHE / ISOLATION_PROFILE
EDITOR = re.compile(r"(?<![A-Za-z0-9_])oh_editor_history_[a-z0-9_]{8}(?![A-Za-z0-9_])")
EDITOR_FILE = re.compile(r"/tmp/(oh_editor_history_[a-z0-9_]{8})/[a-f0-9]{64}\.json")
INDEX = re.compile(r"tmp[a-z0-9_]{8}")
GNU_TEMP = re.compile(r"(?<![\w./-])(/tmp/tmp\.[A-Za-z0-9]{6,16})(?![\w.-])")
# Only bind the standard standalone shell allocation or a simple command substitution.
ALLOC = re.compile(r"(?P<assign>(?:^|&&[ \t]*|;[ \t]*)(?P<variable>[A-Za-z_]\w*)=\$\()(?P<call>mktemp(?P<dir> -d)?)(?=\))")
DIRECT = re.compile(r"^(?P<call>mktemp(?P<dir> -d)?)\s*$")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_source(name, source):
    if name not in SOURCES or source.resolve()!=SOURCES[name].resolve():
        raise ValueError("Only installed actor programs may enter the isolated archive")
    fingerprint = sha(source)
    directory = ISOLATED_CACHE / fingerprint
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = directory / name
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            temp = Path(out.name)
        try:
            shutil.copy2(source, temp)
            try:
                os.link(temp, target)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    source_path(name, fingerprint)
    return fingerprint


def source_path(name, fingerprint):
    if name not in SOURCES or not isinstance(fingerprint, str) or not re.fullmatch("[a-f0-9]{64}", fingerprint):
        raise ValueError("Invalid actor program identity")
    target = ISOLATED_CACHE / fingerprint / name
    if target.resolve() != target or not target.is_file() or sha(target) != fingerprint:
        raise ValueError("Missing or changed archived actor program: " + name)
    if name == "actor_effects.py":
        # This file is also mounted as the mktemp executable. Repair old archives on lookup.
        mode = stat.S_IMODE(target.stat().st_mode)
        if not mode & stat.S_IXUSR:
            target.chmod(mode | stat.S_IXUSR)
    return target


def unique(names):
    return next(iter(names)) if len(names) == 1 else None


def legacy_temps(steps):
    editors, populated, indices, pre_editor = set(), set(), set(), set()
    editor_used = False
    for step in steps:
        output = step.get("tool_output", "")
        fn = step["action"]["tool_calls"][0]["function"]
        observed = set(EDITOR.findall(output))
        editors.update(observed)
        populated.update(EDITOR_FILE.findall(output))
        indices.update(re.findall(r"(?m)^/tmp/(tmp[a-z0-9_]{8})/index$",output))
        if fn["name"] == "str_replace_editor":
            editor_used = True
        if not editor_used:
            pre_editor.update(observed)
        if fn["name"] != "execute_bash":
            continue
        command = json.loads(fn["arguments"])["command"]
        if re.search(r"\bls\s+-[alh]*l[alh]*\s+[^;&|\n]*?(?<!\S)/tmp(?:\s|$)", command) or "/tmp:\n" in output:
            indices.update(re.findall(r"(?m)^drwx------\s+\d+\s+\S+\s+\S+\s+\d+\s+\w+\s+\d+\s+[\d:]+\s+(tmp[a-z0-9_]{8})$",output))
    active = unique(populated)
    global_editor = unique(editors - {active}) if active else unique(pre_editor)
    # The global editor is allocated at import; the working editor is made on the first editor action.
    if active is None and global_editor is not None:
        active = unique(editors - {global_editor})
    allocations = {"editor": active, "global_editor": global_editor, "git_index": unique(indices)}
    return {k:v for k,v in allocations.items() if v is not None}


def program_names(version, rng):
    names = ["actor_worker.py", "actor_terminal.py", "runtime_common.py", "replay_bootstrap.py"]
    if version == 2:
        names.append("actor_effects.py")
    if rng:
        names.append("python_seed_site.py")
    return names


def require_isolated_resources(resources):
    if not isinstance(resources,dict) or resources.get("isolation_profile") != ISOLATION_PROFILE:
        raise ValueError("Historical actor runtime: available for comparison only")
    version = resources.get("journal_version",1)
    if version not in (1,2):
        raise ValueError("Invalid isolated actor journal version")
    names = program_names(version,resources.get("python_rng"))
    sources = resources.get("sources")
    if not isinstance(sources,dict) or set(sources) != set(names):
        raise ValueError("Historical or unknown program in isolated actor manifest")
    for name in names:
        if sources[name] != sha(SOURCES[name]):
            # Earlier versions are trusted only if registered by this host in the split-runtime archive.
            source_path(name,sources[name])


def require_isolated_trace(trace):
    require_isolated_resources(trace.get("replay_resources"))


def prefix_resources(trace, count):
    if not 0 <= count <= len(trace["steps"]):
        raise ValueError("Invalid prefix length")
    require_isolated_trace(trace)
    # Runtime code comes from the host's allowlist. Tool output is never used as a code locator.
    return dict(trace["replay_resources"])


def actor_resources(plan=None):
    new_capture = plan is None
    version = 2 if new_capture else plan.get("journal_version",1)
    if version not in (1,2):raise ValueError("Unsupported actor journal version")
    plan = plan or {}
    if plan:
        require_isolated_resources(plan)
    sources = {}
    rng = plan.get("python_rng")
    if new_capture and os.environ.get("TRAJFIX_REPLAY_PYTHON_RNG")=="1":
        rng={"scheme":"python-stdlib-v1","seed":secrets.token_hex(16)}
    if rng and (version!=2 or rng.get("scheme")!="python-stdlib-v1" or not re.fullmatch(r"[0-9a-f]{32}",rng.get("seed",""))):
        raise ValueError("Unsupported Python numerical seed profile")
    for name in program_names(version,rng):
        saved = plan.get("sources", {}).get(name)
        if saved is not None and saved != sha(SOURCES[name]):
            source_path(name,saved)
            sources[name] = saved
        else:
            sources[name] = archive_source(name, SOURCES[name])
    temps = {}
    for role in ("global_editor","editor","git_index"):
        pattern = INDEX if role == "git_index" else EDITOR
        prefix = "tmp" if role == "git_index" else "oh_editor_history_"
        name = plan.get("temps", {}).get(role)
        if name is None:
            name = prefix + "".join(secrets.choice(string.ascii_lowercase+string.digits+"_") for _ in range(8))
        if not isinstance(name,str) or not pattern.fullmatch(name) or name in temps.values():
            raise ValueError("Invalid or ambiguous temporary allocation for " + role)
        temps[role] = name
    result = {"isolation_profile":ISOLATION_PROFILE,"sources":sources,"temps":temps}
    if rng:result["python_rng"] = dict(rng)
    stable = os.environ.get("TRAJFIX_REPLAY_STABLE_BUILD")=="1" if new_capture else plan.get("stable_build",False)
    if stable:
        if version!=2 or stable not in (True,"source-date-serial-rust-v1"):raise ValueError("Invalid build profile")
        result["stable_build"]="source-date-serial-rust-v1"
    if version==2:
        result["journal_version"]=2
        if new_capture or "io_profile" in plan:
            from layer_evidence import IO_PROFILES
            io = os.environ.get("TRAJFIX_REPLAY_IO_PROFILE","standard") if new_capture else plan["io_profile"]
            if io not in IO_PROFILES:raise ValueError("Unknown replay I/O profile")
            result["io_profile"]=io
    return result


def _shell_args(step):
    call = step["action"]["tool_calls"][0]["function"]
    return json.loads(call["arguments"]) if call["name"] == "execute_bash" else None


def _later_report(steps, start, variable):
    # A legacy allocation can be silent until a later action prints the binding.
    binding = re.compile(r"(?<!\w)" + re.escape(variable) + r"=|\bunset\s+" + re.escape(variable) + r"\b")
    expansions = {"$" + variable, "$" + "{" + variable + "}"}
    for step in steps[start:]:
        args = _shell_args(step)
        if not args:
            continue
        command = args["command"].strip()
        if binding.search(command):
            break
        if not command.startswith(("echo ", "printf ")):
            continue
        try:
            words = shlex.split(command)
        except ValueError:
            continue
        if not words or words[-1] not in expansions:
            continue
        if words[:-1] not in (["echo"], ["printf", r"%s\n"]):
            continue
        value = step.get("tool_output", "").strip()
        return value if GNU_TEMP.fullmatch(value) else None
    return None


def shell_allocations(steps):
    """Recover observable default mktemp names from the requested prefix only."""
    bindings = {}
    for i, step in enumerate(steps):
        args = _shell_args(step)
        if not args:
            continue
        command = args["command"]
        if len(re.findall(r"\bmktemp\b", command)) != 1:
            continue
        first_line = command.splitlines()[0] if command else ""
        assignment = ALLOC.search(first_line)
        match = assignment or DIRECT.fullmatch(command)
        if not match:
            continue
        output = step.get("tool_output", "")
        name = unique(set(GNU_TEMP.findall(output)))
        if assignment:
            variable = re.escape(assignment["variable"])
            mentions = re.search(r"\$(?:\{" + variable + r"\}|" + variable + r"\b)", command[match.end():])
            later = _later_report(steps, i + 1, assignment["variable"])
            if name and mentions and later is not None and name != later:
                continue
            name = later or (name if mentions else None)
        elif name != output.strip():
            continue
        if not name:
            continue
        # mkdir / O_EXCL refuses to clobber existing objects, including symlinks.
        if match["dir"]:
            allocator = "import os,sys;p=sys.argv[1];os.mkdir(p,0o700);print(p)"
        else:
            allocator = "import os,sys;p=sys.argv[1];os.close(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600));print(p)"
        primitive = "/run/trajfix/python/bin/python3.12 -I -B -c '" + allocator + "' " + name
        restored = command[:match.start("call")] + primitive + command[match.end("call"):]
        bindings[i + 1] = ({**args, "command": restored}, name)
    return bindings
