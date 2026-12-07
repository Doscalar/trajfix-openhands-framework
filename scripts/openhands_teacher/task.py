"""Task contract and protocol for the downstream TrajFix collection (paper section 4.3)."""
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".runtime"
OH = RUNTIME / "qwen3_trajfix_add36"
VERSION = "openhands-teacher-1"
FLASH = "DeepSeek-V4-Flash-0731"
PRO = "DeepSeek-V4-Pro-0813"
MAX_STEPS = 300
ACTION_SECONDS = 300
SESSION_SECONDS = 3600
PROPOSALS = 10
REPAIR_RUNS = 2
ROUNDS = 2
RESAMPLES = 4
TOOLS = {"execute_bash", "str_replace_editor", "finish"}


def within(base, value):
    path = (base / value).resolve()
    if not path.is_relative_to(base.resolve()) or path == base.resolve():
        raise ValueError(f"Path outside {base}: {value}")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as out:
        json.dump(value, out, ensure_ascii=True, separators=(",", ":"))
        out.write("\n")
    os.replace(out.name, path)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def repository(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", value):
        raise ValueError(f"Expected owner/repo: {value!r}")
    return value.casefold()


def exclusions(path):
    data = read(path)
    repositories = set()
    for group in ("verified", "multilingual", "pro"):
        names = data[group]
        if not isinstance(names, list) or not names:
            raise ValueError(f"Missing repository list for {group}")
        repositories.update(repository(n) for n in names)
    aliases = data.get("aliases", {})
    repositories.update(repository(old) for old, current in aliases.items() if repository(current) in repositories)
    return repositories


@dataclass
class Task:
    id: str
    repo: str
    head: str
    issue: str
    layers: list
    gold: str
    test_patch: str
    f2p: dict | list
    p2p: dict | list
    identity: str
    v21: dict | None = None
    image_config: dict | None = None

    @property
    def workdir(self):
        return self.v21["workdir"] if self.v21 else "/testbed"

    @classmethod
    def load(cls, path, excluded):
        return cls.from_dict(read(path), excluded)

    @classmethod
    def from_dict(cls, row, excluded):
        repo = repository(row["repo"])
        if repo in excluded:
            raise ValueError(f"Evaluation repository excluded from teacher collection: {repo}")
        name = identifier(row["id"])
        head = row["base_commit"]
        if not re.fullmatch("[0-9a-f]{40}", head) or not re.fullmatch(r"sha256:[0-9a-f]{64}", row["image_digest"]):
            raise ValueError("Pin both the pre-fix git commit and the prepared image digest")
        for field in ("problem_statement", "gold_patch", "test_patch"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Empty {field}")
        layers = []
        for item in row["lowerdirs"]:
            layer = within(RUNTIME, within(ROOT, item))
            if not layer.is_dir() or any(c in str(layer) for c in ":,\n"):
                raise ValueError("Invalid prepared image layer")
            layers.append(layer)
        if not layers:
            raise ValueError("A prepared image is required")
        f2p, p2p = row["fail_to_pass"], row["pass_to_pass"]
        profile = image = None
        if "rebench_v21" in row:
            from rebench_v21.profile import load_config
            profile, image = load_config(row, excluded)
        else:
            if not isinstance(f2p, dict) or not f2p or not isinstance(p2p, dict) or f2p.keys() & p2p.keys():
                raise ValueError("Provide disjoint named test commands and at least one F2P test")
            for argv in [*f2p.values(), *p2p.values()]:
                if not isinstance(argv, list) or not argv or not all(isinstance(s, str) and s and "\0" not in s for s in argv):
                    raise ValueError("Each trusted test command must be a nonempty argv list")
        return cls(name, repo, head, row["problem_statement"], layers, row["gold_patch"],
                   row["test_patch"], f2p, p2p, digest(row), profile, image)

    def public_prompt(self):
        return (f"The repository is in {self.workdir} with its development environment installed. "
                "Inspect the issue, implement the repair and verify it using the available tools. "
                "Use finish when you are done.\n<issue_description>\n" + self.issue + "\n</issue_description>")
