"""Host-side, role-specific allowlists for the isolated tool runtimes."""
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from replay_state import source_path
from task import OH

RUNTIME = "/run/trajfix"
HERE = Path(__file__).resolve().parent
SITE = OH / "ohvenv/lib/python3.12/site-packages"
# Imports of the upstream ACI editor, its linter and its supported document readers.
# The controller, inference clients and benchmark packages are not dependencies here.
EDITOR_DEPS = ("binaryornot", "cachetools", "charset-normalizer", "pydantic", "grep-ast",
               "tree-sitter-language-pack", "flake8", "mammoth", "markdownify", "pandas",
               "pdfminer-six", "python-pptx", "puremagic", "requests", "SpeechRecognition",
               "beautifulsoup4", "youtube-transcript-api", "pydub", "openpyxl", "xlrd")


@lru_cache(maxsize=2)
def package_paths(role):
    catalog = {canonicalize_name(d.metadata["Name"]):d for d in metadata.distributions(path=[str(SITE)])}
    roots = EDITOR_DEPS if role == "actor" else ("tree-sitter-language-pack",)
    pending = [(canonicalize_name(name),"") for name in roots]
    visited = set()
    paths = set()
    while pending:
        name,extra = pending.pop()
        if (name,extra) in visited:
            continue
        visited.add((name,extra))
        if name not in catalog:
            raise ValueError("Missing isolated runtime dependency: "+name)
        dist = catalog[name]
        for spec in dist.requires or ():
            req = Requirement(spec)
            if req.marker is None or req.marker.evaluate({"extra":extra}):
                pending.extend((canonicalize_name(req.name),e) for e in ("",*sorted(req.extras)))
        for file in dist.files or ():
            if file.is_absolute() or ".." in file.parts or not file.parts:
                continue
            top = file.parts[0]
            if top in ("tests","test","examples","__pycache__") or top.endswith(".pth"):
                continue
            path = Path(top)
            # In a shared Python namespace mount the owned subpackage rather than its siblings.
            if not top.endswith((".libs",".dist-info",".egg-info")):
                for part in file.parts[1:]:
                    if (SITE/path/"__init__.py").is_file():
                        break
                    path = path/part
            if (SITE/path).exists() and "__pycache__" not in path.parts:
                paths.add(path)
    if role == "actor":
        paths.update(Path("openhands_aci")/sub for sub in ("__init__.py","editor","linter","utils"))
    for path in paths:
        src = SITE/path
        if not src.exists() or not src.resolve().is_relative_to(SITE.resolve()):
            raise ValueError("Invalid isolated package path: "+str(path))
    return tuple(sorted(paths))


def runtime_mounts(role, sources=None):
    if role not in ("actor","verify"):
        raise ValueError("Invalid runtime role")
    mounts = ["--tmpfs", RUNTIME, "--ro-bind", str(OH/"python"), RUNTIME+"/python",
              "--tmpfs",RUNTIME+"/python/lib/python3.12/site-packages",
              "--remount-ro",RUNTIME+"/python/lib/python3.12/site-packages", "--dir",RUNTIME+"/site"]
    for path in package_paths(role):
        mounts.extend(["--ro-bind", str(SITE/path), RUNTIME+"/site/"+path.as_posix()])
    if role == "actor":
        # All names and hashes have been checked against the current public program manifest.
        for name,stamp in sources.items():
            dest = RUNTIME+("/rng-site/sitecustomize.py" if name=="python_seed_site.py" else "/"+name)
            mounts.extend(["--ro-bind",str(source_path(name,stamp)),dest])
        if "actor_effects.py" in sources:
            mounts.extend(["--ro-bind",str(source_path("actor_effects.py",sources["actor_effects.py"])),
                           RUNTIME+"/replay-bin/mktemp"])
    else:
        for name in ("verifier_worker.py","runtime_common.py","function_scope.py"):
            mounts.extend(["--ro-bind",str(HERE/name),RUNTIME+"/"+name])
    return mounts
