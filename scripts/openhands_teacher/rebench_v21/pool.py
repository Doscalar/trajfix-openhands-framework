"""Repository-level exclusions and the preregistered 400-task language allocation."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

from . import CALIBRATION, REVISION

CATALOG = Path(__file__).with_name("exclusions.json")
PAPER = {"python": 22617, "go": 14115, "js": 5379, "rust": 4794, "java": 3279,
         "php": 2170, "ts": 2139, "ruby": 641, "c": 204, "cpp": 28}
SEED = "TRAJFIX-rebench-v21-external400-v1"


def catalogue():
    return json.loads(CATALOG.read_text(encoding="utf8"))


def check_repo(slug, identity, extra=()):
    if not isinstance(identity, dict):
        raise ValueError("Supply repository identity from GitHub for the row's original owner/repo")
    requested = identity.get("requested", "").casefold()
    canonical = identity.get("canonical", "").casefold()
    number = identity.get("github_id")
    if requested != slug.casefold() or not re.fullmatch(r"[\w.-]+/[\w.-]+", canonical):
        raise ValueError("Repository lookup does not identify this source owner/repo")
    if type(number) is not int or number <= 0:
        raise ValueError("Missing stable GitHub repository ID")
    cat = catalogue()
    ids = {r["github_id"] for r in cat["repositories"].values()}
    names = set(cat["repositories"]) | set(cat["aliases"]) | {r["canonical"] for r in cat["repositories"].values()} | set(extra)
    if number in ids or requested in names or canonical in names:
        raise ValueError(f"Evaluation repository excluded: {requested} ({canonical}, GitHub ID {number})")
    return {"requested": requested, "canonical": canonical, "github_id": number}


def allocation(capacities=None):
    """Constrained largest-remainder allocation, with one slot per available paper language."""
    supported = {k: n for k, n in PAPER.items() if k != "ruby"}
    total = sum(supported.values())
    rest = {k: Fraction(400 * n, total) for k, n in supported.items()}
    quotas = {k: max(1, int(v)) for k, v in rest.items()}
    for k in sorted(quotas, key=lambda k: (-(rest[k] - quotas[k]), k))[:400 - sum(quotas.values())]:
        quotas[k] += 1
    if capacities is not None:
        if any(type(capacities.get(k)) is not int or capacities[k] < 0 for k in supported):
            raise ValueError("Provide a nonnegative verified capacity for every paper language")
        quotas = {k: min(v, capacities[k]) for k, v in quotas.items()}
        while sum(quotas.values()) < 400:
            available = [k for k in supported if quotas[k] < capacities[k]]
            if not available:
                raise ValueError("Fewer than 400 eligible PRs; do not fill with unverified tasks")
            k = min(available, key=lambda lang: (-Fraction(supported[lang], quotas[lang]+1), lang))
            quotas[k] += 1
    cat = catalogue()
    return {"dataset_revision": REVISION, "catalog_sha256": hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
            "excluded_repo_ids": len({r["github_id"] for r in cat["repositories"].values()}),
            "known_old_names": len(cat["aliases"]), "deduplication_key": ["github_id", "pr_number"],
            "excluded_quality_flags": ["weak_f2p"], "absent_paper_language": "ruby",
            "design": "Table 16 over shared languages; minimum one per language, then largest remainders",
            "seed": SEED, "quotas": quotas, "total": sum(quotas.values()),
            "calibration_exclusion": CALIBRATION, "selection_executed": False}


def ranking_record(row, identity):
    """Pure metadata gate/rank for a future draw. Does not fetch issues, run tests, or select tasks."""
    who = check_repo(row["repo"], identity)
    lang = row["language"]
    if lang not in PAPER or lang == "ruby" or "weak_f2p" in (row.get("quality_flags") or []):
        raise ValueError("Ineligible language or weak_f2p flag")
    name = row["instance_id"]
    pr_text = name.rpartition("-")[2]
    if not pr_text.isdecimal() or int(pr_text) < 1:
        raise ValueError("Missing GitHub PR number")
    pr = int(pr_text)
    if name == CALIBRATION or (who["github_id"], pr) == (225120376, 64):
        raise ValueError("Reserved verifier calibration PR")
    message = f"{SEED}|{REVISION}|{lang}|{who['github_id']}|{pr}"
    return {"github_id": who["github_id"], "pr": pr, "language": lang,
            "rank_sha256": hashlib.sha256(message.encode("utf8")).hexdigest()}
