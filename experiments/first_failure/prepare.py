"""Prepare an isolated first-failure study from a local frozen SWE-rebench V2.1 manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FROZEN = Path("data/swe_rebench_v21/draw400_v1/frozen")
DRIVERS = ("run_budgeted.py", "isolated_study.py", "audit_results.py", "verified_public_wire.py")


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_plan(root, names):
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide a nonempty sequence of distinct case IDs")
    frozen = root / FROZEN
    manifest = frozen / "manifest.jsonl"
    exclusions = frozen / "exclusions.json"
    cert = read(frozen / "certificate.json")
    if sha256(manifest) != cert["manifest_sha256"] or sha256(exclusions) != cert["exclusions_sha256"]:
        raise ValueError("The frozen manifest or exclusions do not match the certificate")
    entries = [json.loads(line) for line in manifest.read_bytes().splitlines() if line.strip()]
    rows = {entry["instance_id"]: entry for entry in entries}
    if len(entries) != 400 or len(rows) != len(entries):
        raise ValueError("Expected 400 distinct frozen tasks")
    cases = []
    for name in names:
        if name not in rows:
            raise ValueError(f"Unknown frozen case: {name}")
        row = rows[name]
        task_path = (frozen / row["task_file"]).resolve()
        if not task_path.is_relative_to(frozen.resolve()) or sha256(task_path) != row["task_file_sha256"]:
            raise ValueError(f"Invalid task path or checksum: {name}")
        task = read(task_path)
        if task["id"] != name or row["base"]["reward"] != 0 or row["gold"]["reward"] != 1:
            raise ValueError(f"Invalid task identity or official controls: {name}")
        cases.append({
            "id": name, "repo": row["repo"], "language": row["language"],
            "task": task_path.relative_to(root).as_posix(), "task_sha256": row["task_file_sha256"],
            "layout": row["oci_layout"], "image": row["image_name"],
            "targets": row["gold"]["f2p_total"], "regressions": row["gold"]["p2p_total"],
            "title": task["problem_statement"].splitlines()[0],
        })
    return {
        "cases": cases, "frozen_count": len(rows), "frozen_manifest_sha256": cert["manifest_sha256"],
        "exclusions": exclusions.relative_to(root).as_posix(), "exclusions_sha256": cert["exclusions_sha256"],
        "prior_case_ids_excluded": [], "max_search_cny": None, "max_total_cny": None,
    }


def prepare(run_name, names, *, root=ROOT):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", run_name):
        raise ValueError("Invalid run name")
    root = root.resolve()
    plan = make_plan(root, names)
    parent = root / "results/openhands_teacher"
    destination = parent / run_name
    if not parent.resolve().is_relative_to(root) or destination.resolve().parent != parent.resolve():
        raise ValueError("Run directory must be inside the project result directory")
    parent.mkdir(parents=True, exist_ok=True)

    def check_existing():
        if not destination.is_dir() or not (destination / "plan.json").is_file():
            raise FileExistsError(f"Output path already exists: {destination}")
        if read(destination / "plan.json") != plan or any(
            not (destination / f).is_file() or sha256(destination / f) != sha256(HERE / "templates" / f)
            for f in DRIVERS
        ):
            raise ValueError("Run name already refers to a different plan or version")

    if destination.exists():
        check_existing()
        return destination
    with tempfile.TemporaryDirectory(dir=parent, prefix=".prepare-") as temp:
        staged = Path(temp) / "run"
        staged.mkdir(mode=0o700)
        for f in DRIVERS:
            shutil.copyfile(HERE / "templates" / f, staged / f)
        (staged / "plan.json").write_bytes((json.dumps(plan, indent=2, ensure_ascii=True) + "\n").encode())
        try:
            staged.rename(destination)
        except OSError:
            if not destination.exists():
                raise
            check_existing()
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Name under results/openhands_teacher")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", action="append", help="Frozen case ID; repeat to set the screening order")
    source.add_argument("--case-list", type=Path, help="UTF-8 file with one case ID per line")
    args = parser.parse_args()
    try:
        names = args.case or [s.strip() for s in args.case_list.read_text(encoding="utf-8").splitlines() if s.strip()]
        print(prepare(args.run, names))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
