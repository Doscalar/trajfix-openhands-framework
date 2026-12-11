"""User-approved terminal exceptions, kept separate from native scored results."""
import json


def terminal_records(run):
    path = run / "terminal_exceptions.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    ids = [row["instance_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate terminal exception")
    for row in rows:
        if (row.get("terminal") is not True or not row.get("user_decision")
                or row.get("official_passed") is not None
                or row.get("status") != "initial_tool_environment_error"
                or (run / "cases" / row["instance_id"] / "sets.json").exists()):
            raise ValueError("Invalid terminal exception or conflicting native result")
    return rows


def terminal_ids(run):
    return {row["instance_id"] for row in terminal_records(run)}
