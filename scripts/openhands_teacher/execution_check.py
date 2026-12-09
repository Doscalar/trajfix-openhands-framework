"""Admit a proposed correction using the same native action that will enter its public trace."""
import json
import shlex


# This optional count probe runs only in a rejected, disposable actor sandbox.
# Its output is private and contains counts, never source lines or a suggested fix.
_COUNT_TEXT = """import json, logging, sys
logging.disable(logging.CRITICAL)
from pathlib import Path
req = json.load(sys.stdin)
root = Path(req["root"]).resolve()
path = Path(req["path"])
try:
    target = path.resolve(strict=True)
    if not path.is_absolute() or not target.is_relative_to(root) or ".git" in target.relative_to(root).parts or not target.is_file():
        raise ValueError("Not a project file")
    sys.path.insert(0, "/run/trajfix/site")
    from openhands_aci.editor import _GLOBAL_EDITOR
    text = _GLOBAL_EDITOR.read_file(target)
    old, new = req["old_str"], req.get("new_str") or ""
    print("TRAJFIX_COUNTS " + json.dumps({"old_matches":text.count(old), "new_matches":text.count(new) if new else None}))
except (OSError, ValueError, UnicodeError):
    print("TRAJFIX_COUNTS null")
"""


def _counts_after_rejection(box, task, args, tree):
    data = json.dumps({"root": task.workdir, "path": args["path"], "old_str": args["old_str"],
                       "new_str": args.get("new_str")}, ensure_ascii=True)
    cmd = "/run/trajfix/python/bin/python3.12 -I -B -c " + shlex.quote(_COUNT_TEXT)
    cmd += " <<'TRAJFIX_LITERAL_COUNTS'\n" + data + "\nTRAJFIX_LITERAL_COUNTS"
    result = box.call("tool", name="execute_bash", args={"command":cmd, "timeout":20})
    if result["tree"] != tree:
        raise RuntimeError("The working tree changed during a read-only replacement check")
    if result["rc"] != 0:
        return {}
    lines = [line.removeprefix("TRAJFIX_COUNTS ") for line in result["content"].splitlines()
             if line.startswith("TRAJFIX_COUNTS ")]
    if len(lines) != 1:
        return {}
    try:
        counts = json.loads(lines[0])
    except (ValueError, TypeError):
        return {}
    if (not isinstance(counts, dict) or type(counts.get("old_matches")) is not int
            or not (counts.get("new_matches") is None or type(counts["new_matches"]) is int)):
        return {}
    return counts


def check_execution(session, task, proposal, before):
    fn = proposal["tool_calls"][0]["function"]
    name, args = fn["name"], json.loads(fn["arguments"])
    row = session.step(proposal)
    if row["action"] != proposal:
        raise RuntimeError("Executed a different action from the audited proposal")
    after = row["tree"]
    status = session.last_tool_status
    receipt = {"accepted": True, "tool": name, "before_tree": before, "after_tree": after,
               "changed_tree": before != after, "exit_code": status["exit_code"],
               "tool_error": status["tool_error"], "scope": session.box.call("scope", before=before)}
    edit = args.get("command") if name == "str_replace_editor" else None
    if edit:
        receipt.update(command=edit, path=args.get("path"))
    reason = None
    if status["tool_error"] or (edit and status["exit_code"] != 0):
        message = row.get("tool_output", "")
        reason = "native_tool_error"
        if edit == "str_replace" and message.startswith("No replacement was performed, old_str") and "did not appear verbatim" in message:
            reason = "old_text_not_found"
            receipt["old_matches"] = 0
        elif edit == "str_replace" and message.startswith("No replacement was performed. Multiple occurrences"):
            reason = "old_text_not_unique"
        else:
            receipt["tool_message"] = message[-500:]
    elif edit in {"str_replace", "insert", "create", "undo_edit"} and before == after:
        reason = "edit_left_project_unchanged"
    elif name == "execute_bash" and status["exit_code"] in (124, 126, 127):
        reason = {124:"command_timed_out", 126:"command_not_executable", 127:"command_not_found"}[status["exit_code"]]
        receipt["tool_message"] = row.get("tool_output", "")[-500:]
    elif not receipt["scope"]["ok"]:
        reason = "edit_outside_allowed_scope"
    if edit == "str_replace":
        if not status["tool_error"] and status["exit_code"] == 0:
            # The native ACI editor writes only after exactly one literal match.
            receipt["old_matches"] = 1
        if reason and before == after and isinstance(args.get("old_str"), str):
            counts = _counts_after_rejection(session.box, task, args, after)
            if counts and ((reason == "old_text_not_found" and counts["old_matches"] != 0)
                           or (reason == "old_text_not_unique" and counts["old_matches"] < 2)):
                raise RuntimeError("Native editor error and live target contents disagree")
            receipt.update(counts)
    if reason:
        receipt.update(accepted=False, reason=reason)
    return receipt


def correction_feedback(proposal, attempt, checked):
    fields = ("reason", "path", "command", "old_matches", "new_matches", "changed_tree",
              "exit_code", "tool_message", "scope")
    return {"attempt": attempt, "rejected_call": proposal["tool_calls"][0]["function"],
            "observed": {k: checked[k] for k in fields if k in checked}}
