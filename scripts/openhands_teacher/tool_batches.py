"""A trajectory step is one tool action. Several steps can originate in one model reply."""
import copy


def group_end(steps, first, limit):
    """Return the exclusive end of this reply, capped at the requested prefix."""
    if "batch_start" not in steps[first]:
        return first + 1
    marker = steps[first]["batch_start"]
    if type(marker) is not int or marker != first + 1:
        raise ValueError("Invalid start of a recorded tool batch")
    end = first + 1
    while end < limit and steps[end].get("batch_start") == marker:
        end += 1
    return end


def group_message(steps):
    """Project only executed calls into one assistant message, keeping their original IDs."""
    if not steps:
        raise ValueError("Empty tool batch")
    message = copy.deepcopy(steps[0]["action"])
    calls = []
    ids = set()
    for step in steps:
        action = step["action"]
        if action.get("role") != "assistant" or len(action.get("tool_calls", [])) != 1:
            raise ValueError("An action row must hold exactly one tool call")
        call = action["tool_calls"][0]
        call_id = call["id"]
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            raise ValueError("Missing or repeated ID in a tool batch")
        obs = step["observation"]
        if obs is not None and (obs.get("role") != "tool" or obs.get("tool_call_id") != call_id):
            raise ValueError("Observation does not belong to its action")
        if calls and (action.get("content") or action.get("reasoning_content")):
            raise ValueError("Only the first action may carry the batch's assistant text")
        ids.add(call_id)
        calls.append(copy.deepcopy(call))
    message["tool_calls"] = calls
    return message


def checkpoint_tail(folder, steps):
    """Only a restart of this same sampled rollout can restore a partly consumed reply."""
    if not steps or "batch_start" not in steps[-1] or steps[-1]["observation"] is None:
        return None
    from task import read
    start = steps[-1]["batch_start"]
    path = folder/"actions"/f"{start:04}.json"
    if not path.is_file():
        return None
    reply = read(path).get("sampled_batch")
    if reply is None:
        raise ValueError("Missing original model reply for a batched action checkpoint")
    prefix = group_message(steps[start-1:])
    n = len(prefix["tool_calls"])
    short = {**reply, "tool_calls":reply["tool_calls"][:n]}
    if prefix != short:
        raise ValueError("Checkpoint reply and executed actions disagree")
    return (start, reply) if n < len(reply["tool_calls"]) else None


def replay_action(session, steps, number, *, resume_tail=None, **tool_options):
    """For a fork use only the prefix; optionally retain pending siblings on a true restart."""
    old = steps[number-1]
    start = old.get("batch_start")
    if start is None:
        return session.step(old["action"], **tool_options)
    if start == number:
        end = group_end(steps,number-1,len(steps))
        reply = group_message(steps[number-1:end])
        if resume_tail is not None and resume_tail[0] == start:
            if end != len(steps):
                raise ValueError("A queued tail must follow the last executed action")
            full = resume_tail[1]
            if {**full,"tool_calls":full["tool_calls"][:end-number+1]} != reply:
                raise ValueError("A resumed batch has a different public prefix")
            reply = full
        return session.step(_replay_reply=reply, **tool_options)
    if type(start) is not int or start >= number or session.llm.response_start != start or not session.agent.pending_actions:
        raise ValueError("Recorded batch has no matching pending action")
    return session.step(_queued_replay=True, **tool_options)
