"""E7. Pair distinct histories at matching observed states before and after one fixed action."""
from plan import SEED, seed_for
from task import digest, read
from inputs import freeze
from runner import load, recorded


def candidate(a, b, step):
    """Nearest matching state before a fresh action; exclude identical tool prefixes."""
    size = step-1
    if size <= 0:
        return None
    target = a["steps"][size-1]["tree"]
    def calls(trace, n):
        return [r["action"]["tool_calls"][0]["function"] for r in trace["steps"][:n]]
    choices = [i for i in range(1,len(b["steps"])) if b["steps"][i-1]["tree"]==target
               and i < 299 and calls(b,i) != calls(a,size)]
    return min(choices,key=lambda i:(abs(i-size), i)) if choices and size < 299 else None


def probe(engine, src, size, action):
    import paper_repair as paper
    from paper_models import PaperModels
    # Replay and execute only a previously audited action, with no generation.
    with paper.actor(engine.task,src,size) as box:
        session = paper.RolloutSession(engine.task,PaperModels(),box)
        if paper.replay_prefix(session,src,size) or session.agent.pending_actions:
            return None
        before = box.call("context_fingerprint")
        if before["busy"]:
            return None
        event = session.step(action)
        after = box.call("context_fingerprint")
        if after["busy"] or event["observation"] is None or session.last_tool_status["tool_error"]:
            return None
        if event["action"]["tool_calls"][0]["function"] != action["tool_calls"][0]["function"]:
            raise ValueError("Changed intervention")
        return {"before":before, "after":after, "trace":{
            **{k:src[k] for k in ("header","tools","policy_model")},
            "steps":session.steps, "replay_resources":box.replay_resources}}


def choose(engine, case, pairs):
    original = engine.trace(read(case/"initial.json"))
    for pair in sorted(pairs,key=lambda p:seed_for(SEED,"probe",p["id"],p["slot"])):
        slot = pair["slot"]
        decision = read(case/"pairs"/slot/"fix1"/"round.json")
        if not decision.get("accepted"):
            continue
        action = decision["accepted"]
        proof = decision["correction_scope"]
        t1 = engine.trace(load(case,slot)["first"])
        k = decision["diagnosis"]["error_step"]
        count = candidate(original,t1,k)
        if count is None:
            continue
        left = probe(engine,original,k-1,action)
        right = probe(engine,t1,count,action)
        if not left or not right or any(left[s]!=right[s] for s in ("before","after")):
            continue
        if (left["after"]["tree"] != proof["after_tree"] or
                left["before"]["tree"] != proof["before_tree"]):
            continue
        # The correction observation is held constant, with only the tool-call ID reindexed.
        if (left["trace"]["steps"][-1]["observation"].get("content") !=
                right["trace"]["steps"][-1]["observation"].get("content")):
            continue
        from engine import sha
        record = dict(id=pair["id"],slot=slot,action=digest(action),
                      before=left["before"],after=left["after"])
        for label,obj in (("T0",left),("T1",right)):
            path = case/"context"/slot/(label+".json")
            freeze(path,obj["trace"])
            record[label] = dict(trace=str(path.relative_to(case)),trace_sha=sha(path),
                                 steps=len(obj["trace"]["steps"]))
        return record
    return None


def execute(engine, case, selected):
    for i in range(1,6):
        for side in ("T0","T1"):
            sub = case/"context"/selected["slot"]/side/str(i)
            p = selected[side]
            recorded(sub/"phase.json",lambda:engine.rollout(sub,p,p["steps"]+1,checkpoint=selected["after"]))
