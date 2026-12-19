"""Fail-to-pass and regression checks against the task's trusted, pinned test commands."""
from box import fresh_box


def test_results(task, box):
    results = {}
    for name, cmd in {**task.f2p, **task.p2p}.items():
        item = box.call("test", argv=cmd)
        if item["code"] not in (0, 1):
            raise RuntimeError(f"Test runner failed for {name}: exit {item['code']}, {item['log'][-400:]}")
        results[name] = item
    return results


def grade(task, patch, factory=fresh_box, *, output=None, inspect_unqualified=False):
    if hasattr(task, "gym_grade"):
        return task.gym_grade(task, patch, output)
    if task.v21:
        from rebench_v21.grade import grade as native_grade
        return native_grade(task, patch, output=output, inspect_unqualified=inspect_unqualified)
    with factory(task, "verify") as box:
        applied = box.call("apply", patch=task.test_patch, kind="tests")
        if not applied["applied"]:
            raise RuntimeError("The private test patch does not apply to the declared base")
        if patch.strip():
            candidate = box.call("apply", patch=patch, kind="solution")
            if not candidate["applied"]:
                return {"passed": False, "reason": "invalid_candidate_patch", "detail": candidate["log"]}
        outcomes = test_results(task, box)
    return {"passed": all(v["code"] == 0 for v in outcomes.values()), "tests": outcomes}


def controls(task, factory=fresh_box, *, output=None):
    base = grade(task, "", factory, output=output / "base" if output else None)
    outcomes = base.get("tests", {})
    if (base["passed"] or any(outcomes.get(k, {}).get("code") != 1 for k in task.f2p)
            or any(outcomes.get(k, {}).get("code") != 0 for k in task.p2p)):
        raise RuntimeError("Base control failed: every target must fail and every regression test must pass")
    gold = grade(task, task.gold, factory, output=output / "gold" if output else None)
    if not gold["passed"] or any(gold.get("tests", {}).get(k, {}).get("code") != 0
                                  for k in (*task.f2p, *task.p2p)):
        raise RuntimeError("Reference control failed on the target or regression tests")
    return {"base": base, "gold": gold}
