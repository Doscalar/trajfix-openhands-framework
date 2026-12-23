"""Linux study driver. Use e1 to continue only existing E0 failures."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
import sys

from plan import E1, EXPERIMENTS, HERE, ROOT, SEED, eligible, seed_for, select
import legacy_plan
from task import digest, identifier, read, save
from inputs import freeze
import cohort
import contexts
import runner


def plan():
    rows, _ = cohort.roster()
    dev = {r["github_id"] for r in rows[:400]}
    print("Experiments", EXPERIMENTS, "seed", SEED)
    print("Initial rollouts",len(rows),dict(Counter(r["cohort"] for r in rows)))
    print("New issues in unseen repositories",sum(r["github_id"] not in dev for r in rows))
    print("F = submitted, officially failed T0, including regression-only failures.")
    print("E1: 5F branches. TrajFix-A (trajfix1) x 4 progressive repairs.")
    print("h1, h2, j1, j2: one autonomous rollout + up to 2 repairs each.")
    print("Record k only. No routing or cross-branch early stop. At most 16 submissions per failure.")
    print("No inference or training.")


def members(out):
    manifest = read(out/"accepted.json")
    rows, reserve = cohort.roster()
    permitted = {(x["instance_id"],x["github_id"],x["pr"]):x for x in rows+reserve}
    seen, prs = set(), set()
    if len(manifest)!=len(rows):
        raise ValueError("Incomplete accepted population")
    for m, original in zip(manifest,rows):
        k = (m["id"],m["github_id"],m["pr"])
        src = permitted[k]
        if (m["id"] in seen or k[1:] in prs or src["language"]!=original["language"]
                or src["dataset"]!=original["dataset"] or original["sequence"]!=m["sequence"]
                or m["cohort"]!=original["cohort"] or m["language"]!=src["language"]
                or m["source"]!=cohort.source(src) or m["github_id"]!=src["github_id"]):
            raise ValueError("Unexpected acceptance entry "+m["id"])
        seen.add(m["id"])
        prs.add(k[1:])
    return manifest


def prepare(out, workers):
    from engine import control_pair
    rows, reserve = cohort.roster()
    if (out/"accepted.json").exists():
        members(out)
        return
    cohort.fetch()
    lookup = cohort.index(rows,reserve)
    # Deterministic candidate order, independent of time to build an image.
    pool = defaultdict(list)
    for r in reserve:
        pool[r["dataset"],r["language"]].append(r)
    for key in pool:
        pool[key].sort(key=lambda r:r["order"])
    old = {r["github_id"] for r in rows[:400]}
    def qualify(r):
        n = identifier(r["instance_id"])
        folder = out/"cases"/n
        error = folder/"control-error.json"
        if (out/"control-rejections.json").is_file():
            reason = read(out/"control-rejections.json").get(n)
            if reason:
                if (not isinstance(reason,str) or not reason.strip() or
                        not error.is_file() or (folder/"control.json").is_file()):
                    raise ValueError("Only documented, unqualified infrastructure failures may be replaced")
                return dict(id=n,reason="infrastructure: "+reason)
        if (folder/"control.json").is_file():
            return read(folder/"control.json")
        try:
            obj = cohort.prepare_row(r,lookup,folder)
            with cohort.open_task(obj) as task:
                reason = None
                try:
                    control_pair(task,folder/"controls")
                except RuntimeError as exc:
                    if not str(exc).startswith("Unqualified control:"):
                        raise
                    reason = str(exc)
        except Exception as exc:
            save(error,dict(id=n,error=type(exc).__name__))
            print("Control interrupted",n,type(exc).__name__,file=sys.stderr,flush=True)
            raise
        row = dict(id=n,source=cohort.source(r),language=r["language"],github_id=r["github_id"],
                   pr=r["pr"],repo=r["repo"],task_sha=digest(obj),reason=reason,
                   seen_repo=r["github_id"] in old)
        freeze(folder/"control.json",row)
        return row
    final, swaps = [], []
    from collections import deque
    with ThreadPoolExecutor(workers) as pooler:
        queue=deque()
        todo=iter(rows)
        def push():
            entry=next(todo,None)
            if entry:
                queue.append((entry,pooler.submit(qualify,entry)))
        for _ in range(workers):
            push()
        while queue:
            r,job=queue.popleft()
            checked=job.result()
            push()
            original = checked["id"]
            while checked["reason"]:
                key = r["dataset"],r["language"]
                if not pool[key]:
                    raise RuntimeError(f"No more same-source/language reserves for {key}. Keep this run incomplete.")
                candidate = pool[key].pop(0)
                swaps.append(dict(slot=r["sequence"],rejected=checked["id"],reason=checked["reason"],
                                  substitute=candidate["instance_id"]))
                save(out/"substitutions.json",swaps)
                checked = qualify(candidate)
            final.append(dict(**checked,sequence=r["sequence"],original=original,cohort=r["cohort"]))
            if len(final)%10==0:
                print("Accepted",len(final),"/",len(rows),flush=True)
    save(out/"substitutions.json",swaps)
    freeze(out/"accepted.json",final)
    members(out)


# Digest of the full 'code' map written by the two published AMB drivers.
E0_RELEASES = {
    "348a8418399d870e6c2a1d88f2d05dc617d53950f318241121e5fb0b8d4f1119",  # d8e60e7
    "85e4ea97d36451e3370f320abdfc783fb5aef3aace75442560393248947df8a3",  # 07b7abd
}
E1_CHANGES = {"experiments/amb4000/" + f for f in (
    "plan.py", "legacy_plan.py", "runner.py", "study4000.py", "analysis.py",
    "five_report.py", "run.sh", "offline_budget.py", "student.py",
)}


def ensure_unstarted(out):
    # Never reinterpret three-draw results, partial calls or completion markers.
    if (out/"stage1.json").exists() or (out/"blocked1.json").exists() or any(
            next((out/"cases").glob("*/" + name), None) is not None
            for name in ("done1.json", "blocked1.json", "trials", "locator", "positions.json")):
        raise ValueError("Existing E1 artifacts from a different plan. Keep this run intact.")


def check_previous(prior, config):
    """An E0 upgrade may change only the E1 design and its software."""
    old, new = prior["code"], config["code"]
    changed = {p for p in old.keys() | new.keys() if old.get(p) != new.get(p)}
    expected = {k: v for k, v in config.items() if k not in ("code", "experiments", "e1")}
    expected.update(code=old, experiments=list(legacy_plan.EXPERIMENTS),
                    threshold=legacy_plan.THRESHOLD, sample=240, repeats=5, context_pairs=60)
    if digest(old) not in E0_RELEASES or not changed <= E1_CHANGES or prior != expected:
        raise ValueError("Incompatible E0 protocol, inputs, model, endpoint or code")


def bind_protocol(out, config):
    """Keep protocol.json immutable. Pin a versioned E1 when continuing an older E0."""
    path = out/"protocol.json"
    prior = read(path) if path.is_file() else None
    if prior is None or prior == config:
        if prior is None and "e1" in config:
            ensure_unstarted(out)
        freeze(path, config)
        return
    if "e1" in config:
        check_previous(prior, config)
        migrated = out/"protocol.offline5.json"
        if migrated.exists():
            check_previous(read(migrated), config)
        target = out/"protocol.e1.json"
        if not target.exists():
            ensure_unstarted(out)
        freeze(target, config)
        return
    old, new = prior["code"],config["code"]
    allowed = {"experiments/amb4000/"+f for f in
               ("analysis.py","runner.py","study4000.py","run.sh","offline_budget.py")}
    changes = {k for k in old.keys() | new.keys() if old.get(k)!=new.get(k)}
    if (digest(old)!="348a8418399d870e6c2a1d88f2d05dc617d53950f318241121e5fb0b8d4f1119"
            or not changes<=allowed or {**prior,"code":new}!=config):
        raise ValueError("Frozen protocol differs beyond E5. Choose a fresh run ID.")
    freeze(out/"protocol.offline5.json",config)


def lock_protocol(out, data, *, legacy=False):
    from cli import protocol
    model = runner.model_config()
    anchor = HERE.parent/"paired1214"
    fingerprints = {p.relative_to(ROOT).as_posix():cohort.sha(p.read_bytes()) for d in (HERE,anchor)
                    for p in sorted(d.iterdir()) if p.suffix in (".txt",".py",".sh") and not p.name.startswith("test")}
    config = dict(teacher=protocol(), model=model, selection=cohort.SEAL, accepted=digest(data),
                  experiments=list(EXPERIMENTS), e1=E1, seed=SEED, code=fingerprints,
                  gateway_hash=digest(os.environ["TRAJFIX_TEACHER_BASE_URL"]))
    if legacy:
        previous = read(out/"protocol.json")
        check_previous(previous, config)
        freeze(out/"protocol.legacy-continuation.json", {
            **previous, "code": fingerprints, "original": digest(previous)})
        return previous
    bind_protocol(out, config)
    return config


def case_input(out, item):
    case = out/"cases"/item["id"]
    r = read(case/"task.json")
    if r["id"]!=item["id"] or digest(r)!=item["task_sha"] or (case/"archive.json").exists():
        raise ValueError("Wrong task or archived T0 in a fresh collection")
    for label,want in (("empty",False),("gold",True)):
        s = read(case/"controls"/label/"official/outcome.json")
        if s["task_digest"]!=item["task_sha"] or s.get("reason") or s["passed"] is not want:
            raise ValueError("Invalid control receipt")
    return case,r


def pairs_for(out, item):
    case = out/"cases"/item["id"]
    point = read(case/"positions.json").get("h1")
    if not point:
        return []
    return [dict(id=item["id"],slot=slot,route=legacy_plan.route(point)) for slot in legacy_plan.branches("amb",point)
            if eligible(runner.load(case,slot)["first"])]


def require_completed_e0(out, data):
    ids = [r["id"] for r in data]
    if not (out/"stage0.json").is_file() or read(out/"stage0.json")["tasks"] != ids:
        raise ValueError("E0 is incomplete. Finish run --through 0 using the same AMB_RUN.")
    if not (out/"protocol.json").is_file():
        raise ValueError("Missing E0 protocol")
    for n in ids:
        case = out/"cases"/n
        if not (case/"done0.json").is_file() or not (case/"initial.json").is_file():
            raise ValueError("Incomplete E0 checkpoint: "+n)


def require_legacy_e1(out):
    if ((out/"protocol.e1.json").exists() or not (out/"stage1.json").is_file()
            or not (out/"protocol.json").is_file() or "e1" in read(out/"protocol.json")):
        raise ValueError("This command needs the historical 11-branch E1. Use run.sh e1 for five branches.")


def run(out, args):
    if not all(os.environ.get("TRAJFIX_TEACHER_"+k) for k in ("BASE_URL","API_KEY")):
        raise ValueError("Set TRAJFIX_TEACHER_BASE_URL and TRAJFIX_TEACHER_API_KEY locally")
    data = members(out)
    legacy = args.through > 1
    if args.command == "e1" or legacy:
        require_completed_e0(out, data)
    if legacy:
        require_legacy_e1(out)
    from engine import Engine
    from worker_mounts import package_paths
    import paper_repair
    cfg = lock_protocol(out, data, legacy=legacy)
    package_paths("actor")
    package_paths("verify")
    index = {r["id"]:r for r in data}
    def group(stage, items, action):
        target = out/f"stage{stage}.json"
        ids = [item["id"] for item in items]
        if target.is_file():
            old=read(target)["tasks"]
            if old==ids:
                return
            if not set(old)<set(ids):
                raise ValueError("Changed stage membership")
        def one(item):
            case,row = case_input(out,item)
            done = case/f"done{stage}.json"
            if done.is_file():
                return True
            try:
                with cohort.open_task(row) as task, runner.governed(runner.Guard(cfg["model"])):
                    action(Engine(task,case),case,item)
                freeze(done,dict(id=item["id"],stage=stage))
            except paper_repair.PrefixMismatch as exc:
                save(case/f"blocked{stage}.json",dict(stage=stage,reason=exc.detail))
                return False
            return True
        bad = []
        with ThreadPoolExecutor(args.workers) as pool:
            pending = {}
            def enqueue(it):
                item = next(it,None)
                if item:
                    pending[pool.submit(one,item)] = item["id"]
            from concurrent.futures import wait,FIRST_COMPLETED
            it = iter(items)
            for _ in range(args.workers):
                enqueue(it)
            finished = 0
            while pending:
                for job in wait(pending,return_when=FIRST_COMPLETED).done:
                    name = pending.pop(job)
                    try:
                        if not job.result():
                            bad.append(name)
                    except Exception as exc:
                        save(out/"interruption.json",dict(stage=stage,task=name,error=type(exc).__name__))
                        raise
                    finished += 1
                    print(stage,finished,len(ids),name,flush=True)
                    enqueue(it)
        if bad:
            save(out/f"blocked{stage}.json",sorted(bad))
            print("Blocked tasks excluded from complete-case comparisons",len(bad),flush=True)
            return
        save(target,dict(tasks=ids))
    def base(c):
        return read(c/"initial.json")
    def finished(item,s):
        return (out/"cases"/item["id"]/f"done{s}.json").exists()
    def stop(s):
        return args.through==s
    if args.command == "run" and not legacy:
        group(0,data,lambda eng,c,i:runner.recorded(c/"initial.json",eng.initial))
    if not (out/"stage0.json").exists():
        raise RuntimeError("Initial population incomplete")
    failed = [i for i in data if eligible(base(out/"cases"/i["id"]))]
    sub = select(failed)  # Keep the existing E0 cohort seal. E1 always uses every failure.
    freeze(out/"cohort.json",dict(failed=[x["id"] for x in failed],subset=sub))
    if stop(0):
        return
    def perform(stage, items, **kw):
        group(stage,items,lambda eng,c,i:runner.trials(eng,c,base(c),stage,cfg,i,**kw))
    if stop(1):
        from five_report import verify_inputs
        verify_inputs(out, data, cfg)
        perform(1,failed)
        return
    # Only a previously completed legacy E1 can supply the old downstream arms.
    if read(out/"stage1.json")["tasks"] != [i["id"] for i in failed] or not all(finished(i,1) for i in failed):
        raise ValueError("Incomplete legacy E1")
    ready = failed
    subset = [index[n] for n in sub if finished(index[n],1)]
    perform(2,ready)
    if stop(2):
        return
    perform(3,subset)
    if stop(3):
        return
    perform(4,ready)
    if stop(4):
        return
    # Never pass E5 to the teacher, image loader, or worker pool.
    import offline_budget
    offline_budget.run(out,args.budget,args.fee_budget,args.prices)
    if stop(5):
        return
    matches = [p for i in subset if finished(i,4) for p in pairs_for(out,i)]
    if not (out/"repeats.json").exists():
        freeze(out/"repeats.json",legacy_plan.repeat_sample(matches))
    repeat = {p["id"]:p for p in read(out/"repeats.json")}
    group(6,[index[n] for n in repeat],lambda eng,c,i:runner.trials(
        eng,c,base(c),6,cfg,i,repeat[i["id"]]))
    if stop(6):
        return
    # No model calls during screening. Never select by repair outcome.
    if not (out/"contexts.json").exists():
        candidates = [i for i in ready if finished(i,4) and i["cohort"]!="retained_400"]
        candidates.sort(key=lambda i:(i["id"] not in repeat,seed_for(SEED,"ctx",i["id"])))
        chosen = []
        for i in candidates:
            case,row = case_input(out,i)
            path = case/"context"/"screen.json"
            if not path.exists():
                pairs = pairs_for(out,i)
                if pairs:
                    with cohort.open_task(row) as task:
                        pick = contexts.choose(Engine(task,case),case,pairs)
                else:
                    pick = None
                freeze(path,{"match":pick})
            entry = read(path)["match"]
            if entry:
                chosen.append(entry)
                if len(chosen)==60:
                    break
        freeze(out/"contexts.json",chosen)
    matched = {p["id"]:p for p in read(out/"contexts.json")}
    group(7,[index[n] for n in matched],lambda eng,c,i:contexts.execute(eng,c,matched[i["id"]]))
    # E8 is computed from E1 and E3 slots. No calls are made for thresholds or permutations.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("plan","prepare","run","e1","status","budget","report","export","all"))
    parser.add_argument("--run",type=identifier,default="amb4000-v1")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--budget",type=int,help="E5 reference tokens per task")
    parser.add_argument("--fee-budget",help="E5 reference fee in CNY per task")
    parser.add_argument("--prices",nargs=3,metavar=("HIT","MISS","OUT"),help="CNY per million tokens")
    parser.add_argument("--through",type=int,choices=range(9),default=None)
    args = parser.parse_args()
    if args.command == "e1" and args.through not in (None, 1):
        parser.error("e1 only collects experiment 1")
    if args.through is None:
        args.through = 8 if args.command in ("all","export") else 1
    if args.workers<1 or (args.budget is not None and args.budget<1):
        parser.error("workers and budget must be positive")
    if args.command=="plan":
        return plan()
    os.umask(0o077)
    out = ROOT/"results"/"amb4000"/args.run
    if args.command=="status":
        historical = ((out/"stage1.json").is_file() and not (out/"protocol.e1.json").exists()
                      and (out/"protocol.json").is_file() and "e1" not in read(out/"protocol.json"))
        for stage in range(8 if historical else 2):
            if stage==5:
                path=out/"stage5-offline.json"
                entry=read(path) if path.is_file() else {}
                print("5 offline", "complete" if entry.get("complete") else "pending/partial",len(entry.get("tasks",[])))
                continue
            print(stage,"complete" if (out/f"stage{stage}.json").is_file() else "partial",
                  len(list(out.glob(f"cases/*/done{stage}.json"))))
        return
    if args.command=="e1" and not (out/"stage0.json").is_file():
        parser.error("e1 requires a completed E0 in the same AMB_RUN; it never starts E0")
    if args.command in ("all", "export") or (args.command=="run" and args.through>1):
        require_legacy_e1(out)
    if args.command=="budget" and not (out/"cohort.json").is_file():
        parser.error("budget requires an existing AMB_RUN with E1/E2 results")
    out.mkdir(exist_ok=True,parents=True)
    with (out/"lock").open("a+b") as lock:
        if os.name=="nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=="budget":
            import offline_budget
            offline_budget.run(out,args.budget,args.fee_budget,args.prices)
            return
        cohort.CACHE.mkdir(exist_ok=True,parents=True)
        if args.command in ("prepare","all"):
            prepare(out,args.workers)
        if args.command in ("run","e1","all"):
            run(out,args)
        if args.command in ("report","run","e1","all","export"):
            from analysis import generate
            generate(out)
        if args.command in ("export","all") and args.through==8:
            from student import export
            export(out)


if __name__=="__main__":
    main()
