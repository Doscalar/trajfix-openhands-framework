"""Isolated task sampling, replay and repair used by the sequential study driver."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[2]
sys.path.insert(0,str(ROOT/"scripts/openhands_teacher"))
from function_scope import RULE
from paper_models import PaperModels
import paper_repair as paper
from replay_state import ISOLATION_PROFILE,require_isolated_trace
from task import ROUNDS,read,save
from tool_batches import checkpoint_tail
from box import fresh_box

# The screening driver selects a separate output directory for each sampled task.
FOLDER=RUN


def mirror_tree(box,tree):
    """A host-only patch witness; no additional policy message, terminal command, or test."""
    store=RUN/"trees";store.mkdir(exist_ok=True)
    path=store/(tree+".patch")
    if path.is_file():return
    actual=box.call("export",tree=tree)
    if actual.get("tree")!=tree:raise ValueError("Cannot bind patch to its actor tree")
    raw=actual["patch"].encode("utf8","surrogateescape")
    with tempfile.NamedTemporaryFile(dir=store,delete=False) as f:
        f.write(raw);tmp=Path(f.name)
    try:
        try:os.link(tmp,path)
        except FileExistsError:
            if path.read_bytes()!=raw:raise ValueError("Conflicting tree witnesses")
    finally:tmp.unlink(missing_ok=True)


class MeasuredSession(paper.RolloutSession):
    def step(self,*args,**kwargs):
        row=super().step(*args,**kwargs)
        if self.output_dir:mirror_tree(self.box,row["tree"])
        return row
    def rollout(self):
        mirror_tree(self.box,self.steps[-1]["tree"] if self.steps else self.box.initial_tree)
        return super().rollout()


def sample_original(task):
    folder=FOLDER/"initial";folder.mkdir(exist_ok=True)
    if (FOLDER/"base.json").is_file():return read(FOLDER/"base.json")
    end=folder/"trajectory.json"
    if not end.is_file():
        model=PaperModels();model.begin_round(folder)
        start=folder/"start.json";saved=read(start) if start.is_file() else None
        files=sorted((folder/"actions").glob("*.json"))
        if files and saved is None:raise ValueError("Incremental recording has no initial identity")
        if saved:
            prefix={**saved["trace"],"steps":[]}
            for n,file in enumerate(files,1):
                if file.name!=f"{n:04}.json":raise ValueError("Incomplete initial samples")
                prefix["steps"].append(read(file)["row"])
            ctx=paper.actor(task,prefix,len(files))
        else:
            ctx=paper.actor(task)
        with ctx as box:
            sess=MeasuredSession(task,model,box)
            if box.replay_resources["isolation_profile"]!=ISOLATION_PROFILE:raise ValueError("Wrong actor")
            if saved:
                if box.initial_tree!=saved["tree"]:raise ValueError("Changed starting tree")
                mismatch=paper.replay_prefix(sess,prefix,len(files),
                                             resume_tail=checkpoint_tail(folder,prefix["steps"]))
                if mismatch:raise ValueError("Could not resume this same initial rollout: "+repr(mismatch))
            else:
                clean=sess.snapshot("initial")
                if clean["steps"] or clean["patch"] or clean.get("public_notices") or [m["role"] for m in clean["header"]]!=["system","user"]:
                    raise ValueError("Initial rollout does not start from a clean public task")
                if clean["header"][-1]["content"]!=task.public_prompt():raise ValueError("Changed public issue")
                save(start,{"tree":box.initial_tree,"trace":clean})
                mirror_tree(box,box.initial_tree)
            sess.output_dir=folder
            save(folder/"progress.json",{"phase":"initial_rollout","step":len(sess.steps)})
            trace=sess.rollout()
        require_isolated_trace(trace)
        if trace.get("public_notices"):raise ValueError("External feedback in initial trial")
        trace.update(id="base",original="base",parent=None)
        save(end,trace)
    base=paper.conclude(task,folder,read(end),fresh_box)
    save(FOLDER/"base.json",base)
    save(folder/"progress.json",{"phase":"official_complete","stop":base["stop"],"steps":len(base["steps"]),"passed":base["score"]["passed"]})
    return base


def one_branch(task,base,number):
    models=PaperModels();current=base;previous=None;rows=[]
    for iteration in range(1,ROUNDS+1):
        label=f"repair{number}_round{iteration}"
        work=FOLDER/"rounds"/label
        result_file=FOLDER/(label+".json")
        if result_file.is_file():
            result=read(result_file)
        else:
            result=paper.round_once(task,models,current,previous,label,work)
            if result["status"]=="rollout_format_exhausted":
                # Preserve the actual stop. Official failure of a nonempty real trajectory can
                # feed the next diagnostic round; a text-only response is never made into finish.
                draft=read(work/"trajectory.json")
                draft_folder=work/"terminal_worktree";draft_folder.mkdir(exist_ok=True)
                result["trace"]=paper.conclude(task,draft_folder,draft,fresh_box)
            save(result_file,result)
        if result.get("source")!=current["id"]:raise ValueError("Broken diagnosis parent")
        trace=result.get("trace",{});score=trace.get("score",{})
        if trace:require_isolated_trace(trace)
        scope=result.get("correction_scope")
        if scope and not (scope["rule"]==RULE and scope["ok"] and scope["file_count"]<=1 and scope["function_count"]<=1):
            raise ValueError("Correction outside one file/function")
        rows.append({"round":iteration,"label":label,"source":current["id"],"error_step":(result.get("diagnosis") or {}).get("error_step"),
                     "correction_scope":scope,"status":result["status"],"stop":trace.get("stop"),"steps":len(trace["steps"]) if trace else None,
                     "passed":score.get("passed"),"patch_sha256":score.get("patch_sha256"),
                     "scope_rejections":sum(a.get("scope",{}).get("ok") is False for a in result["audit"])})
        save(FOLDER/f"branch{number}.json",{"branch":number,"rounds":rows})
        if score.get("passed") is not False or not trace.get("steps"):break
        current,previous=trace,result["diagnosis"]
    return {"branch":number,"rounds":rows}
