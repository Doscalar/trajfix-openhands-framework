"""Official SWE-bench evaluation in isolated issue images, retaining raw reports and coverage."""
import concurrent.futures as cf
import contextlib
import fcntl
import hashlib
import re
import shlex
import subprocess
import time
import uuid
from common500 import *
from sandbox500 import OfficialSandbox as Sandbox
from trajfix_runner import TASK
from swebench.harness.constants import MAP_REPO_TO_EXT,START_TEST_OUTPUT,END_TEST_OUTPUT
from swebench.harness.test_spec.test_spec import TestSpec
from swebench.harness.grading import get_eval_report,get_logs_eval
CANON=read(STUDY/"private/rows"/(TASK["instance_id"]+".json"))
SITE=casepath(TASK["instance_id"])
F=tests(CANON["FAIL_TO_PASS"]);P=tests(CANON["PASS_TO_PASS"])
SPEC=TestSpec(instance_id=CANON["instance_id"],repo=CANON["repo"],version=CANON["version"],repo_script_list=[],env_script_list=[],eval_script_list=[],
    arch="x86_64",FAIL_TO_PASS=F,PASS_TO_PASS=P,language=MAP_REPO_TO_EXT[CANON["repo"]],docker_specs={},namespace="swebench")
def testpaths(patch):
    return set(re.findall(r'^diff --git a/.*? b/(.*?)$',patch,re.M))
def implementation(patch):
    chunks=re.split(r"(?=^diff --git )",patch,flags=re.M);kept=[];removed=[];official=testpaths(CANON["test_patch"])
    for block in chunks:
        if not block.strip():continue
        first=block.splitlines()[0];p=first.split(" b/",1)[-1];parts=Path(p).parts;name=Path(p).name
        istest=(any(t.lower() in ("tests","test","testing") for t in parts[:-1]) or name.startswith("test_") or name.endswith("_test.py")
                or name in ("tests.py","conftest.py") or p in official and ("test" in p.lower()))
        if istest:removed.append(p)
        else:kept.append(block)
    return "".join(kept),removed
def readscore(folder):
    return read(folder/"score.json")
def scan_infra(text):
    return any(x in text for x in ("No space left on device","mount: permission denied","bwrap: Creating new namespace failed","unshare: unshare failed","Read-only file system: '/testbed'"))
def prep_env(folder,patch):
    commands=("git apply --verbose --whitespace=nowarn -","git apply --verbose --whitespace=nowarn --reject -","patch --batch --fuzz=5 -p1")
    attempts=[]
    for ix,cmd in enumerate(commands):
        env=Sandbox(folder/("state_"+str(ix)+"_"+uuid.uuid4().hex[:6]))
        if not patch.strip():return env,attempts
        res=env.shell(cmd,data=patch,timeout=180)
        attempts.append({"command":cmd,"code":res["returncode"],"output":res["output"][-6000:]})
        if res["returncode"]==0:return env,attempts
        if scan_infra(res["output"]):raise RuntimeError("Infrastructure while applying patch: "+res["output"][-220:])
    return None,attempts
def grade(folder,patch,kind="candidate"):
    folder.mkdir(parents=True,exist_ok=True);patch_hash=hashlib.sha256(patch.encode()).hexdigest()
    if (folder/"score.json").exists():
        val=readscore(folder);assert val["patch_sha256"]==patch_hash;return val
    env,attempts=prep_env(folder,patch)
    atomic(folder/"patch_application.json",attempts)
    script=CANON["eval_script"];textfile(folder/"eval.sh",script)
    score={"instance_id":TASK["instance_id"],"kind":kind,"patch_sha256":patch_hash,"nonempty":bool(patch.strip()),"f2p_total":len(F),"p2p_total":len(P)}
    if env is None:
        if kind=="gold":raise RuntimeError("Official reference patch does not apply")
        textfile(folder/"test_output.txt","Candidate patch did not apply in the official checkout.\n"+json.dumps(attempts,ensure_ascii=False))
        off={TASK["instance_id"]:{"patch_exists":True,"patch_is_None":False,"patch_successfully_applied":False,"resolved":False}}
        score.update(resolved=False,reason="candidate_patch_does_not_apply",f2p_pass=None,p2p_pass=None,individually_parsed=0)
    else:
        start=time.time()
        env.official_eval=True
        fixture=STUDY/"runtime/public_web"/TASK["instance_id"]/"fixture.json"
        with ((STUDY/"runtime/public_web_grading.lock").open("a") if fixture.is_file() else contextlib.nullcontext()) as lease:
            if lease is not None:fcntl.flock(lease,fcntl.LOCK_EX)
            result=env.shell("bash -s",data=script,timeout=1800)
        score["public_fixture_policy_sha256"]=sha(fixture) if fixture.is_file() else None
        score["pypi_wheel_fixture"]=(STUDY/"runtime/wheels"/TASK["instance_id"]/"source.json").is_file()
        score["sqlite_compat"]=(STUDY/"runtime/sqlite_compat"/TASK["instance_id"]/"verified.json").is_file()
        score["httpbin_fixture"]=(STUDY/"runtime/requests_fixture"/TASK["instance_id"]/"manifest.json").is_file()
        log=folder/"test_output.txt";textfile(log,result["output"])
        if scan_infra(result["output"]):raise RuntimeError("Infrastructure signature in official test output")
        if START_TEST_OUTPUT not in result["output"] or END_TEST_OUTPUT not in result["output"]:
            raise RuntimeError("Official test markers missing; exit "+str(result["returncode"]))
        parsed,valid=get_logs_eval(SPEC,str(log))
        before=result["output"].split(START_TEST_OUTPUT)[0]
        bad_hidden=bool(re.search(r"(?m)^error: (?:patch failed:|.*patch does not apply|.*already exists in working directory)",before))
        pred={"instance_id":TASK["instance_id"],"model_name_or_path":MODEL,"model_patch":patch}
        off=get_eval_report(SPEC,pred,str(log),include_tests_status=True);official=off[TASK["instance_id"]]
        missing=[k for k in F+P if k not in parsed]
        if not valid and not bad_hidden:raise RuntimeError("Official grader did not recognize the run")
        required=official.get("tests_status",{})
        full=bool(official.get("resolved"))
        if full and (bad_hidden or missing):raise RuntimeError("Reported success lacks valid official test coverage")
        if not parsed and not bad_hidden:
            test_section=result["output"].split(START_TEST_OUTPUT,1)[-1].split(END_TEST_OUTPUT,1)[0]
            changed_paths=testpaths(patch)
            changed_in_error=any(path in test_section for path in changed_paths)
            collection_error=bool(re.search(r"(?:SyntaxError|IndentationError|ImportError|ModuleNotFoundError|NameError|TypeError|AttributeError|ConftestImportFailure|INTERNALERROR|ERROR collecting)",test_section))
            candidate_error=("Traceback (most recent call last)" in test_section or (changed_in_error and collection_error))
            if kind in ("gold","noop") or not candidate_error or not (SITE/"calibrated.json").exists():
                raise RuntimeError("Official test runner did not emit interpretable results")
            reason="candidate_interrupted_test_collection"
        elif bad_hidden:reason="candidate_conflicts_with_evaluation_patch"
        elif full:reason="official_all_pass"
        elif missing:reason="official_unresolved_partial_log_coverage"
        else:reason="official_tests_failed"
        score.update(resolved=full and not bad_hidden,reason=reason,individually_parsed=len(set(F+P).intersection(parsed)),missing_official_ids=missing,
                f2p_pass=len(required.get("FAIL_TO_PASS",{}).get("success",[])) if required else None,
                p2p_pass=len(required.get("PASS_TO_PASS",{}).get("success",[])) if required else None,
                official_script_exit=result["returncode"],seconds=round(time.time()-start,2))
    atomic(folder/"report.json",off)
    score.update(report=relative(folder/"report.json"),log=relative(folder/"test_output.txt"),official_script_sha256=sha(folder/"eval.sh"))
    atomic(folder/"score.json",score)
    return score
def controls():
    p=SITE/"controls";p.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        vals=list(ex.map(lambda pair:grade(p/pair[0],pair[1],pair[0]),[("gold",CANON["patch"]),("noop","")]))
    gold,noop=vals
    supplement=SITE/"coverage_amendment.json";annotation=None
    if supplement.is_file():
        annotation=read(supplement)
        if not gold["resolved"] or not supplemental_pass(gold)["passed"] or supplemental_pass(noop)["passed"]:
            raise RuntimeError("Issue-specific official tests do not validate against both controls")
    elif not gold["resolved"] or noop["resolved"]:
        raise RuntimeError("Benchmark control anomaly: gold="+str(gold["resolved"])+" noop="+str(noop["resolved"]))
    atomic(SITE/"controls.json",{"gold":gold,"noop":noop,"coverage_amendment":annotation})
def supplemental_pass(score):
    manifest=SITE/"coverage_amendment.json"
    if not manifest.is_file():return {"required":False,"passed":True}
    keys=read(manifest)["supplementary_targets"];parsed,valid=get_logs_eval(SPEC,str(ROOT/score["log"]))
    states={k:parsed.get(k,"NOT_REPORTED") for k in keys}
    return {"required":True,"passed":bool(valid and all(v=="PASSED" for v in states.values())),"individual_official_suite_tests":states}
def validate_round(folder,repeat=False):
    raw=(folder/"model.patch").read_bytes().decode("utf-8");scores=grade(folder/"evaluation",raw)
    clean,changed=implementation(raw);out={"official":scores,"test_files_changed":changed}
    extra=supplemental_pass(scores);out["supplemental_target_check"]=extra
    ok=scores["resolved"] and bool(raw.strip()) and extra["passed"];failure=scores
    if ok and changed:
        alt=grade(folder/"implementation_only",clean);out["implementation_only"]=alt
        out["implementation_only_supplement"]=supplemental_pass(alt)
        if not alt["resolved"] or not out["implementation_only_supplement"]["passed"]:ok=False;failure=alt
    if ok and repeat:
        second=grade(folder/"independent_repeat",raw);out["independent_repeat"]=second
        out["repeat_supplement"]=supplemental_pass(second)
        if not second["resolved"] or not out["repeat_supplement"]["passed"]:
            raise RuntimeError("Independent clean repeat disagreed with positive result")
    out["verified"]=ok;out["diagnosis_log"]=failure["log"]
    atomic(folder/"outcome.json",out);return out
