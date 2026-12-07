"""Reload only the draw coordinator while preserving active, separately isolated verifier jobs."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from catalog import EVIDENCE, ROOT, WORK, save


def main(workers):
    pid=json.loads((WORK/"supervisor.json").read_text())["pid"]
    process=Path("/proc")/str(pid)
    if process.joinpath("cwd").resolve()!=ROOT or b"scripts/swe_draw400/supervisor.py" not in (process/"cmdline").read_bytes():
        raise ValueError("Unexpected coordinator identity")
    script=str(ROOT/"scripts/swe_draw400/private_grade.sh")
    os.kill(pid,signal.SIGSTOP)
    time.sleep(.3)
    try:
        old=WORK/"adopt.json"
        running={r["id"]:r for r in (json.loads(old.read_text()) if old.exists() else [])}
        for path in process.joinpath("task").glob("*/children"):
            for cid in path.read_text().split():
                try:argv=(Path("/proc")/cid/"cmdline").read_bytes().decode().split("\0")
                except FileNotFoundError:continue
                if script not in argv:continue
                idx=argv.index(script);name=argv[idx+1];num=int(argv[idx+3]);row=json.loads((EVIDENCE/"cases"/name/"input/rank.json").read_text())
                running[name]={"id":name,"lang":row["lang"],"attempt":num,"pid":int(cid)}
        for case in (EVIDENCE/"cases").iterdir():
            if case.name in running or (case/"verdict.json").exists() or (case/"infra_review.json").exists():continue
            files=sorted(case.glob("attempt-*/result.json"));retry=case/"retry.json"
            if not files or (retry.exists() and retry.stat().st_mtime>=files[-1].stat().st_mtime):continue
            result=json.loads(files[-1].read_text())
            running[case.name]={"id":case.name,"lang":result["lang"],"attempt":result["attempt"],"pid":0}
        save(WORK/"adopt.json",list(running.values()))
        os.kill(pid,signal.SIGTERM)
    finally:
        try:os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
    with (WORK/"supervisor.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
    env={**os.environ,"TRAJFIX_DRAW_CONTROL_WORKERS":str(workers),"PYTHONDONTWRITEBYTECODE":"1",
         "HOME":str(ROOT/".runtime/openhands_teacher/home"),"TMPDIR":str(ROOT/".runtime/openhands_teacher/tmp")}
    with (EVIDENCE/"supervisor.log").open("ab") as log:
        p=subprocess.Popen([str(ROOT/".runtime/venv/bin/python"),"-B","-u","scripts/swe_draw400/supervisor.py"],
                           stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT,env=env)
    print("coordinator",p.pid,"workers",workers,"adopted",len(running),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--workers",type=int,required=True);args=ap.parse_args()
    main(args.workers)
