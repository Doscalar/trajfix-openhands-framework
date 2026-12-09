"""Opt-in standard Python PRNG profile for benchmark actor subprocesses.

This site hook leaves OS entropy, secrets/SystemRandom and applications' subsequent
explicit seeds alone. An existing image-provided sitecustomize still runs.
"""
import fcntl
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

_STORAGE = Path("/dev/shm/.openhands-replay-v2")


def _seed_current_process():
    lock = _STORAGE / "python-seed.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        path = _STORAGE/"python-seeds.json"
        record=json.loads(path.read_text())
        if not record["active"]:
            record["orphan"]=True
        args=getattr(sys,"orig_argv",sys.argv)
        name=hashlib.sha256(json.dumps([os.getcwd(),args[1:]],ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
        n=record["calls"].get(name,0)
        record["calls"][name]=n+1
        value=hashlib.sha256(f"{record['root']}|{record['step']}|{name}|{n}".encode()).digest()
        tmp=path.with_suffix(".new")
        tmp.write_text(json.dumps(record,separators=(",",":")));tmp.replace(path)
    random.seed(int.from_bytes(value,"big"))


def _original_site_hook():
    here=Path(__file__).resolve().parent
    paths=[p for p in sys.path if Path(p or os.getcwd()).resolve()!=here]
    spec=importlib.machinery.PathFinder.find_spec("sitecustomize",paths)
    if not spec or not spec.loader or spec.origin==__file__:return
    module=importlib.util.module_from_spec(spec)
    sys.modules["sitecustomize"]=module
    spec.loader.exec_module(module)


if not (sys.argv and sys.argv[0]=="/run/trajfix/replay-bin/mktemp"):
    _seed_current_process()
_original_site_hook()
