"""Resume only content-addressed range parts in this draw's project-local cache."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
import time
from pathlib import Path

ROOT = Path("/data0/luyz/TRAJFIX")
CACHE = ROOT/".runtime/swe_rebench_v21/blobs/sha256"
STAGE = ROOT/".runtime/swe_rebench_v21/draw400_v1/range_parts"
WIDTH = 16 * 2**20


def regular(p):
    try:return stat.S_ISREG(p.lstat().st_mode)
    except FileNotFoundError:return False


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*2**20),b""):h.update(b)
    return h.hexdigest()


def plan(hexid,size):
    if not re.fullmatch("[0-9a-f]{64}",hexid) or size<=0:raise ValueError("Invalid descriptor")
    part=STAGE/hexid;part.mkdir(mode=0o700,parents=True,exist_ok=True)
    if part.resolve()!=part or CACHE.resolve()!=CACHE:raise ValueError("Unexpected cache location")
    final=CACHE/hexid
    if regular(final) and final.stat().st_size==size and digest(final)==hexid:return {"complete":True}
    n=(size+WIDTH-1)//WIDTH
    prepared=part/"plan.json"
    if regular(prepared):
        record=json.loads(prepared.read_text())
        if record.get("size")!=size or record.get("width")!=WIDTH:raise ValueError("Mismatched partial plan")
    else:
        candidates=[p for p in CACHE.glob(hexid+".*.part") if regular(p) and 0<p.stat().st_size<=size and time.time()-p.stat().st_mtime>4]
        prefix=max(candidates,key=lambda p:p.stat().st_size,default=None)
        cut=0 if prefix is None else prefix.stat().st_size//WIDTH
        record={"size":size,"width":WIDTH,"prefix":prefix.name if cut else None,"prefix_blocks":cut}
        t=part/"plan.writing";t.write_text(json.dumps(record));t.replace(prepared)
    prefix=record["prefix"]
    if prefix and (not re.fullmatch(hexid+r"\.[a-f0-9]{32}\.part",prefix) or not regular(CACHE/prefix)
                   or (CACHE/prefix).stat().st_size < record["prefix_blocks"]*WIDTH):
        record.update(prefix=None,prefix_blocks=0)
        tmp=part/"plan.writing";tmp.write_text(json.dumps(record));tmp.replace(prepared)
    need=[]
    for i in range(record["prefix_blocks"],n):
        p=part/f"{i:06d}"
        if not regular(p) or p.stat().st_size!=min(WIDTH,size-i*WIDTH):need.append(i)
    return {"complete":False,"needed":need,"width":WIDTH,"prefix_blocks":record["prefix_blocks"],"count":n}


def commit(hexid,size):
    info=plan(hexid,size)
    if info.get("complete"):return info
    if info["needed"]:raise ValueError("Missing byte ranges")
    part=STAGE/hexid;rec=json.loads((part/"plan.json").read_text())
    final=CACHE/hexid;h=hashlib.sha256()
    tmp=None
    try:
        with tempfile.NamedTemporaryFile("wb",dir=CACHE,prefix=hexid+".",suffix=".assembling",delete=False) as out:
            tmp=Path(out.name)
            def copy(src,length):
                with src.open("rb") as f:
                    while length:
                        b=f.read(min(length,4*2**20))
                        if not b:raise ValueError("Truncated range data")
                        length-=len(b);h.update(b);out.write(b)
            if rec["prefix"]:copy(CACHE/rec["prefix"],rec["prefix_blocks"]*WIDTH)
            for k in range(rec["prefix_blocks"],info["count"]):
                copy(part/f"{k:06d}",min(WIDTH,size-k*WIDTH))
        if h.hexdigest()!=hexid or tmp.stat().st_size!=size:
            quarantine=STAGE/(hexid+".invalid-"+str(time.time_ns()))
            part.rename(quarantine)
            part.mkdir(mode=0o700)
            (part/"plan.json").write_text(json.dumps({"size":size,"width":WIDTH,"prefix":None,"prefix_blocks":0}))
            raise ValueError("Range hash mismatch; preserved evidence and reset for a clean pull")
        tmp.replace(final);tmp=None
        for k in range(rec["prefix_blocks"],info["count"]):
            p=part/f"{k:06d}"
            if regular(p):p.unlink()
        (part/"plan.json").unlink()
        try:part.rmdir()
        except OSError:pass
        return {"complete":True,"size":size,"sha256":hexid,"reused_prefix_bytes":rec["prefix_blocks"]*WIDTH}
    finally:
        if tmp is not None and tmp.exists():tmp.unlink()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("operation",choices=("plan","commit"));p.add_argument("hexid");p.add_argument("size",type=int)
    a=p.parse_args()
    if not re.fullmatch("[a-f0-9]{64}",a.hexid):raise ValueError("Invalid digest")
    STAGE.mkdir(parents=True,exist_ok=True)
    with (STAGE/(a.hexid+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print(json.dumps((plan if a.operation=="plan" else commit)(a.hexid,a.size),separators=(",",":")))
