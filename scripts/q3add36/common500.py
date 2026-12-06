"""Shared, experiment-local paths and atomic state utilities."""
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/"results/qwen3_8b_trajfix_add36_400_100_v1"
PREVIOUS=ROOT/"results/trajfix_five_20261202"
MODEL="Qwen3-8B"
LIMIT=20
def read(path):
    with path.open(encoding="utf-8") as f:return json.load(f)
def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+"."+uuid.uuid4().hex+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,separators=(",",":"))
        f.write("\n")
    tmp.replace(path)
def textfile(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+"."+uuid.uuid4().hex+".tmp")
    tmp.write_text(value,encoding="utf-8");tmp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def journal(path,event):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("a",encoding="utf-8") as f:f.write(json.dumps({"unix":time.time(),**event},ensure_ascii=False)+"\n")
def casepath(name):
    assert re.fullmatch(r"[a-zA-Z0-9_.-]+__[a-zA-Z0-9_.-]+-\d+",name)
    return STUDY/"cases"/name
def tests(value):return json.loads(value) if isinstance(value,str) else value
def relative(path):return str(path.relative_to(ROOT))
