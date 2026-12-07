"""Public repository metadata resolver. The SSH connection is provided by the connected-side transport."""
import concurrent.futures as cf
import datetime
import json
import re
import threading
import time
from html import unescape
from urllib.parse import urlparse

import requests

REMOTE = "/data0/luyz/TRAJFIX/data/swe_rebench_v21/draw400_v1/inputs"
local = threading.local()
clock_lock = threading.Lock()
next_request = 0.0


def request(url, **opts):
    global next_request
    with clock_lock:
        when = max(next_request, time.monotonic())
        next_request = when + 0.22
    time.sleep(max(0, when - time.monotonic()))
    if not hasattr(local, "http"):
        local.http = requests.Session()
        local.http.headers.update({"User-Agent": "SWE-rebench-external-training-pool-metadata/1.0"})
    return local.http.get(url,timeout=(10,25),**opts)


def resolve(name):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name):
        return {"requested":name,"status":"invalid_repo_name"}
    url = "https://github.com/" + name
    for attempt in range(5):
        try:
            with request(url, stream=True) as reply:
                if reply.status_code in (404,410,451):
                    return {"requested":name,"status":"public_repo_unavailable","http":reply.status_code,"url":reply.url}
                if reply.status_code == 429:
                    wait = int(reply.headers.get("Retry-After","60"))
                    time.sleep(max(wait, 1))
                    continue
                reply.raise_for_status()
                buf = bytearray()
                for data in reply.iter_content(8192):
                    buf.extend(data)
                    if b'octolytics-dimension-repository_nwo' in buf and (b'octolytics-dimension-repository_public' in buf or b'</head>' in buf):
                        break
                    if len(buf)>330000 or b'</head>' in buf:
                        break
                num=re.search(rb'name="octolytics-dimension-repository_id"\s+content="(\d+)"',buf)
                full=re.search(rb'name="octolytics-dimension-repository_nwo"\s+content="([^"]+)"',buf)
                if num and full:
                    canonical=unescape(full[1].decode()).casefold()
                    if urlparse(reply.url).netloc != "github.com":
                        raise ValueError("Unexpected GitHub identity origin")
                    return {"requested":name,"status":"ok","canonical":canonical,"github_id":int(num[1]),
                            "url":reply.url,"source":"github_repository_page"}
            api="https://api.github.com/repos/"+name
            with request(api) as reply:
                if reply.status_code in (404,410,451):return {"requested":name,"status":"public_repo_unavailable","http":reply.status_code,"url":reply.url}
                if reply.status_code in (403,429) and reply.headers.get("X-RateLimit-Remaining")=="0":
                    time.sleep(max(2,int(reply.headers.get("X-RateLimit-Reset",time.time()+30))-time.time()+1))
                    continue
                reply.raise_for_status()
                doc=reply.json()
                return {"requested":name,"status":"ok","canonical":doc["full_name"].casefold(),"github_id":int(doc["id"]),
                        "url":reply.url,"source":"github_repository_api"}
        except (requests.RequestException,ValueError,KeyError) as exc:
            last=type(exc).__name__+" "+str(exc)[:220]
            time.sleep(1+attempt)
    return {"requested":name,"status":"retry_identity","detail":locals().get("last","rate limited")}


def run(ssh):
    fs=ssh.open_sftp()
    with fs.open(REMOTE+"/repositories.json","rb") as f:names=json.load(f)
    target=REMOTE+"/identities.jsonl"
    cached={}
    try:
        with fs.open(target,"rb") as f:
            for line in f:
                if line.strip():
                    record=json.loads(line)
                    if record["status"] in ("ok","public_repo_unavailable","invalid_repo_name"):
                        cached[record["requested"]]=record
    except FileNotFoundError:pass
    todo=[n for n in names if n not in cached]
    print("Repository identities",len(names),"cached",len(cached),"to resolve",len(todo),flush=True)
    with fs.open(target,"ab",bufsize=32768) as out, cf.ThreadPoolExecutor(max_workers=6) as pool:
        for i,rec in enumerate(pool.map(resolve,todo),1):
            rec["checked_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
            out.write((json.dumps(rec,separators=(",",":"))+"\n").encode())
            if i%8==0 or i==len(todo):out.flush()
            if i%250==0 or i==len(todo):print("Identity records completed",len(cached)+i,"/",len(names),flush=True)
    fs.close()
