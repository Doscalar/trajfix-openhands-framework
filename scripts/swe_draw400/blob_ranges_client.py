"""Fixed-size, resumable byte ranges for large, already-authorized public OCI blobs."""
import concurrent.futures as cf
import io
import json
import re
import shlex
import threading
import time
import uuid
from urllib.parse import urlparse

import requests

ROOT="/data0/luyz/TRAJFIX"
STAGE=ROOT+"/.runtime/swe_rebench_v21/draw400_v1/range_parts"


class NoRanges(Exception):
    pass


class RangeTransfer:
    def __init__(self, workers=16, gate=None):
        self.pool=cf.ThreadPoolExecutor(max_workers=workers)
        self.local=threading.local()
        self.mutex=threading.Lock()
        self.locks={}
        self.plain=set()
        self.gate=gate

    def close(self):
        self.pool.shutdown(wait=True)

    def call(self,ssh,kind,h,size):
        args=["python3","-B",ROOT+"/scripts/swe_draw400/blob_parts.py",kind,h,str(size)]
        _,out,err=ssh.exec_command(shlex.join(args),timeout=900)
        b=out.read();details=err.read();rc=out.channel.recv_exit_status()
        if rc:raise RuntimeError("Server OCI range "+kind+" failed: "+details.decode(errors="replace")[-320:])
        return json.loads(b)

    def piece(self,ssh,url,h,size,i,width,on_response):
        if self.gate:self.gate()
        if not hasattr(self.local,"http"):self.local.http=requests.Session()
        start=i*width;end=min(start+width,size)-1
        with self.local.http.get(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                                 stream=True,timeout=(15,120)) as r:
            if on_response:on_response("blobs",r)
            if r.status_code==200:raise NoRanges("Server returned the full representation")
            r.raise_for_status()
            if r.status_code!=206 or r.headers.get("Content-Range","")!=f"bytes {start}-{end}/{size}":
                raise NoRanges("Server did not honor the requested byte range")
            if "Content-Length" in r.headers and int(r.headers["Content-Length"])!=end-start+1:
                raise ValueError("Range length differs from its descriptor")
            buf=io.BytesIO()
            for chunk in r.iter_content(1024*1024):
                buf.write(chunk)
                if buf.tell()>end-start+1:raise ValueError("Oversized range")
        if buf.tell()!=end-start+1:raise ValueError("Incomplete range")
        buf.seek(0)
        path=STAGE+"/"+h+"/"+f"{i:06d}";tmp=path+"."+uuid.uuid4().hex+".tmp"
        with ssh.open_sftp() as sf:
            try:
                sf.putfo(buf,tmp,file_size=end-start+1,confirm=True)
                sf.posix_rename(tmp,path)
            finally:
                try:sf.remove(tmp)
                except FileNotFoundError:pass
        return i

    def transfer(self,ssh,desc,fetch,on_response=None):
        h=desc["digest"][7:];size=desc["size"]
        if not re.fullmatch("[0-9a-f]{64}",h):raise ValueError("Invalid OCI digest")
        if size<64*2**20:return False
        with self.mutex:lock=self.locks.setdefault(h,threading.Lock())
        with lock:
            if h in self.plain:return False
            plan=self.call(ssh,"plan",h,size)
            if plan["complete"]:return True
            waiting=set()
            try:
                if plan["needed"]:
                    if self.gate:self.gate()
                    with fetch("blobs",desc["digest"],follow=False) as ticket:
                        target=ticket.headers.get("Location")
                        if not ticket.is_redirect or not target or urlparse(target).scheme!="https":
                            self.plain.add(h);return False
                    choices=iter(plan["needed"])
                    def advance():
                        i=next(choices,None)
                        if i is not None:waiting.add(self.pool.submit(self.piece,ssh,target,h,size,i,plan["width"],on_response))
                    for _ in range(3):advance()
                    while waiting:
                        done,_=cf.wait(waiting,return_when=cf.FIRST_COMPLETED)
                        waiting.difference_update(done)
                        for f in done:f.result()
                        for _ in done:advance()
                self.call(ssh,"commit",h,size)
                return True
            except NoRanges:
                self.plain.add(h);return False
            finally:
                for f in waiting:f.cancel()
                if waiting:cf.wait(waiting)
