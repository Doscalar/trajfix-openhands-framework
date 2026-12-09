#!/run/trajfix/python/bin/python3.12
"""Actor-private state receipts and the system mktemp adapter. Runs inside the offline sandbox."""
import base64
import collections
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

CONTROL = Path("/dev/shm/.openhands-replay-v2")
BIN = "/run/trajfix/replay-bin"
MAX_ENTRIES = 4096
MAX_HASH_BYTES = 64 * 1024 * 1024
MAX_EVENTS = 256
# These are shell bookkeeping, process IDs, automatic clocks/RNGs and the harness's prompt nonce.
# Application variables, options, cwd, aliases and functions are checked separately.
VOLATILE = set("""_ __qprev __oh_state_key PROMPT_COMMAND BASHPID PPID EPOCHREALTIME EPOCHSECONDS BASH_MONOSECONDS
RANDOM SRANDOM SECONDS HISTCMD LINENO BASH_ARGC BASH_ARGV BASH_LINENO BASH_SOURCE BASH_COMMAND
BASH_EXECUTION_STRING BASH_SUBSHELL FUNCNAME PIPESTATUS BASH_CMDS""".split())


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",",":")).encode()).hexdigest()


def write_control(filename, value):
    path = CONTROL / filename
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(value, ensure_ascii=True, separators=(",",":")))
    tmp.replace(path)


def _emit(proc):
    sys.stdout.buffer.write(proc.stdout)
    sys.stderr.buffer.write(proc.stderr)
    return proc.returncode


def _allocator():
    args=sys.argv[1:]
    path=os.pathsep.join(p for p in os.environ.get("PATH","").split(os.pathsep) if p != BIN)
    real=shutil.which("mktemp",path=path)
    if not real:
        sys.stderr.write("mktemp: system executable unavailable\n");return 127
    lock=CONTROL/"allocate.lock"
    with lock.open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        state=json.loads((CONTROL/"alloc.json").read_text())
        if not state["active"]:
            state["orphan"]=True;write_control("alloc.json",state)
            return _emit(subprocess.run([real,*args],capture_output=True))
        index=len(state["events"]);args_hash=fingerprint(args);cwd=os.getcwd()
        def reject(reason):
            state["error"]=reason;write_control("alloc.json",state)
            sys.stderr.write("mktemp replay: "+reason+"\n");return 1
        if index>=MAX_EVENTS:
            state["error"]="allocation event budget exceeded";write_control("alloc.json",state)
            return _emit(subprocess.run([real,*args],capture_output=True))
        wanted=state["expected"]
        if wanted is not None:
            if index>=len(wanted):return reject("unexpected allocation")
            event=wanted[index]
            if event.get("args_sha256")!=args_hash or event.get("cwd")!=cwd:return reject("allocation call order or cwd changed")
            if event.get("kind") in ("file","directory"):
                display=event.get("display","");target=Path(display)
                actual=(target.parent.resolve()/target.name)
                root=Path(state["repo"])
                if (not display or "\n" in display or "\x00" in display or target.name in ("",".","..")
                      or str(actual)!=event.get("path") or not (actual.is_relative_to("/tmp") or actual.is_relative_to(root))
                      or ".git" in actual.parts or event["mode"] & ~0o700):
                    return reject("invalid saved allocation")
                try:
                    if event["kind"]=="directory":os.mkdir(actual,event["mode"])
                    else:os.close(os.open(actual,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,event["mode"]))
                    os.chmod(actual,event["mode"])
                except OSError as err:return reject("cannot reserve recorded name: "+err.__class__.__name__)
                state["events"].append(event);write_control("alloc.json",state)
                sys.stdout.buffer.write(os.fsencode(display)+b"\n");return 0
        proc=subprocess.run([real,*args],capture_output=True)
        event={"args_sha256":args_hash,"cwd":cwd,"kind":"passthrough","code":proc.returncode,
               "stdout_sha256":hashlib.sha256(proc.stdout).hexdigest(),"stderr_sha256":hashlib.sha256(proc.stderr).hexdigest()}
        if proc.returncode==0 and not proc.stderr and proc.stdout.endswith(b"\n") and proc.stdout.count(b"\n")==1:
            display=os.fsdecode(proc.stdout[:-1]);p=Path(display)
            try:
                actual=p.parent.resolve()/p.name;s=actual.lstat()
                kind="directory" if stat.S_ISDIR(s.st_mode) else "file" if stat.S_ISREG(s.st_mode) else None
                if kind and (actual.is_relative_to("/tmp") or actual.is_relative_to(state["repo"])) and ".git" not in actual.parts:
                    event.update(kind=kind,display=display,path=str(actual),mode=stat.S_IMODE(s.st_mode))
            except (OSError,ValueError):pass
        if wanted is not None and event!=wanted[index]:return reject("system allocator result differs")
        state["events"].append(event);write_control("alloc.json",state)
        return _emit(proc)


def terminal_type(base):
    class JournalTerminal(base):
        def prompt_probe(self):
            # Values such as IFS may contain real newlines. Frame each name and declaration independently.
            return ("( builtin umask; builtin printf '\\0'; "
                    "while IFS= builtin read -r __oh_state_key; do "
                    "builtin printf '%s\\0' \"$__oh_state_key\"; builtin declare -p \"$__oh_state_key\"; "
                    "builtin printf '\\0'; done < <(builtin compgen -v); builtin printf '\\0'; "
                    "builtin alias -p; builtin printf '\\0'; builtin declare -f; builtin printf '\\0'; "
                    "builtin set +o; builtin shopt -p; builtin printf '\\0'; builtin dirs -p; builtin printf '\\0'; builtin trap -p ) > "
                    "/dev/shm/.openhands-replay-v2/shell; ")
        def command_file(self, cmd):
            path=CONTROL/("cmd-"+hashlib.sha256(cmd.encode()).hexdigest()+".sh")
            if path.is_symlink():raise ValueError("Unexpected replay command symlink")
            if not path.exists() or path.read_text()!=cmd:path.write_text(cmd)
            return str(path)
    return JournalTerminal


class ActorJournal:
    def __init__(self, repo, index_dir, *, overlay_tmp=False):
        self.repo=str(repo)
        self.overlay_tmp=overlay_tmp
        self.index=Path(index_dir)
        CONTROL.mkdir(mode=0o700,exist_ok=False)
        self.numeric=os.environ.pop("TRAJFIX_ACTOR_PYTHON_RNG",None)
        self.sequence=0
        if self.numeric:
            previous=os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"]="/run/trajfix/rng-site"+(os.pathsep+previous if previous else "")
            if os.environ.get("PYTHONHASHSEED") in (None,"","random"):
                os.environ["PYTHONHASHSEED"]=str(int(self.numeric[:8],16))
            write_control("python-seeds.json",{"root":self.numeric,"step":0,"calls":{},"orphan":False,"active":False})
        self.cache={};self.prior={}
        self.boot_pids=set()
        pid=os.getpid()
        while pid>0 and pid not in self.boot_pids:
            self.boot_pids.add(pid)
            fields=(Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()
            pid=int(fields[1])
        write_control("alloc.json",{"repo":self.repo,"active":False,"expected":None,"events":[],"error":None,"orphan":False})

    def begin(self, expected):
        self.sequence+=1
        if self.numeric:
            with (CONTROL/"python-seed.lock").open("a") as seedlock:
                fcntl.flock(seedlock,fcntl.LOCK_EX)
                previous=json.loads((CONTROL/"python-seeds.json").read_text())
                write_control("python-seeds.json",{"root":self.numeric,"step":self.sequence,"calls":{},"active":True,"orphan":previous["orphan"]})
        with (CONTROL/"allocate.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            old=json.loads((CONTROL/"alloc.json").read_text())
            write_control("alloc.json",{"repo":self.repo,"active":True,"events":[],"expected":expected,
                                       "error":"out-of-step allocation" if old.get("orphan") else None,"orphan":False})

    def _temps(self):
        current={};cache={};links={};cost=0;problem=None
        def visit(directory):
            nonlocal cost,problem
            for path in sorted(directory.iterdir()):
                if path==self.index or path==CONTROL:continue
                if len(current)>=MAX_ENTRIES:raise ValueError("temporary entry budget exceeded")
                st=path.lstat();name=str(path);mode=stat.S_IMODE(st.st_mode)
                if stat.S_ISDIR(st.st_mode):
                    current[name]=["d",mode,st.st_uid,st.st_gid];visit(path)
                elif stat.S_ISLNK(st.st_mode):current[name]=["l",st.st_uid,st.st_gid,os.readlink(path)]
                elif stat.S_ISREG(st.st_mode):
                    signature=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
                    prev=self.cache.get(name)
                    if prev and prev[0]==signature:checksum=prev[1]
                    else:
                        cost+=st.st_size
                        if cost>MAX_HASH_BYTES:raise ValueError("temporary content hash budget exceeded")
                        with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as fp:
                            opened=os.fstat(fp.fileno())
                            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev,opened.st_ino)!=signature[:2]:
                                raise ValueError("temporary file changed during open")
                            checksum=hashlib.file_digest(fp,"sha256").hexdigest()
                        end=path.lstat()
                        if (end.st_ino,end.st_size,end.st_mtime_ns,end.st_ctime_ns)!=signature[1:]:
                            raise ValueError("temporary file changed during capture")
                    current[name]=["f",mode,st.st_uid,st.st_gid,st.st_size,checksum,st.st_nlink];cache[name]=(signature,checksum)
                    if st.st_nlink>1:links.setdefault(signature[:2],[]).append(name)
                else:raise ValueError("unsupported temporary filesystem object")
        try:
            # For OCI tasks, untouched lower-layer /tmp contents are pinned by the image.
            # Its complete writable delta is observed by the host, including whiteouts.
            roots=(Path("/dev/shm"),) if self.overlay_tmp else (Path("/tmp"),Path("/dev/shm"))
            for root in roots:visit(root)
            for group in links.values():
                key=fingerprint(sorted(group))
                for name in group:current[name].append(key)
        except (OSError,ValueError) as exc:problem=str(exc)[:140]
        if problem:
            self.cache.update(cache);return {"complete":False,"reason":problem}
        delta={k:v for k,v in current.items() if self.prior.get(k)!=v}
        delta.update({k:None for k in self.prior.keys()-current.keys()})
        self.cache=cache;self.prior=current
        return {"complete":True,"sha256":fingerprint(current),"count":len(current),"delta":delta,"overlay_tmp":self.overlay_tmp}

    def _shell(self, terminal):
        if terminal is None:return {"started":False}
        exit_code=terminal.proc.poll()
        if exit_code is not None:
            # Terminal.execute starts a new interactive shell on the next call.
            return {"started":True,"quiescent":True,"exited":exit_code}
        if terminal.running:return {"started":True,"quiescent":False,"reason":"shell still running a command"}
        try:
            raw=(CONTROL/"shell").read_bytes()
            if len(raw)>2*1024*1024:raise ValueError("shell manifest exceeds budget")
            fields=iter(raw.split(b"\x00"))
            mask=next(fields)
            stable={}
            for name in fields:
                if not name:break
                if not re.fullmatch(br"[a-zA-Z_][a-zA-Z0-9_]*",name):
                    raise ValueError("unrecognized shell variable name")
                value=next(fields)
                key=name.decode("ascii")
                if key not in VOLATILE:stable[key]=hashlib.sha256(value).hexdigest()
            aliases,functions,options,dirs,traps=fields
            shellfds=Path("/proc")/str(terminal.proc.pid)/"fd"
            for fd in shellfds.iterdir():
                if fd.name in ("0","1","2"):continue
                if fd.name=="255" and os.readlink(fd)==os.readlink(shellfds/"0"):continue
                return {"started":True,"quiescent":False,"reason":"unrecorded persistent shell descriptor "+fd.name}
            def h(value):return hashlib.sha256(value).hexdigest()
            return {"started":True,"quiescent":True,"cwd":os.readlink(f"/proc/{terminal.proc.pid}/cwd"),"umask":mask.strip().decode(),
                    "variables":fingerprint(stable),"aliases":h(aliases),"functions":h(functions),"options":h(options),
                    "directory_stack":h(dirs),"traps":h(traps)}
        except (OSError,ValueError,UnicodeError,StopIteration) as exc:
            return {"started":True,"quiescent":False,"reason":str(exc)[:140]}

    def state(self, terminal, *, finish=False):
        with (CONTROL/"allocate.lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            data=json.loads((CONTROL/"alloc.json").read_text())
            expected=data["expected"]
            if finish and expected is not None and len(expected)!=len(data["events"]):data["error"]="missing allocation events"
            data["active"]=False;write_control("alloc.json",data)
        ignored=set(self.boot_pids)|{os.getpid()}
        if terminal is not None:ignored.add(terminal.proc.pid)
        processes=[]
        for p in Path("/proc").iterdir():
            if not p.name.isdigit() or int(p.name) in ignored:continue
            try:
                state=(p/"stat").read_text().rsplit(")",1)[1].split()[0]
                if state not in ("X","Z"):processes.append((p/"comm").read_text().strip())
            except (FileNotFoundError,ProcessLookupError):pass
        seed_info={}
        if self.numeric:
            with (CONTROL/"python-seed.lock").open("a") as seedlock:
                fcntl.flock(seedlock,fcntl.LOCK_EX)
                seedlog=json.loads((CONTROL/"python-seeds.json").read_text())
                seedlog["active"]=False;write_control("python-seeds.json",seedlog)
                seed_info={"python_seed_calls":seedlog["calls"],"unscoped_python":seedlog["orphan"]}
        return {**seed_info,"temp":self._temps(),"shell":self._shell(terminal),"live_processes":dict(collections.Counter(processes)),
                "allocation_error":data.get("error"),"allocations":data["events"] if finish else []}


if __name__=="__main__":
    raise SystemExit(_allocator())


def restore_data(checkout, req):
    op=req["op"]
    if op=="restore_data_batch":
        items=req["records"]
        if (not isinstance(items,list) or not 0<len(items)<=50000
                or sum(len(v.get("data","")) for v in items)>48*1024*1024
                or len({v["name"] for v in items})!=len(items)):
            raise ValueError("Invalid bounded data recovery batch")
        for item in items:_restore_data_file(checkout, item,bootstrap=bool(req.get("bootstrap")))
        return {"objects":len(items)}
    if op in ("restore_boot_file","restore_state_file"):
        return _restore_data_file(checkout, req,bootstrap=op=="restore_boot_file")
    raise ValueError("Unknown state restoration operation")


def _restore_data_file(checkout, req, *, bootstrap):
    if checkout.journal is None:
        raise ValueError("Data restoration requires an instrumented actor")
    if bootstrap and (checkout.terminal is not None or checkout.editor is not None):
        raise ValueError("Bootstrap restoration is only allowed before the first actor action")
    if checkout.terminal is not None and checkout.terminal.proc.poll() is None and checkout.terminal.running:
        raise ValueError("Data restoration is not safe while the shell is running a command")
    name=Path(req["name"]);parts=name.parts
    if (not parts or name.is_absolute() or ".." in parts or ".git" in parts
            or set(parts).intersection({".ssh",".aws",".gnupg"}) or parts[0] in ("proc","dev","sys","run","etc","usr","bin","sbin","lib","lib64")):
        raise ValueError("Invalid bootstrap target")
    op=req.get("operation","replace")
    if op not in ("replace","create","remove"):raise ValueError("Unsupported checkpoint operation")
    data=base64.b64decode(req.get("data",""),validate=True)
    if op!="remove" and (len(data)>1024*1024 or hashlib.sha256(data).hexdigest()!=req["wanted"]):
        raise ValueError("Invalid checkpoint contents")
    fd=os.open("/",os.O_RDONLY|os.O_DIRECTORY)
    try:
        for parent in parts[:-1]:
            child=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
            os.close(fd);fd=child
        leaf=parts[-1]
        if op=="create":
            mode=req["mode"]
            if type(mode) is not int or not 0<=mode<=0o777 or mode & ~0o666:
                raise ValueError("Checkpoint can only create non-executable regular data files")
            newfd=os.open(leaf,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,mode,dir_fd=fd)
            with os.fdopen(newfd,"wb") as stream:
                stream.write(data);stream.flush();os.fchmod(stream.fileno(),mode)
        else:
            flags=os.O_RDWR if op=="replace" else os.O_RDONLY
            with os.fdopen(os.open(leaf,flags|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd),"r+b" if op=="replace" else "rb") as stream:
                st=os.fstat(stream.fileno())
                if (not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or st.st_mode&0o111
                        or st.st_size>1024*1024 or hashlib.sha256(stream.read()).hexdigest()!=req["current"]):
                    raise ValueError("Live checkpoint object changed")
                if op=="remove":
                    live=os.stat(leaf,dir_fd=fd,follow_symlinks=False)
                    if (live.st_dev,live.st_ino)!=(st.st_dev,st.st_ino):raise ValueError("Checkpoint path changed")
                    os.unlink(leaf,dir_fd=fd)
                else:
                    stream.seek(0);stream.write(data);stream.truncate();stream.flush()
    finally:os.close(fd)
    return {"restored":str(name)}

