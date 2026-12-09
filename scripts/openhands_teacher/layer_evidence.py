"""Fingerprint persistent writes left in an actor's private overlay, including ignored files.

Read only the per-sandbox upper layer. Symlinks are recorded, never followed, and a
capture that cannot inspect every supported object stays explicitly incomplete.
"""
import hashlib
import json
import os
import stat
import tempfile
from task import ROOT
from pathlib import Path

MAX_ENTRIES = 20000
MAX_CHANGED_BYTES = 256 * 1024 * 1024
IO_PROFILES = {"standard": (MAX_ENTRIES, MAX_CHANGED_BYTES), "build": (50000, 2 * 1024**3), "deep-build": (100000, 8 * 1024**3)}
MAX_INIT_FILE_BYTES = 1024 * 1024
MAX_INIT_TOTAL_BYTES = 16 * 1024 * 1024
INIT_OBJECTS = ROOT/"data/openhands_replay/bootstrap_files"
_OPEN = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class WritableLayer:
    def __init__(self, upper, workdir, *, overlay_tmp=False, private_index=None, lowerdirs=(), profile="standard"):
        self.max_entries, self.max_bytes = IO_PROFILES[profile]
        self.upper = Path(upper)
        self.lowerdirs = tuple(Path(x) for x in lowerdirs)
        self.git_index = (Path(workdir.lstrip("/")) / ".git/index").as_posix()
        self.overlay_tmp = overlay_tmp
        self.private_index = "tmp/" + private_index if private_index else None
        self.cache = {}
        self.previous = {}

    def capture(self):
        manifest, cache, links = {}, {}, {}
        scanned = 0

        def visit(parent, name, rel):
            nonlocal scanned
            if rel == self.private_index:
                return
            if len(manifest) >= self.max_entries:
                raise ValueError("overlay entry budget exceeded")
            observed = os.stat(name, dir_fd=parent, follow_symlinks=False)
            mode = observed.st_mode
            entry = [stat.S_IMODE(mode), observed.st_uid, observed.st_gid]
            display = "/proc/self/fd/" + str(parent) + "/" + name
            attrs = sorted((k, hashlib.sha256(os.getxattr(display,k,follow_symlinks=False)).hexdigest())
                           for k in os.listxattr(display,follow_symlinks=False))
            entry.append(attrs)
            if stat.S_ISDIR(mode):
                manifest[rel] = ["dir", *entry]
                fd = os.open(name, _OPEN | os.O_DIRECTORY, dir_fd=parent)
                try:
                    st = os.fstat(fd)
                    if (st.st_dev,st.st_ino)!=(observed.st_dev,observed.st_ino):
                        raise ValueError("overlay directory changed during capture")
                    for child in sorted(os.listdir(fd)):
                        visit(fd, child, rel + "/" + child)
                finally:
                    os.close(fd)
            elif stat.S_ISLNK(mode):
                manifest[rel] = ["link", *entry, os.readlink(name, dir_fd=parent)]
            elif stat.S_ISCHR(mode) and observed.st_rdev == os.makedev(0,0):
                manifest[rel] = ["whiteout", *entry]
            elif stat.S_ISREG(mode):
                if rel == self.git_index:
                    # The worker records actual staged entries/flags; Git's binary index also embeds stat/inode caches.
                    manifest[rel] = ["git-index", *entry]
                    return
                identity=(observed.st_dev,observed.st_ino,observed.st_size,observed.st_mtime_ns,observed.st_ctime_ns)
                known=self.cache.get(rel)
                if known and known[0]==identity:
                    checksum=known[1]
                else:
                    scanned += observed.st_size
                    if scanned>self.max_bytes:raise ValueError("overlay changed-byte budget exceeded")
                    flags=_OPEN | os.O_NONBLOCK
                    with os.fdopen(os.open(name,flags,dir_fd=parent),"rb") as stream:
                        st=os.fstat(stream.fileno())
                        if not stat.S_ISREG(st.st_mode) or (st.st_dev,st.st_ino)!=(observed.st_dev,observed.st_ino):
                            raise ValueError("overlay file changed before hashing")
                        checksum=hashlib.file_digest(stream,"sha256").hexdigest()
                        end=os.fstat(stream.fileno())
                        if (end.st_dev,end.st_ino,end.st_size,end.st_mtime_ns,end.st_ctime_ns)!=identity:
                            raise ValueError("overlay file changed while hashing")
                cache[rel]=(identity,checksum)
                manifest[rel]=["file",*entry,observed.st_size,checksum,observed.st_nlink]
                if observed.st_nlink>1:
                    links.setdefault(identity[:2],[]).append(rel)
            else:
                raise ValueError("unsupported overlay object at " + rel)

        try:
            fd=os.open(self.upper,_OPEN | os.O_DIRECTORY)
            try:
                for name in sorted(os.listdir(fd)):
                    # /tmp and /dev/shm have their own in-container manifests, /proc and /dev are mounts.
                    if name not in ("dev","proc") and (name!="tmp" or self.overlay_tmp):
                        visit(fd,name,name)
            finally:
                os.close(fd)
        except (OSError,ValueError) as error:
            self.cache.update(cache)
            return {"complete":False,"reason":str(error)[:200]}
        # Persist file group topology independently of filesystem-assigned inode numbers.
        for paths in links.values():
            group=fingerprint(sorted(paths))
            for path in paths:manifest[path].append(group)
        changes={name:value for name,value in manifest.items() if self.previous.get(name)!=value}
        changes.update({name:None for name in self.previous.keys()-manifest.keys()})
        try:
            objects=self.archive_files(changes)
        except (OSError,ValueError) as error:
            self.cache.update(cache)
            return {"complete":False,"reason":str(error)[:200]}
        self.cache, self.previous = cache, manifest
        return {"complete":True,"sha256":fingerprint(manifest),"entries":len(manifest),"delta":changes,"objects":objects}

    @staticmethod
    def restorable_name(name, entry):
        parts=Path(name).parts
        return (entry is not None and len(entry)==8 and entry[0]=="file" and not entry[1] & 0o111
                and entry[5]<=MAX_INIT_FILE_BYTES and entry[-1]==1 and bool(parts)
                and not Path(name).is_absolute() and ".." not in parts and ".git" not in parts
                and not set(parts).intersection({".ssh",".aws",".gnupg"})
                and parts[0] not in ("dev","sys","proc","run","etc","usr","bin","sbin","lib","lib64"))

    def absent_from_image(self, name):
        """Only remove/create generated upper files when no underlying image path can be hidden."""
        if not self.lowerdirs:return False
        parts=Path(name).parts
        for root in self.lowerdirs:
            fd=os.open(root,_OPEN|os.O_DIRECTORY)
            try:
                for parent in parts[:-1]:
                    sub=os.open(parent,_OPEN|os.O_DIRECTORY,dir_fd=fd)
                    os.close(fd);fd=sub
                os.stat(parts[-1],dir_fd=fd,follow_symlinks=False)
                return False
            except FileNotFoundError:
                continue
            except OSError:
                return False
            finally:
                os.close(fd)
        return True

    def archive_files(self, entries):
        result={};used=0
        eligible = ((k,v) for k,v in entries.items() if self.restorable_name(k,v))
        for name,entry in sorted(eligible,key=lambda kv:(kv[1][5],kv[0])):
            if used+entry[5]>MAX_INIT_TOTAL_BYTES:
                continue
            # The upper is private to this actor. Walk descriptor-relative with no symlink traversal.
            fd=os.open(self.upper,_OPEN|os.O_DIRECTORY)
            try:
                parts=Path(name).parts
                for parent in parts[:-1]:
                    sub=os.open(parent,_OPEN|os.O_DIRECTORY,dir_fd=fd);os.close(fd);fd=sub
                with os.fdopen(os.open(parts[-1],_OPEN|os.O_NONBLOCK,dir_fd=fd),"rb") as f:
                    if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                        raise ValueError("Bootstrap object changed type")
                    data=f.read(MAX_INIT_FILE_BYTES+1)
            finally:os.close(fd)
            if len(data)!=entry[5] or hashlib.sha256(data).hexdigest()!=entry[6]:
                raise ValueError("Bootstrap contents changed after capture")
            directory=INIT_OBJECTS/entry[6][:2];directory.mkdir(mode=0o700,parents=True,exist_ok=True)
            path=directory/entry[6]
            if path.resolve()!=path:raise ValueError("Unexpected bootstrap archive path")
            if not path.exists():
                with tempfile.NamedTemporaryFile(dir=directory,delete=False) as f:f.write(data);tmp=Path(f.name)
                try:
                    try:os.link(tmp,path)
                    except FileExistsError:pass
                finally:tmp.unlink(missing_ok=True)
            if self.initial_bytes(entry[6])!=data:raise ValueError("Bootstrap archive is corrupt")
            used+=len(data);result[name]=entry[6]
        return result

    @staticmethod
    def initial_bytes(stamp):
        if not isinstance(stamp,str) or len(stamp)!=64 or any(c not in "0123456789abcdef" for c in stamp):
            raise ValueError("Invalid bootstrap object reference")
        file=INIT_OBJECTS/stamp[:2]/stamp
        if file.resolve()!=file or file.stat().st_size>MAX_INIT_FILE_BYTES:raise ValueError("Invalid bootstrap archive")
        blob=file.read_bytes()
        if hashlib.sha256(blob).hexdigest()!=stamp:raise ValueError("Invalid bootstrap digest")
        return blob
