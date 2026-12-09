"""Stage one public Docker Hub image over SSH directly into the offline project's OCI cache."""
import argparse
import base64
import hashlib
import hmac
import io
import json
import os
import posixpath
import re
import stat
import shlex
import time
import uuid

import paramiko
import requests

PROJECT = os.environ.get("TRAJFIX_REMOTE_PROJECT", "/data0/luyz/TRAJFIX").rstrip("/")
if not PROJECT.startswith("/") or PROJECT.startswith("//") or PROJECT != posixpath.normpath(PROJECT):
    raise ValueError("TRAJFIX_REMOTE_PROJECT must be an absolute remote checkout path")
CACHE = PROJECT + "/.runtime/swe_rebench_v21"
ACCEPT = ", ".join(["application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json",
                    "application/vnd.docker.distribution.manifest.list.v2+json",
                    "application/vnd.docker.distribution.manifest.v2+json"])


def hexpart(digest):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        raise ValueError("Expected a SHA-256 OCI descriptor")
    return digest[7:]


def mkdir(sftp, path):
    if path != PROJECT and not path.startswith(PROJECT + "/"):
        raise ValueError("Destination outside the project")
    if path == PROJECT:
        return
    try:
        sftp.stat(path)
    except FileNotFoundError:
        mkdir(sftp, posixpath.dirname(path))
        try:
            sftp.mkdir(path, 0o755)
        except OSError:
            sftp.stat(path)
    if sftp.normalize(path) != path:
        raise ValueError("Unexpected symlink in project cache path")


def put_small(sftp, path, content):
    tmp = path + "." + uuid.uuid4().hex + ".tmp"
    try:
        sftp.putfo(io.BytesIO(content), tmp, file_size=len(content))
        sftp.posix_rename(tmp, path)
    finally:
        try:
            sftp.remove(tmp)
        except FileNotFoundError:
            pass


def stage(ssh, image, before_manifest=None, on_response=None, range_transport=None):
    # All sizes and hashes ultimately come from the pinned top-level manifest.
    match = re.fullmatch(r"(?:docker\.io/|registry-1\.docker\.io/)([a-z0-9_.-]+(?:/[a-z0-9_.-]+)+)(?::[\w.-]+)?@(sha256:[0-9a-f]{64})", image)
    if not match:
        raise ValueError("Use a digest-pinned Docker Hub reference. Other registries can be staged as standard OCI layouts.")
    repo, top = match.groups()
    sftp = ssh.open_sftp()
    http = requests.Session()
    paths = {}
    layout = CACHE + "/incoming/" + hexpart(top)
    files = layout + "/blobs/sha256"
    try:
        mkdir(sftp, files)
        mkdir(sftp, CACHE + "/blobs/sha256")
        url = "https://registry-1.docker.io/v2/" + repo
        token_value, expires = None, 0.0
        def fetch(kind, sha, follow=True):
            nonlocal token_value, expires
            if kind == "manifests" and before_manifest:
                before_manifest()
            for attempt in range(2):
                if token_value is None or time.monotonic() >= expires:
                    with http.get("https://auth.docker.io/token", params={"service": "registry.docker.io",
                                  "scope": "repository:" + repo + ":pull"}, timeout=(10, 30)) as token:
                        if on_response: on_response("token", token)
                        token.raise_for_status()
                        value = token.json()
                        token_value = value["token"]
                        expires = time.monotonic() + max(15, int(value.get("expires_in", 300)) - 25)
                r = http.get(url+"/"+kind+"/"+sha, headers={"Authorization":"Bearer "+token_value,
                             "Accept":ACCEPT, "Accept-Encoding":"identity"}, stream=True, allow_redirects=follow, timeout=(15, 120))
                if on_response: on_response(kind, r)
                if r.status_code == 401 and attempt == 0:
                    r.close(); token_value = None
                    continue
                r.raise_for_status()
                return r
            raise RuntimeError("Public registry response could not be authenticated")

        def blobfile(sha):
            return CACHE + "/blobs/sha256/" + hexpart(sha)

        def manifest(sha, size=None):
            cached = blobfile(sha)
            try:
                info = sftp.lstat(cached)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("Expected a regular project manifest blob")
                if info.st_size <= 16*1024*1024 and (size is None or info.st_size == size):
                    with sftp.file(cached, "rb") as f:
                        existing = f.read()
                    if hashlib.sha256(existing).hexdigest() == hexpart(sha):
                        paths[sha] = len(existing)
                        return json.loads(existing), len(existing)
            except FileNotFoundError:
                pass
            with fetch("manifests", sha) as r:
                b = r.content
            if (size is not None and len(b) != size) or hashlib.sha256(b).hexdigest()!=hexpart(sha):
                raise ValueError("Registry manifest integrity error")
            put_small(sftp, blobfile(sha), b)
            paths[sha] = len(b)
            return json.loads(b), len(b)

        def stage_blob(d):
            sha, size = d["digest"], d["size"]
            path = blobfile(sha)
            paths[sha] = size
            try:
                status = sftp.lstat(path)
                if not stat.S_ISREG(status.st_mode):
                    raise ValueError("Expected a regular project cache blob")
                if status.st_size == size:
                    _, out, error = ssh.exec_command(shlex.join(["sha256sum", "--", path]))
                    value = out.read().split()
                    if out.channel.recv_exit_status():
                        raise RuntimeError(error.read().decode(errors="replace"))
                    if value and value[0].decode() == hexpart(sha):
                        return
            except FileNotFoundError:
                pass
            if range_transport is not None and range_transport.transfer(ssh, d, fetch, on_response):
                return
            tmp = path + "." + uuid.uuid4().hex + ".part"
            h = hashlib.sha256()
            n = 0
            try:
                with fetch("blobs", sha) as r, sftp.file(tmp, "wb") as dst:
                    dst.set_pipelined(True)
                    for chunk in r.iter_content(1024 * 1024):
                        h.update(chunk)
                        n += len(chunk)
                        dst.write(chunk)
                if n != size or h.hexdigest() != hexpart(sha) or sftp.stat(tmp).st_size != size:
                    raise ValueError("Incomplete or corrupted registry blob")
                sftp.posix_rename(tmp, path)
            finally:
                try:
                    sftp.remove(tmp)
                except FileNotFoundError:
                    pass

        sel = top
        m, size = manifest(sel)
        while "manifests" in m:
            ds = [v for v in m["manifests"] if v.get("platform",{}).get("os") == "linux"
                  and v["platform"].get("architecture") == "amd64"]
            if not ds:
                raise ValueError("Missing linux/amd64 image")
            sel = ds[0]["digest"]
            m, size = manifest(sel, ds[0]["size"])
        for d in [m["config"], *m["layers"]]:
            stage_blob(d)
        for sha in paths:
            target = files + "/" + hexpart(sha)
            source = blobfile(sha)
            same = shlex.join(["test", source, "-ef", target])
            link = shlex.join(["ln", "-f", "--", source, target])
            _, out, err = ssh.exec_command(same + " || " + link)
            if out.channel.recv_exit_status():
                raise RuntimeError(err.read().decode(errors="replace"))
        kind = m.get("mediaType") or "application/vnd.oci.image.manifest.v1+json"
        descriptor = {"digest":sel, "size":size, "mediaType":kind,
                      "annotations":{"org.opencontainers.image.ref.name":"instance"}}
        put_small(sftp, layout+"/oci-layout", b'{"imageLayoutVersion":"1.0.0"}')
        put_small(sftp, layout+"/index.json", json.dumps({"schemaVersion":2, "manifests":[descriptor]}).encode())
        return layout
    finally:
        http.close()
        sftp.close()


class Fingerprint(paramiko.MissingHostKeyPolicy):
    def __init__(self, expected):
        self.expected = expected

    def missing_host_key(self, client, hostname, key):
        observed = "SHA256:" + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
        if not hmac.compare_digest(self.expected, observed):
            raise paramiko.SSHException(f"SSH host fingerprint mismatch for {hostname}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--host-key-sha256", help="previously authenticated SSH host fingerprint, if absent from known_hosts")
    args = p.parse_args()
    with paramiko.SSHClient() as client:
        client.load_system_host_keys()
        if args.host_key_sha256:
            client.set_missing_host_key_policy(Fingerprint(args.host_key_sha256))
        client.connect(args.server, username=args.user, password=os.environ.get("TRAJFIX_LOGIN_SECRET"), timeout=15)
        print(stage(client, args.image))
