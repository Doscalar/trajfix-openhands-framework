"""Stage a shard of published Docker Hub evaluation images on an offline study host, without running tasks."""
import argparse
import getpass
import json
import re
import shlex
import sys
import time

import paramiko
import requests

PROJECT = "/data0/luyz/TRAJFIX"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--ask-password", action="store_true")
    ap.add_argument("--bench", choices=("verified", "multilingual", "pro"), nargs="+", default=["verified"])
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    with paramiko.SSHClient() as ssh, requests.Session() as http:
        ssh.load_system_host_keys()
        password = getpass.getpass("SSH password: ") if args.ask_password else None
        ssh.connect(args.server, username=args.user, password=password, timeout=20)
        def remote(argv):
            cmd = "cd " + shlex.quote(PROJECT) + " && " + shlex.join(["bash", "scripts/q3add36/eval.sh", *argv])
            _, out, err = ssh.exec_command(cmd)
            data = out.read()
            diagnostics = err.read().decode(errors="replace")
            if out.channel.recv_exit_status():
                raise RuntimeError(diagnostics[-1000:])
            return data.decode()
        with ssh.open_sftp() as fs, fs.open(PROJECT + "/scripts/openhands_teacher/rebench_v21/relay_image.py", "rb") as f:
            ns = {"__name__": "project_oci_relay"}
            exec(compile(f.read(), "project_oci_relay", "exec"), ns)
        queue = [json.loads(s) for s in remote(["images", "--bench", *args.bench, "--shard", args.shard]).splitlines()]
        for row in queue:
            if row["ready"]:
                continue
            image = row["image"]
            match = re.fullmatch(r"docker\.io/([\w.-]+/[\w.-]+):([\w.-]+)", image)
            if not match:
                raise ValueError("Unexpected published registry reference: " + image)
            repo, tag = match.groups()
            for attempt in range(4):
                try:
                    stamp = row["digest"]
                    if not stamp:
                        res = http.get("https://auth.docker.io/token", params={"service": "registry.docker.io",
                                       "scope": "repository:" + repo + ":pull"}, timeout=(15, 60))
                        res.raise_for_status()
                        res = http.head(f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}", headers={
                            "Authorization": "Bearer " + res.json()["token"], "Accept": ns["ACCEPT"]}, timeout=(15, 60))
                        res.raise_for_status()
                        stamp = res.headers["Docker-Content-Digest"]
                    if not re.fullmatch(r"sha256:[0-9a-f]{64}", stamp):
                        raise ValueError("Invalid registry content digest")
                    layout = ns["stage"](ssh, image + "@" + stamp)
                    remote(["import-image", "--bench", row["suite"], "--instance", row["instance_id"],
                            "--digest", stamp, "--layout", layout])
                    print(row["suite"], row["instance_id"], stamp, flush=True)
                    break
                except requests.HTTPError as exc:
                    if exc.response.status_code != 429 or attempt == 3:
                        raise
                    retry = exc.response.headers.get("Retry-After", "")
                    time.sleep(max(1, int(retry)) if retry.isdigit() else 3600)
                except (requests.Timeout, requests.ConnectionError):
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)


if __name__ == "__main__":
    main()
