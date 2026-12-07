"""Populate both published image caches from a connected machine over SSH."""
import argparse
import concurrent.futures as cf
import getpass
import json
import shlex
import sys

import paramiko

ROOT = "/data0/luyz/TRAJFIX"
WORK = ROOT + "/.runtime/qwen3_downstream_v1/bulk-cache-v1"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--ask-password", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if not 1 <= args.workers <= 24:
        ap.error("Choose between 1 and 24 transfer workers")
    password = getpass.getpass("SSH password: ") if args.ask_password else None

    def connect():
        ssh = paramiko.SSHClient()
        ssh.load_system_host_keys()
        ssh.connect(args.server, username=args.user, password=password, timeout=20)
        ssh.get_transport().set_keepalive(25)
        return ssh

    def command(ssh, argv):
        _, out, err = ssh.exec_command("cd " + ROOT + " && " + shlex.join(argv))
        raw = out.read()
        detail = err.read()
        if out.channel.recv_exit_status():
            raise RuntimeError(detail.decode(errors="replace")[-1000:])
        return json.loads(raw)

    def service(role):
        with connect() as ssh:
            gate = ("import fcntl,sys;f=open(sys.argv[1],'a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);"
                    "print('held',flush=True);sys.stdin.buffer.read()")
            sin, out, err = ssh.exec_command("cd " + ROOT + " && " + shlex.join(
                ["python3", "-u", "-B", "-c", gate, WORK + "/" + role + ".lock"]))
            if out.readline().strip() != "held":
                print(role, "already running", flush=True)
                return
            path = "scripts/q3eval/" + ("cache_catalog_client.py" if role == "catalog" else "cache_batch_client.py")
            with ssh.open_sftp() as sf, sf.open(ROOT + "/" + path, "rb") as fp:
                ns = {"__name__":"project_image_cache"}
                exec(compile(fp.read(), path, "exec"), ns)
            try:
                if role == "catalog":
                    ns["run"](ssh)
                else:
                    ns["run"](ssh, connect, workers=args.workers)
            finally:
                sin.close()

    with connect() as ssh:
        print(command(ssh, [".runtime/venv/bin/python", "-B", "scripts/q3eval/cache_server.py", "init"]), flush=True)
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(service, role) for role in ("catalog", "bulk")]:
            future.result()
    with connect() as ssh:
        print(command(ssh, ["python3", "-B", "scripts/q3eval/cache_server.py", "audit"]), flush=True)


if __name__ == "__main__":
    main()
