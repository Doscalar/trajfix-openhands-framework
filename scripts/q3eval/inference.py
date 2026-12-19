"""Resident Qwen3 inference, started only by run. Load the selected PEFT adapter on the pinned FP16 base."""
import contextlib
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time

WIRE = sys.stdout
if __name__ == "__main__":
    sys.stdout = sys.stderr

import requests
from eval_common import BASE, CACHE, CONTEXT, GGUF, ROOT, atomic, digest, lock, private_path, read, sha
from protocol import normalize_messages
from transport import serve

RT = ROOT / ".runtime/qwen3_trajfix_add36"
BASE_SHA = "0c90d859529a8da9c98b2f504178052813eb2dbf7b4268542885b69ec1ee5d66"


def adapter_file(binding, checkpoint):
    if checkpoint is None:
        if binding["arm"] != "A":
            raise ValueError("Only the original model may omit an adapter")
        return None
    ck = private_path(checkpoint)
    if (sha(ck / "adapter_model.safetensors") != binding["adapter_sha256"] or
            sha(ck / "adapter_config.json") != binding["adapter_config_sha256"]):
        raise ValueError("Adapter changed since the run was bound")
    folder = CACHE / "adapters" / digest([binding["adapter_sha256"], binding["adapter_config_sha256"], BASE_SHA])
    with lock(folder / "convert.lock"):
        target, receipt = folder / "adapter.gguf", folder / "receipt.json"
        if receipt.exists():
            if sha(target) != read(receipt)["gguf_sha256"]:
                raise ValueError("Corrupt converted adapter")
            return target
        with tempfile.TemporaryDirectory(dir=folder) as td:
            out = Path(td) / "adapter.gguf"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(RT / "convert_deps"))
            subprocess.run([sys.executable, "-B", str(RT / "vendor/convert_lora_to_gguf.py"),
                            "--base", str(BASE), "--outtype", "f16", "--outfile", str(out), str(ck)],
                           check=True, env=env, stdout=sys.stderr)
            final_hash = sha(out)
            out.replace(target)
            atomic(receipt, {"weights": binding, "gguf_sha256": final_hash})
    return target


@contextlib.contextmanager
def engine(config):
    from transformers import AutoTokenizer
    if sha(GGUF) != BASE_SHA:
        raise ValueError("Base GGUF does not match the pinned Qwen3-8B")
    adapter = adapter_file(config["binding"], config["checkpoint"])
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True)
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="llama-") as temp:
        key = secrets.token_urlsafe(32)
        keyfile = Path(temp) / "service.key"
        keyfile.write_text(key)
        keyfile.chmod(0o600)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cmd = [str(RT / "build/bin/llama-server"), "-m", str(GGUF), "--host", "127.0.0.1", "--port", str(port),
               "--api-key-file", str(keyfile), "--no-webui", "-t", "4", "-tb", "4", "-ngl", "99", "-np", "1",
               "--kv-unified", "-c", str(CONTEXT), "-b", "512", "-ub", "128", "-fa", "on",
               "-ctk", "q8_0", "-ctv", "q8_0", "--rope-scaling", "yarn", "--rope-scale", "4",
               "--yarn-orig-ctx", "32768", "--override-kv", "qwen3.context_length=int:131072",
               "--no-context-shift", "--no-warmup"]
        if adapter is not None:
            cmd.extend(["--lora", str(adapter)])
        child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr)
        http = requests.Session()
        http.trust_env = False
        http.headers.update(Authorization="Bearer " + key)
        url = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError("Local llama-server exited during startup")
                try:
                    if http.get(url + "/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Local model server startup timed out")
            def complete(item):
                ids = tok.apply_chat_template(normalize_messages(item["messages"]), tools=item["tools"], tokenize=True,
                                              add_generation_prompt=True, enable_thinking=True)
                if len(ids) >= CONTEXT:
                    return {"stop": "context_limit"}
                payload = {"prompt": ids, "n_predict": min(32768, CONTEXT - len(ids)), "temperature": 1.0,
                           "top_p": .95, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0,
                           "samplers": ["top_p", "temperature"], "seed": item["seed"], "cache_prompt": True}
                for attempt in range(5):
                    try:
                        res = http.post(url + "/completion", json=payload, timeout=(10, 1800))
                        res.raise_for_status()
                        data = res.json()
                        if data.get("truncated"):
                            raise RuntimeError("Backend unexpectedly truncated the prompt")
                        return {"raw": data["content"]}
                    except requests.RequestException:
                        if attempt == 4 or child.poll() is not None:
                            raise
                        time.sleep(2 ** attempt)
            yield complete
        finally:
            http.close()
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main():
    with contextlib.ExitStack() as resources:
        callback = None
        def handle(item):
            nonlocal callback
            if "init" in item:
                if callback is not None:
                    raise ValueError("Model worker initialized twice")
                if "amb_group" in item["init"]["binding"]:
                    from amb_inference import transformer
                    callback = transformer(item["init"])
                else:
                    callback = resources.enter_context(engine(item["init"]))
                return True
            if callback is None:
                raise ValueError("Missing checkpoint binding")
            return callback(item)
        serve(handle, WIRE)


if __name__ == "__main__":
    main()
