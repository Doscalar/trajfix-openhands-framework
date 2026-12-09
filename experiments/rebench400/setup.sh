#!/usr/bin/env bash
# Install into the checkout; the teacher sandbox mounts this relocatable CPython tree.
set -euo pipefail
cd -P -- "$(dirname "$0")/../.."
role=${1:-}
case "$role" in teacher|student) ;; *) echo "Usage: bash experiments/rebench400/setup.sh teacher|student" >&2; exit 2 ;; esac
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "The runtime requires Linux x86_64." >&2; exit 1; }
teacher="$PWD/.runtime/qwen3_trajfix_add36"
student="$PWD/.runtime/qwen3_8b_lora"
mkdir -p "$teacher/downloads" "$teacher/tmp"
exec 9>"$teacher/setup-rebench400.lock"
flock 9
export PIP_CACHE_DIR="$PWD/.runtime/pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1
python="$teacher/python/bin/python3.12"
if [[ ! -x "$python" ]]; then
    archive="$teacher/downloads/cpython-3.12.12.tar.gz"
    expected=c74addcd1b033a6e4d60ead3ab47fcc995569027e01d3061c4a934f363c4a0cf
    if ! printf '%s  %s\n' "$expected" "$archive" | sha256sum --check --status 2>/dev/null; then
        curl -fL --retry 3 -o "$archive.part" 'https://github.com/astral-sh/python-build-standalone/releases/download/20251014/cpython-3.12.12%2B20251014-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
        printf '%s  %s\n' "$expected" "$archive.part" | sha256sum --check --status
        mv -- "$archive.part" "$archive"
    fi
    staging=$(mktemp -d "$teacher/tmp/cpython.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    tar -xzf "$archive" -C "$staging"
    "$staging/python/bin/python3.12" -c 'import ssl, venv'
    mv -T -- "$staging/python" "$teacher/python"
    rmdir -- "$staging"
    trap - EXIT
fi

if [[ "$role" == teacher ]]; then
    for cmd in bwrap umoci zstd unshare mount; do command -v "$cmd" >/dev/null || { echo "Missing Linux tool: $cmd" >&2; exit 1; }; done
    [[ -x "$teacher/ohvenv/bin/python" ]] || "$python" -m venv "$teacher/ohvenv"
    py="$teacher/ohvenv/bin/python"
    "$py" -m pip install -c requirements/openhands-py312.lock 'openhands-ai==0.54.0' 'pyarrow==21.0.0'
    export LITELLM_LOCAL_MODEL_COST_MAP=True TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
    "$py" -c 'from openhands.agenthub.codeact_agent.codeact_agent import CodeActAgent; from openhands_aci.editor.editor import OHEditor; import pyarrow.parquet'
    bash scripts/openhands_teacher.sh inspect
else
    mkdir -p "$student"/{tmp,home,cache,model}
    [[ -x "$student/venv/bin/python" ]] || "$python" -m venv "$student/venv"
    py="$student/venv/bin/python"
    "$py" -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.5.1'
    "$py" -m pip install -r requirements/qwen-sft-core.lock
    export HF_HOME="$student/cache/hf"
    "$py" - "$student/model" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download("Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218",
                  local_dir=sys.argv[1], allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"])
PY
    "$py" -c 'import torch; print("Visible CUDA devices:", torch.cuda.device_count())'
fi
