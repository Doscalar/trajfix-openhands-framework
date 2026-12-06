#!/usr/bin/env bash
set -eu
cd -P /data0/luyz/TRAJFIX
r="$PWD/.runtime/qwen3_trajfix_add36";s="$PWD/results/qwen3_8b_trajfix_add36_400_100_v1"
export HOME="$r/home" TMPDIR="$r/tmp" XDG_CACHE_HOME="$r/cache" UV_CACHE_DIR="$r/cache/uv" UV_NO_CONFIG=1 UV_PYTHON_DOWNLOADS=never UV_CONCURRENT_DOWNLOADS=9 UV_CONCURRENT_BUILDS=2 PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
idx=$(python3 -c "import json;print(json.load(open('results/qwen3_8b_trajfix_add36_400_100_v1/runtime/pypi_local.json'))['index'])")
"$r/uv" pip install --python "$r/ohvenv/bin/python" --allow-insecure-host 127.0.0.1 --default-index "$idx" -c "$r/pinned.txt" "$r"/downloads/openhands_ai-*.whl
"$r/ohvenv/bin/python" -c 'from openhands.agenthub.codeact_agent.codeact_agent import CodeActAgent; from openhands.controller.stuck import StuckDetector; from openhands_aci.editor.editor import OHEditor; print(CodeActAgent.VERSION)'
touch "$s/runtime/openhands_imported"
