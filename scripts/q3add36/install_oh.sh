#!/usr/bin/env bash
set -eu
cd -P /data0/luyz/TRAJFIX
r="$PWD/.runtime/qwen3_trajfix_add36"
s="$PWD/results/qwen3_8b_trajfix_add36_400_100_v1"
export HOME="$r/home" TMPDIR="$r/tmp" XDG_CACHE_HOME="$r/cache" PIP_CACHE_DIR="$r/cache/pip" PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PIP_INDEX_URL
PIP_INDEX_URL=$(python3 -c "import json;print(json.load(open('results/qwen3_8b_trajfix_add36_400_100_v1/runtime/pypi_local.json'))['index'])")
export PIP_TRUSTED_HOST=127.0.0.1
py="$r/ohvenv/bin/python"
"$py" -m pip install --quiet --no-deps "$r"/downloads/openhands_ai-*.whl
"$py" -m pip install --quiet 'litellm==1.75.9' 'openai==1.99.9' 'pydantic==2.11.7' 'openhands-aci==0.3.1' 'anyio==4.9.0' 'fastapi==0.116.1' 'fastmcp==2.11.2' 'tiktoken>=0.9' 'python-dotenv' 'python-frontmatter' 'pyyaml' 'toml' 'deprecated' 'python-json-logger<4' 'docker' 'browsergym-core==0.13.3' 'dirhash' 'pydantic-settings' 'pexpect' 'libtmux>=0.37,<0.40' 'bashlex' 'termcolor' 'psutil' 'tenacity<10' 'pydub' 'pathspec<0.13' 'tree-sitter' 'tree-sitter-python'
export LITELLM_LOCAL_MODEL_COST_MAP=True TOKENIZERS_PARALLELISM=false
"$py" -c 'from openhands.agenthub.codeact_agent.codeact_agent import CodeActAgent; from openhands.controller.stuck import StuckDetector; print(CodeActAgent.VERSION)'
touch "$s/runtime/openhands_imported"
