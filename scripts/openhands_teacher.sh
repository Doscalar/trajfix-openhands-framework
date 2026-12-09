#!/usr/bin/env bash
set -eu
root=$(cd -P -- "$(dirname "$0")/.." && pwd)
cd "$root"
envdir="$root/.runtime/qwen3_trajfix_add36"
scratch="$root/.runtime/openhands_teacher"
export HOME="$scratch/home" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/cache/mpl"
export LITELLM_LOCAL_MODEL_COST_MAP=True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Project routing for the user-selected DeepSeek service. Explicit pinning takes precedence.
export TRAJFIX_TEACHER_MODEL="${TRAJFIX_TEACHER_MODEL:-deepseek-flash}" TRAJFIX_AUDITOR_MODEL="${TRAJFIX_AUDITOR_MODEL:-deepseek-flash}"
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR"
exec "$envdir/ohvenv/bin/python" -B "$root/scripts/openhands_teacher/cli.py" "$@"
