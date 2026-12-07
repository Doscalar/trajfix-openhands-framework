#!/usr/bin/env bash
set -euo pipefail
root=$(cd -P -- "$(dirname "$0")/../.." && pwd)
cd "$root"
scratch="$root/.runtime/qwen3_downstream_v1"
export HOME="$scratch/home" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/cache/mpl"
export HF_HOME="$scratch/cache/hf" TORCH_HOME="$scratch/cache/torch" CUDA_CACHE_PATH="$scratch/cache/cuda"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false LITELLM_LOCAL_MODEL_COST_MAP=True
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
exec "$root/.runtime/venv/bin/python" -B "$root/scripts/q3eval/cli.py" "$@"
