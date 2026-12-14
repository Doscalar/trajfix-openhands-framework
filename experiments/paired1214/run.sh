#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd -P -- "$(dirname "$0")/../.." && pwd)
py="$root/.runtime/qwen3_trajfix_add36/ohvenv/bin/python"
if [[ ! -x "$py" ]]; then
  echo "From the checkout run: bash experiments/rebench400/setup.sh teacher" >&2
  exit 2
fi
scratch="$root/.runtime/paired1214"
export HOME="$scratch/home" TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/cache/mpl"
mkdir -p "$HOME" "$TMPDIR" "$MPLCONFIGDIR"
export LITELLM_LOCAL_MODEL_COST_MAP=True HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJFIX_OCI_ROOTFS_ONLY=1
export TRAJFIX_TEACHER_MODEL=deepseek-flash TRAJFIX_AUDITOR_MODEL=deepseek-flash
export TRAJFIX_REPLAY_IO_PROFILE=standard TRAJFIX_REPLAY_STABLE_BUILD=0 TRAJFIX_REPLAY_PYTHON_RNG=0
if [[ "${1:-}" == "test" ]]; then
  unset TRAJFIX_TEACHER_API_KEY TRAJFIX_AUDITOR_API_KEY
  exec "$py" -B "$root/experiments/paired1214/test_study.py"
fi
exec "$py" -B "$root/experiments/paired1214/study.py" "$@"
