#!/usr/bin/env bash
set -euo pipefail
root=$(cd -P -- "$(dirname "$0")/../.." && pwd)
cd "$root"
base="$root/.runtime/qwen3_8b_lora"
py="$base/venv/bin/python"
export TMPDIR="$base/tmp" HOME="$base/home" XDG_CACHE_HOME="$base/cache" HF_HOME="$base/cache/hf" TORCH_HOME="$base/cache/torch" CUDA_CACHE_PATH="$base/cache/cuda" TRITON_CACHE_DIR="$base/cache/triton"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 WANDB_DISABLED=true PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
usage() {
    cat <<'USAGE'
Qwen3-8B OpenHands SFT
  train.sh prepare EXPORT_DIR [--output-root PROJECT_DIR]    tokenize the four JSONL files on CPU
  train.sh check MANIFEST [ARM]                             verify pairing, token files and loss masks on CPU
  train.sh fit MANIFEST ARM GPU0,GPU1                       train one arm from the base Qwen weights
  train.sh B|C GPU0,GPU1                                    run the historical Verified experiment
New arms: Solved, Solved+Recovered, Solved+Unrepaired, Solved+Resampled. B and C alias the first two.
USAGE
}
if (( $# == 0 )); then usage; exit 2; fi
extra=()
case "$1" in
    --help|-h) usage; exit 0 ;;
    prepare)
        (( $# >= 2 )) || { usage; exit 2; }
        shift
        export CUDA_VISIBLE_DEVICES=""
        exec "$py" scripts/q3add36/prepare.py --export "$@"
        ;;
    check)
        (( $# == 2 || $# == 3 )) || { usage; exit 2; }
        shift
        export CUDA_VISIBLE_DEVICES=""
        exec "$py" scripts/q3add36/sft_manifest.py check "$@"
        ;;
    fit)
        (( $# == 4 )) || { usage; exit 2; }
        manifest=$2
        cards=$4
        folder=$("$py" scripts/q3add36/sft_manifest.py locate "$manifest" "$3")
        arm=${folder##*/}
        extra=(--manifest "$manifest")
        ;;
    B|C)
        (( $# == 2 )) || { usage; exit 2; }
        arm=$1
        cards=$2
        study="$root/results/qwen3_8b_trajfix_add36_400_100_v1"
        folder="$study/training/$arm"
        while [[ ! -f "$study/data/train.json" ]]; do sleep 4; done
        ;;
    *) usage; exit 2 ;;
esac
mkdir -p "$folder"
exec 9>"$folder/job.lock"
flock -n 9 || exit 0
if [[ -f "$folder/done.json" ]]; then exit 0; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$cards"
export TRAIN_STORE="file://$folder/comm_$$"
"$py" -u scripts/q3add36/train.py "$arm" 0 "${extra[@]}" &
p0=$!
"$py" -u scripts/q3add36/train.py "$arm" 1 "${extra[@]}" &
p1=$!
trap 'kill "$p0" "$p1" 2>/dev/null || true' EXIT
wait -n "$p0" "$p1" || exit $?
wait "$p0"
wait "$p1"
