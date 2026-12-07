#!/usr/bin/env bash
set -euo pipefail
root=/data0/luyz/TRAJFIX
cd "$root"
base="$root/.runtime/swe_rebench_v21"
mount --make-rprivate /
# These mounts are private to this one verifier process tree, including child sandboxes.
if [[ "$2" == disk ]]; then
    mount --bind "$4" "$base/images"
else
    mount -t tmpfs -o "size=$2,mode=0700" tmpfs "$base/images"
fi
mkdir -p "$base/images/.verifier-overlays"
mount --bind "$base/images/.verifier-overlays" "$base/verification"
export HOME="$root/.runtime/openhands_teacher/home" TMPDIR="$root/.runtime/openhands_teacher/tmp"
export XDG_CACHE_HOME="$root/.runtime/openhands_teacher/cache" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
export TRAJFIX_OCI_ROOTFS_ONLY=1 GOMAXPROCS=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$root/.runtime/qwen3_trajfix_add36/ohvenv/bin/python" -B scripts/swe_draw400/grade_one.py "$1" "$3"
