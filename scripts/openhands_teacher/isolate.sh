#!/usr/bin/env bash
set -eu
layers=$1
state=$2
mode=$3
head=$4
project=$(cd -P -- "$(dirname "$0")/../.." && pwd)
shared="$project/.runtime/qwen3_trajfix_add36"
mount --make-rprivate /
mount -t overlay -o "lowerdir=$layers,upperdir=$state/upper,workdir=$state/work" overlay "$state/merged"
exec bwrap --unshare-all --die-with-parent --new-session --hostname trajfix \
  --bind "$state/merged" / --dev /dev --proc /proc --tmpfs /dev/shm --tmpfs /tmp \
  --dir /run/trajfix --ro-bind "$shared/python" /run/trajfix/python \
  --ro-bind "$shared/ohvenv/lib/python3.12/site-packages" /run/trajfix/site \
  --ro-bind "$project/scripts/q3add36/inside.py" /run/trajfix/q3_inside.py \
  --ro-bind "$project/scripts/openhands_teacher/worker.py" /run/trajfix/worker.py \
  --chdir /testbed --clearenv --setenv HOME /root --setenv LANG C.UTF-8 --setenv PAGER cat \
  --setenv PATH /opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin \
  --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv PYTHONDONTWRITEBYTECODE 1 \
  -- /run/trajfix/python/bin/python3.12 -u /run/trajfix/worker.py "$mode" "$head"
