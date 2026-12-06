#!/usr/bin/env bash
set -eu
# Called inside a private, single-UID user/mount namespace.
root=$1
state=$2
shift 2
mount --make-rprivate /
mount -t overlay -o "lowerdir=$root,upperdir=$state/upper,workdir=$state/work" overlay "$state/merged"
if [ -n "${DS500_INSTANCE:-}" ]; then
  exec bash "$(dirname "$0")/verified500/mounted_shell.sh" "$state/merged" "$@"
fi
exec bwrap --unshare-all --die-with-parent --new-session --bind "$state/merged" / --proc /proc --dev /dev --chdir /testbed --clearenv --setenv HOME /root --setenv PATH /opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin --setenv LANG C.UTF-8 --setenv PAGER cat --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 -- /bin/bash "$@"
