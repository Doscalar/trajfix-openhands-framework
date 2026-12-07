#!/usr/bin/env bash
set -eu
layers=$1
state=$2
shift 2
mount --make-rprivate /
mount -t overlay -o "lowerdir=$layers,upperdir=$state/upper,workdir=$state/work" overlay "$state/merged"
exec "$@"
