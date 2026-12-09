#!/usr/bin/env bash
set -eu
layers=$1
state=$2
shift 2
mount --make-rprivate /
mount -t overlay -o "lowerdir=$layers,upperdir=$state/upper,workdir=$state/work" overlay "$state/merged"

if [[ ${1:-} == --actor-root ]]; then
    checkout=$2
    shift 2
    # Hide reserved top-level payloads already baked into an image, before the actor starts.
    # Repository tests under the public checkout keep their original filesystem view.
    masks=()
    for reserved in /tests /solution /logs/verifier; do
        path="$state/merged$reserved"
        if [[ -L "$path" || ( "$reserved" == /logs/verifier && -L "$state/merged/logs" ) ]]; then
            echo "Ambiguous grading path in the prepared image" >&2
            exit 78
        fi
        [[ -e "$path" ]] || continue
        if [[ ! -d "$path" || "$checkout" == "$reserved" || "$checkout" == "$reserved/"* || "$reserved" == "$checkout/"* ]]; then
            echo "Reserved grading path conflicts with the public checkout" >&2
            exit 78
        fi
        masks+=(--tmpfs "$reserved" --remount-ro "$reserved")
    done
    if (( ${#masks[@]} )); then
        options=()
        while [[ $# -gt 0 && "$1" != -- ]]; do options+=("$1"); shift; done
        [[ $# -gt 0 ]] || exit 78
        exec "${options[@]}" "${masks[@]}" "$@"
    fi
fi
exec "$@"
