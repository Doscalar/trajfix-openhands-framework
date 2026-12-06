#!/usr/bin/env bash
set -eu
root=$1
shift
project=$(cd -P -- "$(dirname "$0")/../.." && pwd)
scope="$project/results/qwen3_8b_trajfix_add36_400_100_v1"
hosts_file="$scope/runtime/hosts"
extras=()
netopts=()
fixture_pid=""
ready_path=""
wheel_dir="$scope/runtime/wheels/${DS500_INSTANCE:-_}"
if [ -f "$wheel_dir/source.json" ]; then
  extras+=(--ro-bind "$wheel_dir" /run/verified500_wheels --setenv PIP_FIND_LINKS /run/verified500_wheels --setenv PIP_NO_INDEX 1)
fi
entry=(/bin/bash "$@")
policy="$scope/runtime/public_web/${DS500_INSTANCE:-_}"
if [ "${DS500_FIXED_WEB:-0}" = 1 ] && [ -f "$policy/fixture.json" ]; then
  hosts_file="$policy/hosts"
  extras+=(--dir /run/verified_web_sockets --dir /run/verified500_http_policy --ro-bind "$policy/fixture.json" /run/verified_web_config.json --ro-bind "$project/scripts/verified500/fixture_policy_sitecustomize.py" /run/verified500_http_policy/sitecustomize.py --ro-bind "$project/scripts/verified500/fixture_inside.py" /run/verified_fixture.py --setenv VERIFIED_FIXED_WEB 1 --setenv PYTHONPATH /run/verified500_http_policy)
  if [ -f "$policy/public_ca_source" ]; then extras+=(--ro-bind "$scope/runtime/public_authorities/cacert.pem" /run/verified_public_ca.pem); fi
  while IFS= read -r k; do
    case "$k" in g4|w4|s8|s4|p4|h4|b4|m4) ;; *) exit 95;; esac
    socket_dir="$project/.runtime/v5net/entry"
    if [ "$k" = m4 ]; then socket_dir="$project/.runtime/v5netmat/entry"; fi
    extras+=(--ro-bind "$socket_dir/$k" "/run/verified_web_sockets/$k")
  done < "$policy/endpoints"
  entry=(/bin/bash -c 'export FIXTURE_READY_FILE=/tmp/verified500_fixture_ready_$$
    /opt/miniconda3/bin/python /run/verified_fixture.py </dev/null &
    fp=$!
    for j in {1..100}; do [ ! -f "$FIXTURE_READY_FILE" ] || break; kill -0 "$fp" 2>/dev/null || break; sleep .05; done
    if [ ! -f "$FIXTURE_READY_FILE" ]; then echo "Official public fixture endpoints unavailable" >&2; exit 95; fi
    "$@"
    result=$?
    kill "$fp" 2>/dev/null || true
    wait "$fp" 2>/dev/null || true
    rm -f "$FIXTURE_READY_FILE"
    exit "$result"' verified-official-eval /bin/bash "$@")
fi
requests_fixture="$scope/runtime/requests_fixture/${DS500_INSTANCE:-_}"
if [ "${DS500_IS_OFFICIAL:-0}" = 1 ] && [ -f "$requests_fixture/manifest.json" ]; then
  test -n "${DS500_ORIGINAL_NETNS:-}" && test "$(readlink /proc/self/ns/net)" != "$DS500_ORIGINAL_NETNS"
  printf "0\n" > /proc/sys/net/ipv4/ip_unprivileged_port_start
  ip link set lo up
  ip link add v5tarpit0 type veth peer name v5tarpit1
  ip addr add 10.255.255.254/24 dev v5tarpit0
  ip link set v5tarpit0 up
  ip link set v5tarpit1 up
  netopts+=(--share-net)
  if [ -f "$requests_fixture/trust_store_path" ]; then
    trust_path=$(cat "$requests_fixture/trust_store_path")
    case "$trust_path" in /testbed/requests/cacert.pem) ;; *) exit 95;; esac
    extras+=(--ro-bind "$requests_fixture/trusted-bundle.pem" "$trust_path")
  fi
  extras+=(--ro-bind "$project/.runtime/qwen3_8b_lora/v400_httpfixture/ca.crt" /run/qwen_test_ca.pem --setenv REQUESTS_CA_BUNDLE /run/qwen_test_ca.pem)
  hosts_file="$requests_fixture/hosts"
  ready_path="$project/.runtime/tmp/httpbin_fixture_$$"
  service_site="$project/.runtime/verified500_httpbin/site"
  if [ -f "$requests_fixture/plugin" ]; then service_site="$project/.runtime/verified500_httpbin/site040"; fi
  HOME="$project/.runtime/home" TMPDIR="$project/.runtime/tmp" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$service_site" setpriv --pdeathsig TERM /usr/bin/python3 "${project}/scripts/q3add36/local_httpbin_tls.py" "$ready_path" "$project/.runtime/qwen3_8b_lora/v400_httpfixture" </dev/null >/dev/null 2>&1 &
  fixture_pid=$!
  trap 'if [ -n "$fixture_pid" ]; then kill "$fixture_pid" 2>/dev/null || true; wait "$fixture_pid" 2>/dev/null || true; fi; if [ -n "$ready_path" ]; then rm -f -- "$ready_path"; fi' EXIT
  for i in {1..100}; do [ ! -f "$ready_path" ] || break; kill -0 "$fixture_pid" 2>/dev/null || break; sleep .05; done
  if [ ! -f "$ready_path" ]; then echo "Private upstream HTTP test fixture did not start" >&2; exit 95; fi
  if [ -f "$requests_fixture/plugin" ]; then
    extras+=(--ro-bind "$project/.runtime/verified500_httpbin/site040" /run/verified_httpbin_site --setenv PYTHONPATH /run/verified_httpbin_site)
  fi
fi
sqlite="$scope/runtime/sqlite_compat/${DS500_INSTANCE:-_}"
if [ -f "$sqlite/verified.json" ]; then
  extras+=(--ro-bind "$project/.runtime/verified500_sqlite_3253/libsqlite3.so.0" /run/verified_sqlite.so.0 --setenv LD_PRELOAD /run/verified_sqlite.so.0)
fi
if [ "${Q3OH_ACTOR:-0}" = 1 ]; then
  extras+=(--ro-bind "$project/.runtime/qwen3_trajfix_add36/python" /run/oh-python --ro-bind "$project/.runtime/qwen3_trajfix_add36/ohvenv/lib/python3.12/site-packages" /run/oh-site --ro-bind "$project/scripts/q3add36/inside.py" /run/q3inside.py)
fi
bwrap --unshare-all "${netopts[@]}" --die-with-parent --new-session --hostname swebench-testbed --bind "$root" / --ro-bind "$hosts_file" /etc/hosts --proc /proc --dev /dev --tmpfs /dev/shm --chdir /testbed --clearenv --setenv HOME /root --setenv PATH /opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:/usr/local/bin:/usr/bin:/bin --setenv LANG C.UTF-8 --setenv PAGER cat --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 "${extras[@]}" -- "${entry[@]}"
