#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -P -- "$(dirname "$0")/../.."
dir=experiments/amb4000
cmd=${1:-plan}
if (( $# )); then shift; fi
run=${AMB_RUN:-amb4000-v1}
[[ $run =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,139}$ ]] || { echo 'Invalid AMB_RUN' >&2; exit 2; }
workers=${AMB_WORKERS:-2}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TRAJFIX_OCI_ROOTFS_ONLY=1 TRAJFIX_REPLAY_IO_PROFILE=standard
export TRAJFIX_REPLAY_STABLE_BUILD=0 TRAJFIX_REPLAY_PYTHON_RNG=0
here="$PWD/.runtime/amb4000"
teacher="$PWD/.runtime/qwen3_trajfix_add36"
py="$teacher/ohvenv/bin/python"
student="$PWD/.runtime/qwen3_8b_lora/venv/bin/python"
evalpy="$here/evaluator/bin/python"
case "$cmd" in
  test|plan|status|budget)
    unset TRAJFIX_TEACHER_API_KEY TRAJFIX_AUDITOR_API_KEY OPENAI_API_KEY
    if [[ ! -x $py ]]; then
      py=python3
      # Some Git Bash installations only have a Windows Store shim for python3.
      "$py" --version >/dev/null 2>&1 || py=python
    fi
    if [[ $cmd == test ]]; then
      "$py" -B "$dir/test_amb.py"
      "$py" -B "$dir/test_offline_budget.py"
      "$py" -B "$dir/test_five.py"
      if [[ -x "$teacher/ohvenv/bin/python" ]]; then
        exec "$py" -B experiments/paired1214/test_study.py
      fi
      echo "Pure tests passed. The OpenHands integration suite also runs after setup."
      exit 0
    fi
    exec "$py" -B "$dir/study4000.py" "$cmd" --run "$run" "$@" ;;
esac
mkdir -p "$here"/{cache,home,tmp}
export HOME="$here/home" TMPDIR="$here/tmp" XDG_CACHE_HOME="$here/cache" MPLCONFIGDIR="$here/cache/mpl"
export PIP_CACHE_DIR="$here/cache/pip" PIP_DISABLE_PIP_VERSION_CHECK=1
clear_teacher() {
  unset TRAJFIX_TEACHER_API_KEY TRAJFIX_AUDITOR_API_KEY OPENAI_API_KEY
}
case "$cmd" in
  setup)
    clear_teacher
    command -v skopeo >/dev/null || { echo "Install skopeo first" >&2; exit 2; }
    bash experiments/rebench400/setup.sh teacher
    exec bash "$dir/run.sh" test ;;
  setup-student)
    clear_teacher
    bash experiments/rebench400/setup.sh student
    [[ -x $evalpy ]] || "$teacher/python/bin/python3.12" -m venv "$here/evaluator"
    "$evalpy" -m pip install 'swebench==4.1.0' 'pyarrow==21.0.0' requests
    "$evalpy" -B scripts/q3eval/assets.py
    exec "$evalpy" -B -c 'import sys;sys.path.insert(0,"scripts/q3eval");from benchmarks import Benchmark;print([Benchmark(k).check() for k in ("verified","multilingual","pro")])' ;;
esac
[[ -x $py ]] || { echo "Run bash $dir/run.sh setup" >&2; exit 2; }
case "$cmd" in
  sources)
    clear_teacher
    exec "$py" -B "$dir/check_sources.py" ;;
  prepare|report|export)
    clear_teacher
    exec "$py" -B -u "$dir/study4000.py" "$cmd" --run "$run" --workers "$workers" "$@" ;;
  run|e1)
    exec "$py" -B -u "$dir/study4000.py" "$cmd" --run "$run" --workers "$workers" "$@" ;;
  all)
    [[ -f results/amb4000/"$run"/stage1.json && ! -f results/amb4000/"$run"/protocol.e1.json ]] || {
      echo "all requires a historical 11-branch E1. Use run.sh e1 for five branches." >&2
      exit 2
    }
    (( $# == 0 )) || { echo "Use run for selected stages" >&2; exit 2; }
    : "${TRAJFIX_TEACHER_BASE_URL:?missing local teacher endpoint}"
    : "${TRAJFIX_TEACHER_API_KEY:?missing local teacher credential}"
    bash "$dir/run.sh" run --through 8
    clear_teacher
    bash "$dir/run.sh" export
    [[ -x $student && -x $evalpy && -f data/qwen3_downstream_v1/pro.parquet ]] || bash "$dir/run.sh" setup-student
    bash "$dir/run.sh" fit
    exec bash "$dir/run.sh" eval ;;
  fit|eval|encode)
    clear_teacher
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    [[ -x $student ]] || { echo "Run bash $dir/run.sh setup-student" >&2; exit 2; }
    if [[ $cmd != eval ]]; then
      "$student" -B "$dir/student.py" "$run"
      if [[ $cmd == encode ]]; then exit 0; fi
    fi
    exec "$py" -B "$dir/downstream.py" "$cmd" "$run" ;;
  *) echo "Unknown command $cmd" >&2; exit 2 ;;
esac
