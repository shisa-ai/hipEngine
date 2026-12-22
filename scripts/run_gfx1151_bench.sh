#!/usr/bin/env bash
# Run a benchmark command in the hermetic TheRock 10.2 gfx1151 environment.
#
# Usage: scripts/run_gfx1151_bench.sh <script.py> [args...]
#
# The wrapper verifies a clean worktree, host power/clock state, takes the GPU
# lock, records scripts/bench_host_env.py output, then runs the command under
# scripts/bench_gpu_monitor.py. Set REPO_ROOT=/path/to/clean/worktree to run
# from a detached worktree; outputs/logs go to LOGDIR (default /tmp/...).
#
# Overrides: THEROCK_PY, REPO_ROOT, RUN_ID, LOGDIR, GPU_LOCK, GPU_IDLE_CHECK=0,
#            REQUIRE_CLEAN=0, SKIP_POWER_CHECK=1, BENCH_REQUIRE_BUSY=0.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  sed -n '2,14p' "$0"
  exit 2
fi
if [[ "$1" == "-h" || "$1" == "--help" ]]; then
  sed -n '2,14p' "$0"
  exit 0
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$REPO_ROOT"
THEROCK_PY="${THEROCK_PY:-${HOME}/miniforge3/envs/therock102/bin/python3}"
if [[ ! -x "$THEROCK_PY" ]]; then
  echo "ERROR: TheRock Python not found: $THEROCK_PY" >&2
  exit 2
fi
ROOT=$("$THEROCK_PY" -m rocm_sdk path --root)
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
LOGDIR="${LOGDIR:-/tmp/hipengine-gfx1151-bench/$RUN_ID}"
mkdir -p "$LOGDIR"

if [[ "${REQUIRE_CLEAN:-1}" == "1" ]]; then
  if ! git diff --quiet --no-ext-diff ||
     ! git diff --cached --quiet --no-ext-diff ||
     [[ -n "$(git ls-files --others --exclude-standard)" ]]; then
    echo "ERROR: gfx1151 benchmark requires a clean worktree at $REPO_ROOT" >&2
    exit 2
  fi
fi

if [[ "${SKIP_POWER_CHECK:-0}" != "1" ]]; then
  ac=$(cat /sys/class/power_supply/ACAD/online 2>/dev/null || true)
  profile=$(cat /sys/firmware/acpi/platform_profile 2>/dev/null || true)
  tuned=$(tuned-adm active 2>&1 || true)
  bad_governors=$(grep -L '^performance$' /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | wc -l | tr -d ' ')
  if [[ "$ac" != "1" || "$profile" != "performance" ||
        "$tuned" != *"accelerator-performance"* || "$bad_governors" != "0" ]]; then
    echo "ERROR: host is not in benchmark power state" >&2
    echo "  AC online: $ac; platform_profile: $profile; non-performance CPU governors: $bad_governors" >&2
    echo "  tuned: $tuned" >&2
    echo "  Run: sudo tuned-adm profile accelerator-performance" >&2
    exit 2
  fi
fi

HIPCC_VERSION_FILE="${HIPCC_VERSION_FILE:-$LOGDIR/hipcc.txt}"
if [[ ! -s "$HIPCC_VERSION_FILE" ]]; then
  "$ROOT/bin/hipcc" --version > "$HIPCC_VERSION_FILE"
fi

BENCH_ENV=(
  env -i
  HOME="$HOME"
  USER="${USER:-$(id -un)}"
  LOGNAME="${LOGNAME:-${USER:-$(id -un)}}"
  SHELL="${SHELL:-/bin/bash}"
  TERM="${TERM:-xterm}"
  PATH="$ROOT/bin:$(dirname "$THEROCK_PY"):/usr/local/bin:/usr/bin:/bin"
  LD_LIBRARY_PATH="$ROOT/lib:$ROOT/../_rocm_sdk_core/lib:$ROOT/../_rocm_sdk_libraries/lib"
  HIP_PATH="$ROOT"
  ROCM_PATH="$ROOT"
  HIP_LIB_PATH="$ROOT/lib"
  HIP_INCLUDE_PATH="$ROOT/include"
  HIPENGINE_HIP_ARCH=gfx1151
  HIPENGINE_COMPILER_VERSION_FILE="$HIPCC_VERSION_FILE"
  PYTHONPATH="$REPO_ROOT"
  OPENBLAS_NUM_THREADS=1
)
if [[ -n "${HIPENGINE_GGUF_PREFIX_RETAINED_SNAPSHOTS:-}" ]]; then
  BENCH_ENV+=("HIPENGINE_GGUF_PREFIX_RETAINED_SNAPSHOTS=$HIPENGINE_GGUF_PREFIX_RETAINED_SNAPSHOTS")
fi

"${BENCH_ENV[@]}" "$THEROCK_PY" "$REPO_ROOT/scripts/bench_host_env.py" \
  --output "$LOGDIR/environment.json"

exec 9>"${GPU_LOCK:-/tmp/hipengine-gfx1151-perf.lock}"
flock -w 7200 9
if [[ "${GPU_IDLE_CHECK:-1}" == "1" ]] && fuser -s /dev/kfd; then
  fuser -v /dev/kfd >&2 || true
  echo "ERROR: /dev/kfd is in use" >&2
  exit 2
fi

LEDGER="${BENCH_LEDGER:-$LOGDIR/ledger.jsonl}"
"${BENCH_ENV[@]}" "BENCH_LEDGER=$LEDGER" \
  "BENCH_REQUIRE_BUSY=${BENCH_REQUIRE_BUSY:-1}" \
  "BENCH_SKIP_POWER_CHECK=${SKIP_POWER_CHECK:-0}" \
  "$THEROCK_PY" -u "$REPO_ROOT/scripts/bench_gpu_monitor.py" "$RUN_ID" "$@" \
  2>&1 | tee "$LOGDIR/$RUN_ID.log"
