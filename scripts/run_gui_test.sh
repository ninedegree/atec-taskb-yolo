#!/usr/bin/env bash
# Launch Task B in the interactive GUI. Simulation time is controlled by
# --seconds (50 control steps per simulated second).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SECONDS_SIM=60
SEED=42
SINGLE=0
AUTO_GRASP=1
NAVTEST=0
REAL_TIME=1
DEBUG=0
SENSOR_OUTPUT=""
PYTHON="${TASKB_PYTHON:-/opt/conda/envs/isaaclab/bin/python}"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_gui_test.sh [options]

Options:
  --seconds N       Simulated seconds to run (default: 60; 0.02 s per control step)
  --seed N          Task seed (default: 42)
  --single          Stop at the first READY_FOR_GRASP instead of continuing
  --no-auto-grasp   Do not auto-set the grasp result; wait for set_grasp_result()
  --navtest         Test-only: truth despawn decides grasp success; stop at READY_FOR_PLACE
  --fast            Do not pace the simulation to real time
  --debug           Print navigation/perception debug lines
  --sensor-output D Save the first ready sensor snapshot to directory D
  -h, --help        Show this help

Examples:
  bash scripts/run_gui_test.sh --seconds 60
  bash scripts/run_gui_test.sh --seconds 120 --seed 7 --single
  bash scripts/run_gui_test.sh --seconds 600 --navtest --fast --debug
  bash scripts/run_gui_test.sh --seconds 30 --debug --sensor-output runs/gui_snapshot
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seconds)
      SECONDS_SIM="${2:?missing value for --seconds}"
      shift 2
      ;;
    --seed)
      SEED="${2:?missing value for --seed}"
      shift 2
      ;;
    --single)
      SINGLE=1
      shift
      ;;
    --no-auto-grasp)
      AUTO_GRASP=0
      shift
      ;;
    --navtest)
      NAVTEST=1
      AUTO_GRASP=0
      shift
      ;;
    --fast)
      REAL_TIME=0
      shift
      ;;
    --debug)
      DEBUG=1
      shift
      ;;
    --sensor-output)
      SENSOR_OUTPUT="${2:?missing value for --sensor-output}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! awk -v value="$SECONDS_SIM" 'BEGIN { exit !(value > 0) }'; then
  echo "--seconds must be a positive number." >&2
  exit 2
fi
if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
  echo "--seed must be a non-negative integer." >&2
  exit 2
fi
if [[ "$NAVTEST" -eq 1 && "$SINGLE" -eq 1 ]]; then
  echo "--navtest and --single cannot be used together." >&2
  exit 2
fi

STEPS="$(awk -v seconds="$SECONDS_SIM" 'BEGIN { printf "%d", seconds / 0.02 + 0.5 }')"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python not found: $PYTHON" >&2
  echo "Set TASKB_PYTHON=/path/to/isaaclab/python." >&2
  exit 2
fi
if [[ -z "${DISPLAY:-}" ]]; then
  export DISPLAY=:20.0
fi

ARGS=(
  "--enable_cameras"
  "--steps" "$STEPS"
  "--seed" "$SEED"
)
if [[ "$REAL_TIME" -eq 1 ]]; then
  ARGS+=("--real-time")
fi
if [[ "$DEBUG" -eq 1 ]]; then
  ARGS+=("--debug")
  export TASKB_DEBUG=1
fi
if [[ -n "$SENSOR_OUTPUT" ]]; then
  ARGS+=("--sensor-output" "$SENSOR_OUTPUT")
fi
if [[ "$NAVTEST" -eq 1 ]]; then
  ARGS+=("--navtest")
fi

export TASKB_PYTHON="$PYTHON"
export TASKB_AUTO_GRASP="$AUTO_GRASP"
export TASKB_SINGLE_OBJECT="$SINGLE"

echo "TaskB GUI test"
echo "  simulation time : ${SECONDS_SIM} s"
echo "  control steps   : ${STEPS}"
echo "  seed            : ${SEED}"
echo "  single target   : ${SINGLE}"
echo "  auto grasp      : ${AUTO_GRASP}"
echo "  navtest         : ${NAVTEST}"
echo "  real time       : ${REAL_TIME}"
echo "  DISPLAY         : ${DISPLAY}"
echo "  python          : ${PYTHON}"
echo

exec bash scripts/run_taskb.sh "${ARGS[@]}"
