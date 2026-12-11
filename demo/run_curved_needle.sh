#!/usr/bin/env bash
# Run the two-arm curved surgical-needle handover demo.
#
#   ./run_curved_needle.sh                 # big, visible needle (opposed), record video
#   ./run_curved_needle.sh --headless      # no video, just the phase log + success
#   ./run_curved_needle.sh --config parallel --seed 2
#   ./run_curved_needle.sh --small         # base (realistic 14 cm) needle instead of big
#   ./run_curved_needle.sh --real          # REAL-SIZE 24 mm / 0.60 mm needle
#   ./run_curved_needle.sh --real --video  # pose-compliant, no-clip handover video
#   ./run_curved_needle.sh --real --forceps --rl-align  # RL approach/align
#
# Everything is executed from this folder; the demos themselves live in
# ../robosuite-master/robosuite/demos.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
DEMOS="$ROOT/robosuite-master/robosuite/demos"
PY="$ROOT/.venv/bin/python"
OUT="$ROOT/out"
mkdir -p "$OUT"

if [[ ! -x "$PY" ]]; then
  echo "Python env not found at $PY -- run scripts/setup_native.sh first" >&2
  exit 1
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export PYTHONPATH="$DEMOS${PYTHONPATH:+:$PYTHONPATH}"

SMALL=0
REAL=0
ARGS=()
for a in "$@"; do
  if [[ "$a" == "--small" ]]; then
    SMALL=1
  elif [[ "$a" == "--real" ]]; then
    REAL=1
  else
    ARGS+=("$a")
  fi
done

cd "$OUT"
if [[ $REAL -eq 1 ]]; then
  exec "$PY" "$DEMOS/demo_curved_needle_handover_real.py" --camera handoverview "${ARGS[@]}"
elif [[ $SMALL -eq 1 ]]; then
  exec "$PY" "$DEMOS/demo_curved_needle_handover.py" --camera agentview "${ARGS[@]}"
else
  exec "$PY" "$DEMOS/demo_curved_needle_handover_big.py" --camera agentview "${ARGS[@]}"
fi
