#!/usr/bin/env bash
# B-group: run one trained policy through the physical ForceP2 handover demo
# and collect the per-seed logs (the kinematic A-group is run_ablations.sh).
#
# Usage:
#   ./run_abl_physical.sh <policy.ckpt> [seed-list]   # with RL align
#   ./run_abl_physical.sh --baseline [seed-list]      # scripted, same 10 cm start
#
#   ./run_abl_physical.sh runs/abl_base_seed0/best.pt 0 1 2 3 4 5 6 7
#
# The B1-B5 variants (lookahead / low-pass / step cap / velocity / handoff
# threshold) are one-line edits in
#   robosuite-master/robosuite/demos/forcep_align_policy.py
#     :85  action_p   (30 mm lookahead)
#     :136 low-pass   (0.6/0.4)
#     :154 step cap   (4 mm / 4 deg)
#   robosuite-master/robosuite/demos/demo_curved_needle_handover_real.py
#     :555 velocity   (x 0.7)
#     :662 handoff    (4 mm / 6 deg)
# Re-run this script after each edit; keep one log dir per variant.
set -u

ORIG="$(pwd)"
cd "$(dirname "$0")/.."

SEEDS="0 1 2 3 4 5 6 7"
if [ "${1:-}" = "--baseline" ]; then
  MODE=baseline
  shift
  NAME=baseline
else
  MODE=rl
  CKPT="${1:?usage: run_abl_physical.sh <policy.ckpt> [seed-list]}"
  shift
  CKPT="$(readlink -f "$ORIG/$CKPT")"
  [ -f "$CKPT" ] || { echo "missing checkpoint: $CKPT"; exit 1; }
  NAME="$(basename "$(dirname "$CKPT")")"
fi
[ $# -ge 1 ] && SEEDS="$*"

mkdir -p "out/phys_$NAME"
for s in $SEEDS; do
  log="out/phys_${NAME}/seed${s}.log"
  if [ "$MODE" = rl ]; then
    ./demo/run_curved_needle.sh --real --headless --forceps --seed "$s" \
      --rl-align --rl-policy "$CKPT" > "$log" 2>&1
  else
    ./demo/run_curved_needle.sh --real --headless --forceps --seed "$s" \
      --align-back 0.10 > "$log" 2>&1
  fi
  echo "seed $s: $(grep -E '\[ep 0\] result|succeeded:' "$log" | tail -n1)"
done
echo "logs: out/phys_${NAME}/seed*.log"
