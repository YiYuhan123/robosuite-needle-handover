#!/usr/bin/env bash
# Stage-by-stage reproduction of Chiu et al., ICRA 2021
# "Bimanual Regrasping for Suture Needles using RL for Rapid Motion Planning".
#
# Stages:
#   01_expert   : RRT-Connect expert demos (paper uses reverse BIT*)
#   02_bc       : BC warm start
#   03_ddpg_bc  : DDPG + BC with mixed exploration
#   04_eval     : RL vs BC vs random vs planner
#   05_report   : REPORT.md written by hand after the run
#
# The paper scale is `train.py --paper-scale` (9900 demos, 5M updates);
# this script runs the same method at a compute-feasible scale on CPU.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="/home/tiger/Documents/robosuite/.venv/bin/python"
ROOT="$HERE/runs/paper_repro"
TRAIN="$ROOT/03_ddpg_bc"

mkdir -p "$ROOT"/{01_expert,02_bc,03_ddpg_bc,04_eval,05_report}

echo "=============================================================="
echo "Stage 0/3: expert demos + BC warm start + DDPG+BC"
echo "=============================================================="
"$PY" train.py \
  --seed 0 \
  --prefill-demos 5000 \
  --bc-pretrain-steps 30000 \
  --epochs 50 --iters 5 --episodes 3 --updates 100 \
  --test-episodes 100 --eval-every 5 \
  --out "$TRAIN" 2>&1 | tee "$TRAIN/train.log"

# Stage 1/2 artifacts are produced inside the training run; copy the
# stage-specific pieces into their own folders.
cp "$TRAIN/demos.csv"          "$ROOT/01_expert/demos.csv"
cp "$TRAIN/bc_warmstart.pt"    "$ROOT/02_bc/bc_warmstart.pt"
cp "$TRAIN/bc_metrics.json"    "$ROOT/02_bc/bc_metrics.json"
"$PY" plot_log.py "$TRAIN/log.csv" --out "$TRAIN/training_curve.png"

echo "=============================================================="
echo "Stage 1/3: expert path video + step trace"
echo "=============================================================="
"$PY" viz_video.py --expert --seed 10000 \
  --out "$ROOT/01_expert/expert_path.mp4"
"$PY" dump_steps.py --expert --seed 10000 --label "expert RRT-Connect" \
  --out "$ROOT/01_expert/expert_steps.csv"

echo "=============================================================="
echo "Stage 2/3: BC-only video + step trace"
echo "=============================================================="
"$PY" viz_video.py "$ROOT/02_bc/bc_warmstart.pt" \
  --label "BC-only (warm start)" \
  --out "$ROOT/02_bc/handover_bc.mp4"
"$PY" dump_steps.py --checkpoint "$ROOT/02_bc/bc_warmstart.pt" --search 100 \
  --label "BC-only (warm start)" \
  --out "$ROOT/02_bc/bc_steps.csv"

echo "=============================================================="
echo "Stage 3/3: DDPG+BC video, RL-vs-BC video, step trace"
echo "=============================================================="
"$PY" viz_video.py "$TRAIN/best.pt" \
  --out "$TRAIN/handover_rl.mp4"
"$PY" viz_video.py "$TRAIN/best.pt" --compare "$ROOT/02_bc/bc_warmstart.pt" \
  --out "$TRAIN/handover_rl_vs_bc.mp4"
"$PY" dump_steps.py --checkpoint "$TRAIN/best.pt" --search 100 \
  --label "DDPG+BC (RL+BC)" \
  --out "$TRAIN/rl_steps.csv"

echo "=============================================================="
echo "Evaluation: RL vs BC vs random vs planner"
echo "=============================================================="
"$PY" eval_compare.py \
  --rl "$TRAIN/best.pt" \
  --bc "$ROOT/02_bc/bc_warmstart.pt" \
  --bc-low runs/bc_only/best.pt \
  --seeds 100 \
  --out "$ROOT/04_eval/compare.csv" \
  --per-episode-out "$ROOT/04_eval/eval_per_episode.csv" \
  2>&1 | tee "$ROOT/04_eval/compare.md"

echo
echo "done. artifacts:"
find "$ROOT" -maxdepth 2 -type f | sort
