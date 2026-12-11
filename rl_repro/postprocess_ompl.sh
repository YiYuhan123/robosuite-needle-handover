#!/usr/bin/env bash
# Post-process the OMPL/BIT* paper-scale run: eval, videos, step traces.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="/home/tiger/Documents/robosuite/.venv_rl_gpu/bin/python"   # has OMPL
OUT="runs/paper_scale_ompl"

export NEEDLE_PLANNER=ompl
export NEEDLE_OMPL_TIME_LIMIT=0.5

"$PY" plot_log.py "$OUT/log.csv" --out "$OUT/training_curve.png"
"$PY" viz_video.py "$OUT/best.pt" --hold 15 --out "$OUT/handover_final.mp4"
"$PY" viz_video.py "$OUT/last.pt" --hold 15 --out "$OUT/handover_last.mp4"
"$PY" viz_video.py "$OUT/best.pt" --compare "$OUT/bc_warmstart.pt" \
    --hold 12 --out "$OUT/handover_rl_vs_bc.mp4"
"$PY" dump_steps.py --checkpoint "$OUT/best.pt" --search 100 \
    --label "DDPG+BC (OMPL BIT*, 5M)" --out "$OUT/rl_steps.csv"
"$PY" eval_compare.py --rl "$OUT/best.pt" --bc "$OUT/bc_warmstart.pt" \
    --bc-low runs/bc_only/best.pt --seeds 300 \
    --out "$OUT/compare.csv" --per-episode-out "$OUT/eval_per_episode.csv" \
    2>&1 | tee "$OUT/compare.md"
"$PY" eval_compare.py --rl "$OUT/last.pt" --bc "$OUT/bc_warmstart.pt" \
    --seeds 300 --out "$OUT/compare_last.csv" 2>&1 | tee "$OUT/compare_last.md"

cp "$OUT/handover_final.mp4" /home/tiger/Documents/robosuite/demo/paper_scale_ompl_handover.mp4
cp "$OUT/handover_last.mp4" /home/tiger/Documents/robosuite/demo/paper_scale_ompl_handover_last.mp4
cp "$OUT/handover_rl_vs_bc.mp4" /home/tiger/Documents/robosuite/demo/paper_scale_ompl_handover_vs_bc.mp4
echo "postprocess done: $OUT"
