#!/usr/bin/env bash
# Ablation sweep for the ForceP2 approach/align policy -- kinematic layer
# (A-group of the ablation plan).  One config = one change vs the base
# recipe; 3 training seeds per config; every trained best.pt is re-evaluated
# with eval_forcep_ckpt.py on the same 100 eval seeds (1000-1099) and the
# per-seed rows are aggregated into runs/abl_results/abl_summary.csv (+ .md).
#
# Usage:
#   ./run_ablations.sh                        # full sweep (~2 h, CPU)
#   ABL_ONLY=base,ego21 ./run_ablations.sh    # only the named configs
#   ABL_SEEDS="0 1" ./run_ablations.sh        # fewer training seeds
#   DRY=1 ./run_ablations.sh                  # print commands only
#
# Configs (name = "run/abl_<name>_seed<n>"):
#   base          full recipe (README defaults)              - the method
#   bconly        BC pretrain only, no DDPG fine-tune         - ablation A2
#   bconly_1k     BC only, 1000 demos                         - A2 (data scale)
#   bconly_500    BC only, 500 demos                          - A2 (data scale)
#   nobc          BC pretrain + DDPG with bc_coef=0           - A3 (BC anchor)
#   bc1 / bc005   bc_coef 1 / 0.05 (base uses 50)             - A3
#   sparse        sparse reward (no error shaping)            - A4
#   ego21         paper's 21-D ego-centric state              - A1
#   ego21_sparse  21-D state + sparse reward                  - A1 x A4
set -u

cd "$(dirname "$0")"
PY="${PY:-../.venv/bin/python}"
[ -x "$PY" ] || { echo "python not found: $PY"; exit 1; }

BASE_ARGS="--demos 2000 --bc-steps 20000 --epochs 8 --episodes 10 \
--updates 100 --eval-every 4 --eval-seeds 100 --bc-coef 50 --q-coef 0.05 \
--actor-lr 1e-5 --noise 0.01"

SEEDS="${ABL_SEEDS:-0 1 2}"
EVAL_SEEDS="${ABL_EVAL_SEEDS:-100}"

# name|extra args (empty = the full base recipe)
CONFIGS=(
  "base|"
  "bconly|--bc-only"
  "bconly_1k|--bc-only --demos 1000"
  "bconly_500|--bc-only --demos 500"
  "nobc|--bc-coef 0"
  "bc1|--bc-coef 1"
  "bc005|--bc-coef 0.05"
  "sparse|--reward-mode sparse"
  "ego21|--state-mode ego21"
  "ego21_sparse|--state-mode ego21 --reward-mode sparse"
)

RESULTS=runs/abl_results
mkdir -p "$RESULTS"

only() {  # $1 = config name; honour ABL_ONLY
  [ -z "${ABL_ONLY:-}" ] && return 0
  local IFS=,
  for n in $ABL_ONLY; do
    [ "$1" = "$n" ] && return 0
  done
  return 1
}

state_mode() { case "$1" in *ego21*) echo ego21 ;; *) echo err6 ;; esac; }

for cfg in "${CONFIGS[@]}"; do
  name="${cfg%%|*}"
  extra="${cfg#*|}"
  only "$name" || continue
  csv="$RESULTS/${name}.csv"
  rm -f "$csv"
  for s in $SEEDS; do
    out="runs/abl_${name}_seed${s}"
    log="${out}.log"
    if [ -f "$log" ] && grep -q "^done$" "$log"; then
      echo "[skip] $name seed $s (already done)"
    else
      echo "[train] $name seed $s -> $out"
      if [ -n "${DRY:-}" ]; then
        echo "  $PY train_forcep_align.py $BASE_ARGS $extra --seed $s --out $out"
        continue
      fi
      t0=$SECONDS
      $PY train_forcep_align.py $BASE_ARGS $extra --seed $s --out "$out" \
        > "$log" 2>&1 \
        || { echo "[FAIL] $name seed $s (see $log)"; continue; }
      echo "  done in $((SECONDS - t0))s"
    fi
    ckpt="$out/best.pt"
    if [ ! -f "$ckpt" ]; then
      echo "[FAIL] $name seed $s: no best.pt"
      continue
    fi
    echo "[eval ] $name seed $s <- $ckpt"
    if [ -n "${DRY:-}" ]; then
      echo "  $PY eval_forcep_ckpt.py --ckpt $ckpt --state-mode $(state_mode "$name") --seeds $EVAL_SEEDS --csv $csv"
      continue
    fi
    $PY eval_forcep_ckpt.py --ckpt "$ckpt" \
      --state-mode "$(state_mode "$name")" \
      --seeds "$EVAL_SEEDS" --csv "$csv" \
      || echo "[FAIL] eval $name seed $s"
  done
done

# Aggregate mean +/- std across training seeds -> abl_summary.csv / .md.
if [ -n "${DRY:-}" ]; then
  echo "[summary] skipped (DRY mode)"
  exit 0
fi
"$PY" - "$RESULTS" <<'PY'
import csv, os, sys

import numpy as np

d = sys.argv[1]
rows = []
for f in sorted(os.listdir(d)):
    if not f.endswith(".csv") or f.startswith("abl_summary") \
            or f.startswith("phys_ablation"):
        continue
    name = f[:-4]
    with open(os.path.join(d, f)) as fh:
        r = list(csv.DictReader(fh))
    if not r:
        continue
    keys = [k for k in r[0] if k != "run"]
    m = {k: (np.mean([float(x[k]) for x in r]),
             np.std([float(x[k]) for x in r])) for k in keys}
    rows.append((name, len(r), m))

def fmt(m, k):
    return f"{m[k][0]:.4f}+/-{m[k][1]:.4f}"

out = os.path.join(d, "abl_summary.csv")
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["config", "n"] + [k for k in keys])
    for name, n, m in sorted(rows):
        w.writerow([name, n] + [fmt(m, k) for k in keys])

lines = ["| config | n | success | pos_mm | rot_deg | steps | "
         "worst_pos_mm | worst_rot_deg |",
         "|---|---|---|---|---|---|---|---|"]
for name, n, m in sorted(rows):
    lines.append(f"| {name} | {n} | {fmt(m, 'success')} | {fmt(m, 'pos_mm')} | "
                 f"{fmt(m, 'rot_deg')} | {fmt(m, 'steps')} | "
                 f"{fmt(m, 'worst_pos_mm')} | {fmt(m, 'worst_rot_deg')} |")
md = "\n".join(lines) + "\n"
with open(os.path.join(d, "abl_summary.md"), "w") as fh:
    fh.write(md)
print(md)
PY
