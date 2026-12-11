#!/usr/bin/env python
"""EXP-B: deploy EXP-A ablation checkpoints into the physical two-arm scene.

For every config in CONFIGS this runs the real-size (24 mm / 0.30 mm) ForceP2
demo on physical seeds 0..7 with ``--rl-align`` and parses the standard output.
Raw per-seed logs are kept under ``out/expb_<config>_seed0/seed<k>.log`` and a
machine-readable summary is written to
``rl_repro/runs/abl_results/phys_ablation_summary.csv``.

Configs are evaluated in parallel (one worker per config, seeds sequential
inside a worker) because each config uses its own checkpoint and log folder.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "bin", "python")
DEMO = os.path.join(
    ROOT, "robosuite-master", "robosuite", "demos",
    "demo_curved_needle_handover_real.py",
)
DEMOS_DIR = os.path.dirname(DEMO)
OUT_DIR = os.path.join(ROOT, "out")
RESULT_DIR = os.path.join(ROOT, "rl_repro", "runs", "abl_results")

CONFIGS = ["base", "bconly", "nobc", "bc1", "bc005", "sparse",
           "ego21", "ego21_sparse"]
SEEDS = list(range(8))

RE_ALIGN = re.compile(
    r"RL align (OK|FAILED) \(pos=([\d.]+) mm, rot=([\d.]+) deg, (\d+)")
RE_LIFT = re.compile(
    r"step (\d+): lift1 done, .*?success=(True|False), reward=([\d.-]+)")
RE_RESULT = re.compile(r"\[ep 0\] result = (\S+)\s+\(steps = (\d+)\)")
RE_R0R1 = re.compile(r"robot0<->robot1 contact steps\s*:\s*(\d+)")
RE_NONPAD = re.compile(r"needle vs robot non-pad steps\s*:\s*(\d+)")


def run_one(cfg: str, seed: int, egl_id: int, timeout: float) -> dict:
    ckpt = os.path.join(ROOT, "rl_repro", "runs", f"abl_{cfg}_seed0", "best.pt")
    log_dir = os.path.join(OUT_DIR, f"expb_{cfg}_seed0")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"seed{seed}.log")
    cmd = [
        PY, DEMO, "--headless", "--config", "opposed",
        "--forceps", "--rl-align", "--rl-policy", ckpt,
        "--seed", str(seed),
    ]
    env = {**os.environ, "MUJOCO_GL": "egl",
           "MUJOCO_EGL_DEVICE_ID": str(egl_id),
           "PYTHONPATH": DEMOS_DIR + (":" + os.environ["PYTHONPATH"]
                                      if os.environ.get("PYTHONPATH") else "")}
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=OUT_DIR, capture_output=True, text=True,
                              env=env, timeout=timeout)
        txt = proc.stdout + "\n" + proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        txt = ((exc.stdout or "") if isinstance(exc.stdout, str)
               else (exc.stdout or b"").decode("utf-8", "replace"))
        txt += ((exc.stderr or "") if isinstance(exc.stderr, str)
                else (exc.stderr or b"").decode("utf-8", "replace"))
        txt += f"\n[TIMEOUT after {timeout}s]\n"
        rc = -9
    with open(log_path, "w") as fh:
        fh.write(txt)

    rec = {
        "config": cfg, "seed": seed, "returncode": rc,
        "wall_s": round(time.time() - t0, 1),
        "ckpt": ckpt, "log": log_path,
        "align_ok": None, "pos_mm": None, "rot_deg": None, "rl_steps": None,
        "success": None, "total_steps": None, "reward": None,
        "r0r1": None, "nonpad": None,
    }
    m = RE_ALIGN.search(txt)
    if m:
        rec["align_ok"] = m.group(1) == "OK"
        rec["pos_mm"] = float(m.group(2))
        rec["rot_deg"] = float(m.group(3))
        rec["rl_steps"] = int(m.group(4))
    m = RE_LIFT.search(txt)
    if m:
        rec["total_steps"] = int(m.group(1))
        rec["success"] = m.group(2) == "True"
        rec["reward"] = float(m.group(3))
    m = RE_RESULT.search(txt)
    if m:
        rec["result"] = m.group(1)
        if rec["total_steps"] is None:
            rec["total_steps"] = int(m.group(2))
        if rec["success"] is None:
            rec["success"] = m.group(1) == "success"
    else:
        rec["result"] = None
    m = RE_R0R1.search(txt)
    if m:
        rec["r0r1"] = int(m.group(1))
    m = RE_NONPAD.search(txt)
    if m:
        rec["nonpad"] = int(m.group(1))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    recs: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for i, cfg in enumerate(configs):
            ckpt = os.path.join(ROOT, "rl_repro", "runs",
                                f"abl_{cfg}_seed0", "best.pt")
            if not os.path.exists(ckpt):
                print(f"[SKIP] missing {ckpt}", flush=True)
                continue
            for sd in seeds:
                fut = pool.submit(run_one, cfg, sd, i % 2, args.timeout)
                futures[fut] = (cfg, sd)
        for fut in as_completed(futures):
            cfg, sd = futures[fut]
            rec = fut.result()
            recs.append(rec)
            print(
                f"[{cfg:12s} seed {sd}] res={rec['result']} "
                f"align={'OK' if rec['align_ok'] else 'FAIL'} "
                f"pos={rec['pos_mm']}mm rot={rec['rot_deg']}deg "
                f"steps={rec['total_steps']} reward={rec['reward']} "
                f"wall={rec['wall_s']}s rc={rec['returncode']}", flush=True)

    recs.sort(key=lambda r: (configs.index(r["config"]), r["seed"]))

    # Per-seed CSV (all raw parsed fields).
    per_seed = os.path.join(RESULT_DIR, "phys_ablation_per_seed.csv")
    fields = ["config", "seed", "ckpt", "result", "success", "align_ok",
              "pos_mm", "rot_deg", "rl_steps", "total_steps", "reward",
              "r0r1", "nonpad", "wall_s", "returncode", "log"]
    with open(per_seed, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)

    # Per-config aggregation (same columns as the report table).
    rows = []
    for cfg in configs:
        rs = [r for r in recs if r["config"] == cfg]
        if not rs:
            continue
        ok = [r for r in rs if r["success"]]
        pos = [r["pos_mm"] for r in rs if r["pos_mm"] is not None]
        rot = [r["rot_deg"] for r in rs if r["rot_deg"] is not None]
        rls = [r["rl_steps"] for r in rs if r["rl_steps"] is not None]
        tot = [r["total_steps"] for r in rs if r["total_steps"] is not None]
        tot_ok = [r["total_steps"] for r in ok if r["total_steps"] is not None]
        rew = [r["reward"] for r in ok if r["reward"] is not None]
        strict = [r for r in rs if r["align_ok"]
                  and r["pos_mm"] is not None and r["pos_mm"] < 4.0
                  and r["rot_deg"] is not None and r["rot_deg"] < 6.0]
        stall = [r for r in rs if r["align_ok"] and r not in strict]
        r0r1 = [r["r0r1"] for r in rs if r["r0r1"] is not None]
        nonpad = [r["nonpad"] for r in rs if r["nonpad"] is not None]
        rows.append({
            "config": cfg,
            "succ_cnt": f"{len(ok)}/{len(rs)}",
            "strict_cnt": f"{len(strict)}/{len(rs)}",
            "stall_cnt": f"{len(stall)}/{len(rs)}",
            "pos_mm_mean": f"{np.mean(pos):.2f}" if pos else "—",
            "pos_mm_max": f"{np.max(pos):.2f}" if pos else "—",
            "rot_deg_mean": f"{np.mean(rot):.2f}" if rot else "—",
            "rot_deg_max": f"{np.max(rot):.2f}" if rot else "—",
            "rl_steps_mean": f"{np.mean(rls):.1f}" if rls else "—",
            "tot_steps_mean": f"{np.mean(tot):.1f}" if tot else "—",
            "tot_steps_succ_mean": f"{np.mean(tot_ok):.1f}" if tot_ok else "—",
            "reward_mean": f"{np.mean(rew):.3f}" if rew else "—",
            "r0r1_sum": str(sum(r0r1)) if r0r1 else "—",
            "nonpad_sum": str(sum(nonpad)) if nonpad else "—",
            "nonpad_mean": f"{np.mean(nonpad):.1f}" if nonpad else "—",
        })

    out_csv = os.path.join(RESULT_DIR, "phys_ablation_summary.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved:", out_csv)
    print("Saved:", per_seed)
    for row in rows:
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
