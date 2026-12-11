"""
scripts/compare_all.py -- the final fair comparison table of DQN, PPO, AC, CA and GNN-CA (+ baselines).

Reads runs/<algo>_seed<s>/<eval_dir>/summary.json (written by dqn/ppo/twotimescale evaluate.py, which all share the
same protocol: SUMO seeds 1000..1009, greedy actions). For each algorithm it averages each seed's evaluation mean and
reports mean +- std ACROSS TRAINING SEEDS (the honest spread), plus the number of seeds found. Baselines (random,
fixed-cycle, always-switch, max-pressure) are taken from ONE summary (they do not depend on the algorithm).

    python scripts/compare_all.py                       # 4x4, eval_4x4
    python scripts/compare_all.py --eval_dir eval_3x3   # unseen 3x3 topology
    python scripts/compare_all.py --eval_dir eval_4x4_x2
Writes runs/comparison_<eval_dir>.csv and .md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGOS = [("dqn", "DQN"), ("ppo", "PPO"), ("ac", "AC"), ("ca", "CA"), ("gnn_ca", "GNN-CA")]
BASELINES = [("fixed_cycle", "Fixed-cycle (tuned)"), ("max_pressure", "Max-pressure"),
             ("always_switch", "Always-switch"), ("random", "Random")]
METRICS = [("mean_waiting_time", "wait/step (s)"), ("mean_vehicle_wait", "wait/vehicle (s)"),
           ("mean_queue_length", "queue (veh)"), ("throughput", "throughput"), ("n_switch_votes", "switches"),
           ("n_teleports", "teleports")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=os.path.join(PROJECT_ROOT, "runs"))
    p.add_argument("--eval_dir", default="eval_4x4")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()

    rows, base_summary = [], None
    for key, label in ALGOS:
        per_seed = []
        for s in a.seeds:
            f = os.path.join(a.runs, f"{key}_seed{s}", a.eval_dir, "summary.json")
            if os.path.exists(f):
                with open(f) as fh:
                    d = json.load(fh)
                per_seed.append(d)
                base_summary = base_summary or d
        if not per_seed:
            print(f"  (no {label} results in {a.eval_dir})")
            continue
        row = {"method": label, "n_seeds": len(per_seed)}
        for m, _ in METRICS:
            vals = np.array([d["algo"][m]["mean"] for d in per_seed])
            row[m] = (float(vals.mean()), float(vals.std()))
        rows.append(row)
    if base_summary is None:
        raise SystemExit("no summaries found")
    for key, label in BASELINES:
        if key in base_summary:
            rows.append({"method": label, "n_seeds": "-",
                         **{m: (base_summary[key][m]["mean"], base_summary[key][m]["std"]) for m, _ in METRICS}})

    ref = next(r for r in rows if r["method"].startswith("Fixed-cycle"))["mean_waiting_time"][0]
    hdr = ["method", "seeds"] + [lab for _, lab in METRICS] + ["vs fixed-cycle (wait)"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        cells = [r["method"], str(r["n_seeds"])] + [f"{r[m][0]:.1f} ± {r[m][1]:.1f}" for m, _ in METRICS]
        cells.append(f"{100 * (ref - r['mean_waiting_time'][0]) / ref:+.1f}%")
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    print(f"\n{a.eval_dir}: learned methods = mean ± std over training seeds (each seed: mean of 10 eval episodes); "
          f"baselines = mean ± std over the 10 eval episodes\n")
    print(md)
    out = os.path.join(a.runs, f"comparison_{a.eval_dir}")
    with open(out + ".md", "w", encoding="utf-8") as f:
        f.write(md + "\n")
    with open(out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_seeds"] + [x for m, _ in METRICS for x in (m + "_mean", m + "_std")])
        for r in rows:
            w.writerow([r["method"], r["n_seeds"]] + [x for m, _ in METRICS for x in r[m]])
    print(f"\nSaved {out}.md and {out}.csv")


if __name__ == "__main__":
    main()
