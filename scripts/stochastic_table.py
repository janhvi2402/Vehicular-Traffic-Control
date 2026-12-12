"""
scripts/stochastic_table.py -- greedy vs stochastic (sampled actions) evaluation on 4x4, per seed and mean +- sd over seeds.

    python scripts/stochastic_table.py

Reads runs/<algo>_seed<N>/eval_4x4/summary.json (greedy) and eval_4x4_stochastic/summary.json (sampled).
Prints mean waiting time, wait per vehicle and switch votes, and saves runs/aggregate/stochastic_vs_greedy_4x4.csv.
"""
import csv
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGOS = ["ppo", "ac", "ca", "gnn_ca"]


def get(path, algo, key):
    if not os.path.exists(path):
        return float("nan")
    return json.load(open(path))[algo].get(key, {}).get("mean", float("nan"))


rows = []
print(f"{'algo':8}{'seed':>5}{'greedy wait':>13}{'sampled wait':>14}{'greedy veh_wait':>17}{'sampled veh_wait':>18}{'sampled votes':>15}")
for a in ALGOS:
    for s in range(3):
        g = os.path.join(ROOT, "runs", f"{a}_seed{s}", "eval_4x4", "summary.json")
        st = os.path.join(ROOT, "runs", f"{a}_seed{s}", "eval_4x4_stochastic", "summary.json")
        r = {"algo": a, "seed": s,
             "greedy_wait": get(g, a, "mean_waiting_time"), "sampled_wait": get(st, a, "mean_waiting_time"),
             "greedy_veh_wait": get(g, a, "mean_vehicle_wait"), "sampled_veh_wait": get(st, a, "mean_vehicle_wait"),
             "sampled_votes": get(st, a, "n_switch_votes")}
        rows.append(r)
        print(f"{a:8}{s:>5}{r['greedy_wait']:13.2f}{r['sampled_wait']:14.2f}{r['greedy_veh_wait']:17.2f}"
              f"{r['sampled_veh_wait']:18.2f}{r['sampled_votes']:15.0f}")

print(f"\n{'algo':8}{'greedy wait mean+-sd':>24}{'sampled wait mean+-sd':>25}")
for a in ALGOS:
    g = np.array([r["greedy_wait"] for r in rows if r["algo"] == a])
    st = np.array([r["sampled_wait"] for r in rows if r["algo"] == a])
    print(f"{a:8}{np.nanmean(g):15.2f} +- {np.nanstd(g, ddof=1):5.2f}{np.nanmean(st):16.2f} +- {np.nanstd(st, ddof=1):5.2f}")

out = os.path.join(ROOT, "runs", "aggregate", "stochastic_vs_greedy_4x4.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"\nsaved {out}   (nan = summary.json missing for that run)")