"""
scripts/check_runs.py -- health check of the AC / CA / GNN-CA training runs while they train or after they finish.

    python scripts/check_runs.py                 # all runs/{ac,ca,gnn_ca}_seed*/train_log.csv

Per run, over the last 10 updates: mean training wait/step, greedy switch rate and timer score (computed every update
on that episode's own states by the greedy policy, see trainer.greedy_diagnostics):
  greedy switch rate > 0.97          -> always-switch collapse
  timer score        < 0.02          -> the greedy policy only looks at elapsed green time (a fixed timer)
  otherwise                          -> adaptive (decisions depend on the traffic state)
Reference (pilot, seed 9): CA after 30 updates 0.74 / 0.47; AC after 50 updates 0.88 / 0.24; fixed-time and always-switch 1.00 / 0.00.
Before update ~60 a "collapsed" verdict is normal for AC (its actor is on the slow timescale).
"""
from __future__ import annotations

import csv
import glob
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    paths = sorted(glob.glob(os.path.join(PROJECT_ROOT, "runs", "*_seed*", "train_log.csv")))
    paths = [p for p in paths if os.path.basename(os.path.dirname(p)).split("_seed")[0] in ("ac", "ca", "gnn_ca")]
    if not paths:
        raise SystemExit("no runs/ac_seed*, runs/ca_seed*, runs/gnn_ca_seed* train logs found")
    print(f"{'run':<16}{'update':>7}{'wait/step':>11}{'greedy':>8}{'timer':>7}  verdict")
    for p in paths:
        with open(p) as f:
            rows = list(csv.DictReader(f))
        if not rows or "timer_score" not in rows[0]:
            print(f"{os.path.basename(os.path.dirname(p)):<16} (no diagnostics: old code or empty log)")
            continue
        last = rows[-10:]
        mean = lambda k: sum(float(r[k]) for r in last) / len(last)   # noqa: E731
        u, w, g, t = int(rows[-1]["update"]), mean("mean_waiting_time_ep"), mean("greedy_switch_rate"), mean("timer_score")
        if g > 0.97:
            v = "ALWAYS-SWITCH (early: normal before update ~60)" if u < 60 else "ALWAYS-SWITCH COLLAPSE -> send me this log"
        elif t < 0.02:
            v = "FIXED TIMER" + (" (early)" if u < 60 else " -> send me this log")
        else:
            v = "adaptive"
        print(f"{os.path.basename(os.path.dirname(p)):<16}{u:>7}{w:>11.1f}{g:>8.3f}{t:>7.3f}  {v}")


if __name__ == "__main__":
    main()
