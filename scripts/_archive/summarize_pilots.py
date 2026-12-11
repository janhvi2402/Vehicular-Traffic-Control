"""
scripts/summarize_pilots.py -- prints the pilot tables from the saved train_log.csv files (works for finished AND interrupted pilots).
Run from the project root:  python scripts/summarize_pilots.py
Writes the same text to runs/pilot_summary.txt so you can send that one file.
"""
import csv, glob, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lines = []
for d in sorted(glob.glob(os.path.join(ROOT, "runs", "pilot_actor_*"))):
    p = os.path.join(d, "train_log.csv")
    if not os.path.exists(p): continue
    rows = list(csv.DictReader(open(p)))
    if not rows: continue
    done = os.path.exists(os.path.join(d, "actor_final.pt"))
    lines.append(f"\n{os.path.basename(d)}   ({len(rows)} episodes logged, {'finished' if done else 'INTERRUPTED / still running'})")
    lines.append(f"{'episode':>8s}{'entropy':>10s}{'eligible':>10s}{'waiting':>10s}{'|td|':>8s}")
    for i in sorted({0, 1, 2, 4, 9, 19, 29, 39, 49, 59, len(rows) - 1}):
        if i < len(rows):
            r = rows[i]
            lines.append(f"{i:8d}{float(r['entropy']):10.4f}{float(r['eligible_fraction']):10.3f}{float(r['mean_waiting_time_ep']):10.1f}{float(r['abs_td_error']):8.3f}")
    last = rows[-10:]
    lines.append(f"last {len(last)} logged episodes: entropy {np.mean([float(r['entropy']) for r in last]):.4f}, "
                 f"eligible {np.mean([float(r['eligible_fraction']) for r in last]):.3f}, "
                 f"waiting {np.mean([float(r['mean_waiting_time_ep']) for r in last]):.1f}")
text = "\n".join(lines) if lines else "no pilot folders with a train_log.csv found in runs/"
print(text)
open(os.path.join(ROOT, "runs", "pilot_summary.txt"), "w").write(text + "\n")
print("\nsaved runs/pilot_summary.txt")