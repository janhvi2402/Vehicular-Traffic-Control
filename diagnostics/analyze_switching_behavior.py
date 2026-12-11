"""
diagnostics/analyze_switching_behavior.py  -- PNG only; correlations printed to console.
Is the learned switching congestion-driven or timer-driven? One deterministic episode;
only ELIGIBLE decision points are used (action_mask==1: not yellow and elapsed >= min_green).
Phase convention (verified against grid4x4.net.xml for all 16 junctions): phase 0 serves E+W,
phase 2 serves N+S; phases 1 and 3 are yellow and never eligible.
Note: queue/wait come from node_features, which are clipped at QUEUE_NORM=20 / WAIT_NORM=300
per approach, so very congested approaches saturate.

  python -m diagnostics.analyze_switching_behavior --algo dqn --checkpoint runs/dqn_seed0/qnet_final.pt --seed 1000
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # Play button: find project root
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from diagnostics.diag_common import (add_common_args, default_out, footer, load_policy,
                                     make_env, run_logged_episode)

APPROACH_ORDER = ["N", "E", "S", "W"]  # must match TrafficGridEnv.APPROACH_ORDER
# upper edge exclusive, except the last bin, which is the forced-cap point (the env forces the switch at max_green - decision_interval + 1 = 86 s)
BINS = [(10, 15), (15, 20), (20, 30), (30, 50), (50, 86), (86, 91)]


def bin_label(lo, hi):
    return "86 (forced cap)" if lo == 86 else f"{lo}-{hi}s"


def collect(log, env):
    rows = []
    for feats, mask, act in zip(log["feats"], log["mask"], log["actions"]):
        for i in range(env.n_agents):
            if mask[i] < 0.5:
                continue                                   # eligible decision points only
            phase_idx = int(round(float(feats[i, 8]) * 3))
            served = ["E", "W"] if phase_idx == 0 else ["N", "S"] if phase_idx == 2 else None
            if served is None:
                continue
            s_idx = [APPROACH_ORDER.index(a) for a in served]
            w_idx = [j for j in range(4) if j not in s_idx]
            q, w = feats[i, 0:4] * env.QUEUE_NORM, feats[i, 4:8] * env.WAIT_NORM
            rows.append((np.rint(feats[i, 10] * env.cfg.max_green), q[s_idx].sum(), q[w_idx].sum(),
                         w[s_idx].sum(), w[w_idx].sum(), int(act[i])))
    return np.array(rows, dtype=np.float64)


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    args, _ = p.parse_known_args()
    policy, cfg = load_policy(args.algo, args.checkpoint, args.net_file)
    env = make_env(args, cfg)
    log = run_logged_episode(env, policy, args.seed)
    R = collect(log, env)
    env.close()
    if len(R) == 0:
        raise SystemExit("no eligible decision points were collected in this episode -- nothing to analyse")
    print("NOTE: in the last bin (86+ s) the env forces the switch whatever the vote is; the bar shows the VOTE probability, not whether a switch happened.")

    elapsed, sq, wq, sw, ww, act = R.T
    imb = ww - sw
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    print(f"eligible decision points: {len(R)}   overall switch rate: {act.mean():.3f}")
    print("\nswitch rate by elapsed bin")
    rates, labels = [], []
    ns, ks = [], []
    for lo, hi in BINS:
        m = (elapsed >= lo) & (elapsed < hi)
        labels.append(bin_label(lo, hi)); rates.append(act[m].mean() if m.any() else 0.0)
        ns.append(int(m.sum())); ks.append(int(act[m].sum()))          # counts for the Wilson error bars (were never filled)
        print(f"  {bin_label(lo, hi):>9s}: n={int(m.sum()):5d}  switch_rate={rates[-1]:.3f}")
    print("\ncorrelation of the switch decision with:")
    for name, v in [("elapsed", elapsed), ("served_queue", sq), ("waiting_queue", wq),
                    ("served_wait", sw), ("waiting_wait", ww), ("imbalance(wait-side minus served-side wait)", imb)]:
        print(f"  {name:45s} {corr(act, v):+.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ci = [wilson(k, n) for k, n in zip(ks, ns)]
    yerr = np.array([[r - l, h - r] for r, (l, h) in zip(rates, ci)]).T
    b0 = axes[0].bar(labels, rates, yerr=yerr, capsize=4, color="#0F6E56")
    for b, n, (l, h) in zip(b0, ns, ci):
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.02, f"n={n}", ha="center", fontsize=8)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_xlabel("elapsed green time"); axes[0].set_ylabel("P(switch | eligible)")
    axes[0].set_title("Switch rate vs elapsed green time")
    m10 = (elapsed >= 10) & (elapsed < 15)
    if m10.sum() >= 3:
        q1, q3 = np.percentile(imb[m10], [33, 67])
        groups = [("Low\n(waiting<<served)", imb[m10] < q1), ("Mid", (imb[m10] >= q1) & (imb[m10] < q3)),
                  ("High\n(waiting>>served)", imb[m10] >= q3)]
        a10 = act[m10]
        ns_g = [int(g[1].sum()) for g in groups]
        ks_g = [int(a10[g[1]].sum()) for g in groups]
        rt_g = [k / n if n else 0.0 for k, n in zip(ks_g, ns_g)]
        ci_g = [wilson(k, n) for k, n in zip(ks_g, ns_g)]
        yerr = np.array([[r - l, h - r] for r, (l, h) in zip(rt_g, ci_g)]).T
        b1 = axes[1].bar([g[0] for g in groups], rt_g, yerr=yerr, capsize=4, color="#993556")
        for b, n, (l, h) in zip(b1, ns_g, ci_g):
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.02, f"n={n}", ha="center", fontsize=9)
        print("counts per imbalance tercile (elapsed 10-15 s):", ns_g)
        print("\nswitch rate by imbalance tercile at elapsed 10-15s:",
              [round(float(act[m10][g[1]].mean()), 3) if g[1].any() else None for g in groups])
    axes[1].set_ylim(0, 1.15); axes[1].set_xlabel("waiting-side minus served-side wait")
    axes[1].set_ylabel("P(switch | eligible)"); axes[1].set_title("Switch rate vs congestion imbalance\n(fixed elapsed = 10-15 s)")
    fig.suptitle(f"Congestion-driven or timer-driven? {args.algo.upper()}")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95)); footer(fig, args)
    out = default_out(args, "switching_behavior.png"); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"\nsaved: {out}")

def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 0.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
if __name__ == "__main__":
    main()