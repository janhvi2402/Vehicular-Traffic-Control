"""
scripts/compute_objective_J.py -- Play button, no arguments, takes seconds. Run after scripts/run_eval.py (and scripts/eval_fixed_time.py).
J = the objective all four algorithms are trained on, as a per-junction, per-decision-step COST (lower is better):
    J = alpha * q_bar + (1 - alpha) * w_bar / decision_interval + lambda_s * (phase changes per junction per step)
with q_bar = mean vehicles halted per junction, w_bar = mean SUMO waiting time per junction (s). This is minus the long-run average
reward of the default reward (reward_mode "queue_wait" in environment/grid_env.py), so it is what CA maximises directly, and
(1 - gamma) times the discounted return of DQN / PPO / AC up to the usual discounting. alpha, lambda_s, decision_interval are read
from GridEnvConfig so they cannot drift from the environment. Reads runs/<algo>_seed<N>/eval_<net>/summary.json and
runs/realistic_fixed_time.json. The table is printed once per network with Fixed-time 90 s and once with Fixed-time 60 s as reference.
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.grid_env import GridEnvConfig
_F = GridEnvConfig.__dataclass_fields__
ALPHA, LAMBDA_S, DT = _F["reward_alpha"].default, _F["lambda_s"].default, _F["decision_interval"].default
ALGOS, SEEDS = ["dqn", "ppo", "ac", "ca", "gnn_ca"], [0, 1, 2]
NETS = [("4x4", 16), ("3x3", 9)]
STEPS = 3600 // DT
BASE = [("random", "Random"), ("always_switch", "Always-switch (= Fixed 10 s)"), ("fixed_cycle", "Fixed 10 s (tuned)"), ("max_pressure", "Max-pressure")]


def terms(s, nj):
    q = s["mean_queue_length"]["mean"] / nj
    w = s["mean_waiting_time"]["mean"] / nj
    ch = (s["n_switch_votes"]["mean"] + s["n_forced_switches"]["mean"]) / nj           # phase changes per junction per episode
    qt, wt, sw = ALPHA * q, (1 - ALPHA) * w / DT, LAMBDA_S * ch / STEPS
    return q, ch, qt + wt, sw, qt + wt + sw


rep_path = os.path.join(ROOT, "runs", "realistic_fixed_time.json")
rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
print(f"objective J per junction per step: alpha={ALPHA}, lambda_s={LAMBDA_S}, decision_interval={DT}s (lower is better)")
for net, nj in NETS:
    runs = {}
    for a in ALGOS:
        for s in SEEDS:
            p = os.path.join(ROOT, "runs", f"{a}_seed{s}", f"eval_{net}", "summary.json")
            if os.path.exists(p): runs.setdefault(a, []).append(json.load(open(p)))
    if not runs: print(f"[{net}] no summaries"); continue
    ref = next(iter(runs.values()))[0]
    rows = [(lab, [terms(ref[k], nj)]) for k, lab in BASE if k in ref]
    for label, s in rep.get(net, {}).items():
        rows.append((f"{label} (main {s['split_main_green']}/side {s['split_side_green']})", [terms(s, s.get("n_agents", nj))]))
    rows += [({"gnn_ca": "GNN-CA"}.get(a, a.upper()), [terms(r["algo"], nj) for r in v]) for a, v in runs.items()]
    for ref_name in ("Fixed-time 90 s", "Fixed-time 60 s"):
        ref_rows = [r for r in rows if r[0].startswith(ref_name)]
        if not ref_rows:
            print(f"\n[{net}] reference '{ref_name}' not found in runs/realistic_fixed_time.json -- run scripts/eval_fixed_time.py"); continue
        jf = ref_rows[0][1][0][4]
        print(f"\n=== {net}  reference row: {ref_name}  (per junction per step; algorithms: mean over seeds, sd over seeds)")
        print(f"{'policy':54s}{'queue':>8s}{'changes':>9s}{'congestion':>11s}{'switch':>8s}{'J':>8s}{'sd J':>7s}{'vs ref: J':>11s}")
        for lab, tl in rows:
            arr = np.array(tl); m = arr.mean(axis=0); sd = arr[:, 4].std(ddof=1) if len(arr) > 1 else 0.0
            print(f"{lab:54s}{m[0]:8.2f}{m[1]:9.1f}{m[2]:11.3f}{m[3]:8.3f}{m[4]:8.3f}{sd:7.3f}{100 * (jf - m[4]) / jf:10.1f}%")
print("\nqueue = mean halted vehicles per junction; changes = phase changes per junction per episode; congestion = alpha*q + (1-alpha)*w/dt; "
      "switch = lambda_s * changes per step; positive 'vs ref' = lower cost than the reference row.")