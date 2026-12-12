"""
scripts/offset_control.py -- are GNN-CA's rare holds LEARNED, or would any few holds help?   (control experiment)

    python scripts/offset_control.py                                   # gnn_ca_seed0, eval seeds 1000-1002, 5 random repeats
    python scripts/offset_control.py --run gnn_ca_seed2 --eval_seeds 1003 1004 --repeats 5

Two GNN-CA seeds switch at almost every opportunity (~9 holds per episode over 16 junctions) yet beat the always-switch policy
(identical phase timing otherwise) by 11-14%. Hypothesis: each hold shifts that junction's timing by one decision step for the
rest of the episode, i.e. changes the offsets between neighbouring junctions.

For every evaluation seed this runs, greedily and on the SAME SUMO seed:
  gnn            the trained GNN-CA policy; records each hold (time step, junction)
  always_switch  switch at every opportunity (= fixed 10 s)
  random_k       always-switch plus the SAME NUMBER of holds as GNN-CA, at random junctions and random times  (--repeats times)
  replay         always-switch plus GNN-CA's holds at exactly its (time, junction) positions, played open-loop (sanity check:
                 should reproduce the gnn row, because GNN-CA switches everywhere else)

Reading the result:
  random_k ~ always_switch, gnn much better   -> the holds are learned and well placed (supports the GNN result)
  random_k ~ gnn                              -> any few holds help (an offset effect, not something GNN-CA learned)
Nothing is trained and no existing file is changed. Output: runs/aggregate/offset_control_<run>_<network>_seeds<...>.csv (one file per call, so parallel calls never clash)
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.eligibility import eligibility_from_features  # noqa: E402
from environment.eval_protocol import default_env_files  # noqa: E402
from environment.grid_env import TrafficGridEnv, GridEnvConfig  # noqa: E402
from twotimescale.evaluate import load_actor  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="gnn_ca_seed0")
p.add_argument("--network", choices=["4x4", "3x3"], default="4x4")
p.add_argument("--eval_seeds", type=int, nargs="+", default=[1000, 1001, 1002])
p.add_argument("--repeats", type=int, default=5)
p.add_argument("--no_replay", action="store_true", help="skip the replay sanity check (saves one episode per seed)")
p.add_argument("--episode_seconds", type=int, default=None, help="smoke tests only")
a = p.parse_args()
torch.set_num_threads(1)

run_dir = os.path.join(ROOT, "runs", a.run)
net, route = default_env_files(a.network)
cfg, actor = load_actor(run_dir, net)
env = TrafficGridEnv(GridEnvConfig(net_file=net, route_file=route,
                                   episode_seconds=a.episode_seconds or cfg.episode_seconds,
                                   decision_interval=cfg.decision_interval))
N = env.n_agents


def episode(seed, choose):
    """choose(t, obs, eligible) -> votes (1 = switch, 0 = hold). Returns metrics and the list of executed holds."""
    obs, _ = env.reset(seed=seed)
    t, W, Q, holds, switches = 0, [], [], [], 0
    while True:
        el = eligibility_from_features(obs["node_features"]).astype(bool)
        votes = np.asarray(choose(t, obs, el), dtype=np.int64)
        holds += [(t, int(j)) for j in np.where(el & (votes == 0))[0]]
        obs, _, te, tr, info = env.step(votes)
        switches += int(np.sum(info["executed_actions"]))
        W.append(info["total_waiting_time"]); Q.append(info["total_queue_length"])
        t += 1
        if te or tr:
            return {"mean_waiting_time": float(np.mean(W)), "mean_queue_length": float(np.mean(Q)),
                    "switches": switches, "holds": len(holds)}, holds, t


def gnn_choose(t, obs, el):
    with torch.no_grad():
        return actor.act_greedy(torch.as_tensor(obs["node_features"], dtype=torch.float32), torch.as_tensor(el)).numpy()


def always(t, obs, el):
    return np.ones(N, dtype=np.int64)


def scheduled(targets):
    """Always-switch, plus one hold per (target_step, junction): held at the first eligible decision at or after target_step."""
    pending = sorted(targets)

    def _choose(t, obs, el):
        v = np.ones(N, dtype=np.int64)
        keep = []
        for (ts, j) in pending:
            if ts <= t and el[j] and v[j] == 1:
                v[j] = 0
            else:
                keep.append((ts, j))
        pending[:] = keep
        return v
    return _choose


rows = []
out_csv = os.path.join(ROOT, "runs", "aggregate", f"offset_control_{a.run}_{a.network}_seeds{'-'.join(map(str, a.eval_seeds))}.csv")
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
print(f"{a.run} on {a.network}, eval seeds {a.eval_seeds}, {a.repeats} random repeats per seed", flush=True)
t0 = time.time()
for s in a.eval_seeds:
    m, holds, T = episode(s, gnn_choose)
    rows.append({"eval_seed": s, "variant": "gnn", "repeat": 0, **m})
    steps = np.array([h[0] for h in holds], dtype=int)
    quarters = [int(((steps >= q * T / 4) & (steps < (q + 1) * T / 4)).sum()) for q in range(4)]
    shown = steps.tolist() if len(steps) <= 30 else steps[:30].tolist() + ["..."]
    print(f"\nseed {s}: gnn wait {m['mean_waiting_time']:.2f}, {len(holds)} holds; per quarter of the episode {quarters}; "
          f"steps {shown} (of {T})", flush=True)
    m, _, _ = episode(s, always)
    rows.append({"eval_seed": s, "variant": "always_switch", "repeat": 0, **m})
    print(f"seed {s}: always_switch wait {m['mean_waiting_time']:.2f}", flush=True)
    if not a.no_replay:
        m, _, _ = episode(s, scheduled(list(holds)))
        rows.append({"eval_seed": s, "variant": "replay", "repeat": 0, **m})
        print(f"seed {s}: replay wait {m['mean_waiting_time']:.2f}  (should match gnn)", flush=True)
    k = len(holds)
    for r in range(a.repeats):
        rng = np.random.default_rng(10_000 * s + r)
        targets = list(zip(rng.integers(0, T, size=k).tolist(), rng.integers(0, N, size=k).tolist()))
        m, _, _ = episode(s, scheduled(targets))
        rows.append({"eval_seed": s, "variant": "random_k", "repeat": r, **m})
        print(f"seed {s}: random_k #{r} wait {m['mean_waiting_time']:.2f} ({m['holds']} holds executed)", flush=True)
    with open(out_csv, "w", newline="") as f:                                # rewrite after every seed: nothing lost if stopped
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
env.close()

print(f"\n=== summary ({a.run}, {a.network}; {time.time() - t0:.0f} s) ===")
print(f"{'eval_seed':>9s}{'always_sw':>11s}{'gnn':>9s}{'random_k mean':>15s}{'random_k min-max':>19s}{'gnn gain':>10s}{'random gain':>13s}")
for s in a.eval_seeds:
    g = lambda v: [x["mean_waiting_time"] for x in rows if x["eval_seed"] == s and x["variant"] == v]
    aw, gn, rk = g("always_switch")[0], g("gnn")[0], g("random_k")
    rk_txt = f"{np.mean(rk):15.2f}{min(rk):9.2f}-{max(rk):<9.2f}" if rk else f"{'-':>15s}{'-':>19s}"
    rg = f"{100 * (aw - np.mean(rk)) / aw:12.1f}%" if rk else f"{'-':>13s}"
    print(f"{s:9d}{aw:11.2f}{gn:9.2f}{rk_txt}{100 * (aw - gn) / aw:9.1f}%{rg}")
print(f"\nsaved {out_csv}")
print("gain = reduction in mean waiting time relative to always_switch on the same SUMO seed.")