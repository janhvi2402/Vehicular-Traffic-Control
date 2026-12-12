"""
scripts/ppo_failure_trace.py -- WHY does PPO seed 1 fail on the unseen 3x3 grid?   (diagnosis only, nothing is trained)

    python scripts/ppo_failure_trace.py                                  # ppo_seed1 vs ppo_seed0, 3x3, eval seed 1000
    python scripts/ppo_failure_trace.py --runs ppo_seed1 ppo_seed0 ppo_seed2 --network 3x3 --seed 1000

For each run, one GREEDY and one STOCHASTIC episode on the same SUMO seed. Prints
  - waiting time and queue length per 5-minute block   (when does congestion start, does it recover?)
  - per junction: share of green time given to the E-W main road, switch votes, forced switches, final queue
    (does the policy starve one direction at some junctions?)
and saves runs/aggregate/ppo_failure_trace_<network>.csv (per step) and .png (waiting time over the episode).
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.eligibility import eligibility_from_features  # noqa: E402
from environment.eval_protocol import default_env_files  # noqa: E402
from environment.grid_env import TrafficGridEnv, GridEnvConfig  # noqa: E402
from ppo.actor_critic import ActorCritic  # noqa: E402
from ppo.config import PPOConfig  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", default=["ppo_seed1", "ppo_seed0"])
p.add_argument("--network", choices=["4x4", "3x3"], default="3x3")
p.add_argument("--seed", type=int, default=1000)
p.add_argument("--episode_seconds", type=int, default=None, help="smoke tests only")
a = p.parse_args()
torch.set_num_threads(1)

cfg = PPOConfig()
net_file, route_file = default_env_files(a.network)
env = TrafficGridEnv(GridEnvConfig(net_file=net_file, route_file=route_file,
                                   episode_seconds=a.episode_seconds or cfg.episode_seconds,
                                   decision_interval=cfg.decision_interval))
N, dt = env.n_agents, cfg.decision_interval
BLOCK = max(1, 300 // dt)                                                       # 5 simulated minutes

per_step, curves = [], {}
for name in a.runs:
    ckpt = os.path.join(ROOT, "runs", name, "actor_critic_final.pt")
    if not os.path.exists(ckpt):
        print(f"{name}: no {ckpt}"); continue
    net = ActorCritic(cfg.input_dim, cfg.hidden_sizes, cfg.n_actions)
    net.load_state_dict(torch.load(ckpt, map_location="cpu")); net.eval()
    for mode in ["greedy", "stochastic"]:
        torch.manual_seed(0)
        obs, _ = env.reset(seed=a.seed)
        W, Q = [], []
        ew_green = np.zeros(N); green_steps = np.zeros(N); votes = np.zeros(N); forced = np.zeros(N)
        while True:
            f = obs["node_features"]
            x, el = torch.as_tensor(f, dtype=torch.float32), torch.as_tensor(eligibility_from_features(f))
            with torch.no_grad():
                act = (net.act_greedy(x, el) if mode == "greedy" else net.act(x, el)[0]).numpy()
            not_yellow = f[:, 9] < 0.5
            phase = np.rint(f[:, 8] * 3).astype(int)
            green_steps += not_yellow; ew_green += not_yellow & (phase == 0)   # phase 0 = E-W green (as in hold_probe.py)
            obs, _, te, tr, info = env.step(act.astype(np.int64))
            votes += np.asarray(info["executed_actions"])[:N]; forced += np.asarray(info["forced_switches"])[:N]
            W.append(info["total_waiting_time"]); Q.append(info["total_queue_length"])
            per_step.append({"run": name, "mode": mode, "step": len(W), "waiting_time": W[-1], "queue": Q[-1]})
            if te or tr:
                break
        final_q = obs["node_features"][:, 0:4].sum(1) * env.QUEUE_NORM          # clipped per approach: a lower bound
        curves[(name, mode)] = np.array(W)
        print(f"\n=== {name} {mode} on {a.network}, seed {a.seed}: mean wait {np.mean(W):.2f}, mean queue {np.mean(Q):.2f}")
        bl = [f"{np.mean(W[i:i + BLOCK]):7.1f}" for i in range(0, len(W), BLOCK)]
        print("wait per 5-min block:", " ".join(bl))
        print(f"{'junction':>9s}{'EW green share':>16s}{'switch votes':>14s}{'forced':>8s}{'final queue>=':>15s}")
        for j in range(N):
            share = ew_green[j] / max(green_steps[j], 1)
            print(f"{j:9d}{share:16.2f}{votes[j]:14.0f}{forced[j]:8.0f}{final_q[j]:15.0f}")
env.close()

os.makedirs(os.path.join(ROOT, "runs", "aggregate"), exist_ok=True)
base = os.path.join(ROOT, "runs", "aggregate", f"ppo_failure_trace_{a.network}")
if per_step:
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_step[0].keys())); w.writeheader(); w.writerows(per_step)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for (name, mode), W in curves.items():
        ax.plot(np.arange(1, len(W) + 1) * dt / 60, W, label=f"{name} ({mode})", ls="-" if mode == "greedy" else "--")
    ax.set_xlabel("simulated time (min)"); ax.set_ylabel("grid waiting time (veh*s)")
    ax.set_title(f"PPO on the {a.network} grid, SUMO seed {a.seed}"); ax.legend(); fig.tight_layout()
    fig.savefig(base + ".png", dpi=150); plt.close(fig)
    print(f"\nsaved {base}.csv and {base}.png")
print("EW green share near 0 or 1 at a junction = that junction starves one direction.")