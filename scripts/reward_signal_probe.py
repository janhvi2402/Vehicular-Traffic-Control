"""
scripts/reward_signal_probe.py -- Play button, no arguments, about 5-10 min. Touches no model and no file.
Question: does the CURRENT reward (GridEnvConfig defaults) rank a good policy above a trivial one by enough to be learnable?
Runs Always-switch (trivial) and Max-pressure (strong) on the 4x4 grid for a few evaluation seeds and prints the raw per-junction,
per-step reward (before the trainers' clipping) for each.
Reading it: gap = mean(Max-pressure) - mean(Always-switch).
  gap / within-episode std   tiny (say < 0.1)  -> the reward barely separates the two policies, so learning is mostly noise;
  gap / across-seed std      < 1               -> the demand randomness of an episode is larger than the policy effect.
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.grid_env import TrafficGridEnv, GridEnvConfig
from environment.eval_common import always_switch_policy_fn, max_pressure_policy_fn

SEEDS = [1000, 1001, 1002, 1003]


def find(folder, names):
    for n in names:
        p = os.path.join(ROOT, folder, n)
        if os.path.exists(p): return p
    sys.exit(f"none of {names} found in {folder}/")


net = find("sumo_4x4_network", ["grid4x4.net.xml", "grid4x4_net.xml"])
route = find("sumo_4x4_network", ["routes.rou.xml", "routes_rou.xml"])
env = TrafficGridEnv(GridEnvConfig(net_file=net, route_file=route)); c = env.cfg
print("reward_mode:", getattr(c, "reward_mode", "?"), "| alpha:", getattr(c, "reward_alpha", "?"),
      "| lambda_s:", getattr(c, "lambda_s", "?"), "| lambda_w:", getattr(c, "lambda_w", "?"))


def make_max_pressure():
    try: return max_pressure_policy_fn()
    except TypeError: return max_pressure_policy_fn(margin=0.0)


def episode(policy, seed):
    obs, _ = env.reset(seed=seed); rows = []
    while True:
        obs, r, te, tr, info = env.step(policy(obs))
        rows.append(info["agent_rewards"].copy())
        if te or tr: break
    return np.array(rows)                                   # steps x junctions


res = {}
for name, make in (("always_switch", lambda: always_switch_policy_fn(env.n_agents)), ("max_pressure", make_max_pressure)):
    eps = [episode(make(), s) for s in SEEDS]
    res[name] = dict(ep_means=np.array([e.mean() for e in eps]), within_std=float(np.mean([e.std() for e in eps])))
    print(f"{name:14s} mean reward/junction/step: " + ", ".join(f"{m:.3f}" for m in res[name]["ep_means"])
          + f"   (average {res[name]['ep_means'].mean():.3f}; within-episode std {res[name]['within_std']:.3f})")
env.close()

a, m = res["always_switch"], res["max_pressure"]
gap = m["ep_means"].mean() - a["ep_means"].mean()
across = float(np.std(np.concatenate([a["ep_means"] - a["ep_means"].mean(), m["ep_means"] - m["ep_means"].mean()]), ddof=1))
print(f"\ngap (max_pressure - always_switch) = {gap:+.3f} per junction per step   "
      f"({100 * gap / abs(a['ep_means'].mean()):+.1f}% of always-switch's reward magnitude)")
print(f"gap / within-episode std = {gap / m['within_std']:.3f}   |   gap / across-seed std = {gap / max(across, 1e-9):.2f}")