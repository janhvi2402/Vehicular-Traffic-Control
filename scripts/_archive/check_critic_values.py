"""
scripts/check_critic_values.py -- Play button, no arguments, about 1-2 min. Touches no file.
Is the trained AC critic's value function sensible?  The AC policy IS always-switch, so the true value of every state is about
    (mean reward per step) / (1 - gamma)   (about -1.36 / 0.01 = -136 under the current reward).
This runs one always-switch episode, compares the critic's V(s) with that value and with the empirical discounted return G_t, and prints:
  mean V vs expected value   -> is the SCALE right?      (V near 0 when the target is -136 means the critic never got there)
  correlation of V with G_t  -> does V track which states are better or worse than others?
Edit SEED to check another run (runs/ac_seed<SEED>/critic_final.pt).
"""
import os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.grid_env import TrafficGridEnv, GridEnvConfig
from environment.eval_common import always_switch_policy_fn
from ac.config import ACConfig
from ac.network import CriticNetwork

SEED, EVAL_SEED, GAMMA, CLIP = 0, 1000, 0.99, 50.0


def find(folder, names):
    for n in names:
        p = os.path.join(ROOT, folder, n)
        if os.path.exists(p): return p
    sys.exit(f"none of {names} found in {folder}/")


cfg = ACConfig()
critic = CriticNetwork(cfg.input_dim, cfg.hidden_sizes)
path = os.path.join(ROOT, "runs", f"ac_seed{SEED}", "critic_final.pt")
sd = torch.load(path, map_location="cpu")
if isinstance(sd, dict) and "state_dict" in sd: sd = sd["state_dict"]
critic.load_state_dict(sd); critic.eval()

env = TrafficGridEnv(GridEnvConfig(net_file=find("sumo_4x4_network", ["grid4x4.net.xml", "grid4x4_net.xml"]),
                                   route_file=find("sumo_4x4_network", ["routes.rou.xml", "routes_rou.xml"]),
                                   episode_seconds=cfg.episode_seconds, decision_interval=cfg.decision_interval))
policy = always_switch_policy_fn(env.n_agents)
obs, _ = env.reset(seed=EVAL_SEED)
F, R = [], []
while True:
    F.append(obs["node_features"].copy())
    obs, r, te, tr, info = env.step(policy(obs))
    R.append(np.clip(info["agent_rewards"], -CLIP, CLIP))
    if te or tr: break
env.close()
F, R = np.array(F), np.array(R)                            # steps x junctions x 11, steps x junctions
T = len(R)
G = np.zeros_like(R); run = np.zeros(R.shape[1])
for t in range(T - 1, -1, -1):
    run = R[t] + GAMMA * run; G[t] = run
with torch.no_grad():
    V = critic(torch.as_tensor(F, dtype=torch.float32)).numpy()   # steps x junctions

expected = R.mean() / (1 - GAMMA)
early = slice(0, max(T - 300, 1))                         # steps with a long enough horizon left for G to be comparable
corr = float(np.corrcoef(V[early].ravel(), G[early].ravel())[0, 1]) if V[early].std() > 0 else float("nan")
print(f"checkpoint: {path}")
print(f"mean reward per junction per step      : {R.mean():.3f}")
print(f"expected value  r_mean / (1 - gamma)   : {expected:.1f}")
print(f"critic V(s): mean {V.mean():.1f}, std {V.std():.2f}, min {V.min():.1f}, max {V.max():.1f}")
print(f"empirical discounted return G (early steps): mean {G[early].mean():.1f}, std {G[early].std():.2f}")
print(f"correlation of V with G over junction-steps: {corr:.3f}")
print(f"mean V / expected value = {V.mean() / expected:.2f}   (about 1 = right scale; near 0 = critic never reached the target)")