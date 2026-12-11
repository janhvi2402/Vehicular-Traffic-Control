"""
scripts/hold_probe.py -- are a policy's HOLD decisions traffic-dependent or random?   (~2 min per run, one episode each)

    python scripts/hold_probe.py                                  # gnn_ca seeds 0,1,2 and ca seed 0 for reference
    python scripts/hold_probe.py --runs gnn_ca_seed0 ac_seed1

For each run: one episode on evaluation seed 1000 with the policy SAMPLED (as in training). At every eligible decision it
records P(hold) from the actor and the queue imbalance  served - waiting  (vehicles on the green approaches minus the red
ones; positive = the current green still has more traffic, i.e. holding is the sensible choice). Prints:
  wait/step            mean grid waiting time of this sampled episode
  mean P(hold)         average probability of holding at eligible decisions
  share P(hold)>0.2    how often the policy seriously considers holding
  corr(P(hold), imb)   > 0  holds when the green side is busier (traffic-dependent, like max-pressure); ~ 0  random holds
  P(hold) | imb top/bottom 20%   P(hold) in the 20% of decisions with the most / least green-side traffic
Only AC / CA / GNN-CA runs trained by twotimescale/ are supported.
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.eligibility import eligibility_from_features  # noqa: E402
from environment.eval_protocol import default_env_files  # noqa: E402
from environment.grid_env import TrafficGridEnv, GridEnvConfig  # noqa: E402
from twotimescale.evaluate import load_actor  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", default=["gnn_ca_seed0", "gnn_ca_seed1", "gnn_ca_seed2", "ca_seed0"])
p.add_argument("--seed", type=int, default=1000)
a = p.parse_args()
torch.set_num_threads(1)
net, route = default_env_files("4x4")

print(f"{'run':14s}{'wait/step':>10s}{'switch':>8s}{'mean P(hold)':>13s}{'share>0.2':>10s}{'corr(P,imb)':>12s}"
      f"{'P|imb top20%':>13s}{'P|imb bot20%':>13s}")
for name in a.runs:
    run = os.path.join(ROOT, "runs", name)
    if not os.path.exists(os.path.join(run, "actor_final.pt")):
        print(f"{name:14s} no actor_final.pt"); continue
    cfg, actor = load_actor(run, net)
    env = TrafficGridEnv(GridEnvConfig(net_file=net, route_file=route, episode_seconds=cfg.episode_seconds,
                                       decision_interval=cfg.decision_interval))
    rng = torch.Generator().manual_seed(0)
    obs, _ = env.reset(seed=a.seed)
    P, IMB, ACT, W = [], [], [], []
    while True:
        f = obs["node_features"]
        el = eligibility_from_features(f)
        with torch.no_grad():
            probs = actor.dist(torch.as_tensor(f, dtype=torch.float32), torch.as_tensor(el)).probs
            act = torch.multinomial(probs, 1, generator=rng).squeeze(-1).numpy()
        q = f[:, 0:4] * env.QUEUE_NORM                              # N, E, S, W
        phase = np.rint(f[:, 8] * 3).astype(int)
        ew, ns = q[:, 1] + q[:, 3], q[:, 0] + q[:, 2]
        imb = np.where(phase == 0, ew - ns, ns - ew)                # served minus waiting
        P += list(probs[el, 0].numpy()); IMB += list(imb[el]); ACT += list(act[el])
        obs, _, te, tr, info = env.step(act.astype(np.int64))
        W.append(info["total_waiting_time"])
        if te or tr:
            break
    env.close()
    P, IMB, ACT = np.array(P), np.array(IMB), np.array(ACT)
    hi, lo = IMB >= np.percentile(IMB, 80), IMB <= np.percentile(IMB, 20)
    c = float(np.corrcoef(P, IMB)[0, 1]) if P.std() > 0 and IMB.std() > 0 else float("nan")
    print(f"{name:14s}{np.mean(W):10.1f}{ACT.mean():8.3f}{P.mean():13.3f}{(P > 0.2).mean():10.3f}{c:12.3f}"
          f"{P[hi].mean():13.3f}{P[lo].mean():13.3f}", flush=True)
print("\ncorr > 0 and P|top20% >> P|bot20%: holds happen when the green side is busier (traffic-dependent).  corr ~ 0: random holds.")