"""
scripts/check_switch_rate.py -- independent check, does NOT use any evaluation csv/summary.
For every trained model it runs ONE greedy episode (4x4, SUMO seed 1000) and prints how often the policy votes "switch"
at the moments when a switch is allowed. Always-switch = 100%. A model that really is always-switch prints 100.0%.
Run from the project root in the environment that has SUMO:   python scripts/check_switch_rate.py
"""
import argparse, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from diagnostics.diag_common import DEFAULT_NET, DEFAULT_ROUTE, load_policy, make_env, run_logged_episode

CKPT = {"dqn": "qnet_final.pt", "ppo": "actor_critic_final.pt", "ac": "actor_final.pt", "ca": "actor_final.pt", "gnn_ca": "actor_final.pt"}
args = argparse.Namespace(net_file=DEFAULT_NET, route_file=DEFAULT_ROUTE)
print(f"{'run':12s}{'eligible decisions':>20s}{'votes switch':>14s}")
for algo in ("dqn", "ppo", "ac", "ca", "gnn_ca"):
    for seed in (0, 1, 2):
        ck = os.path.join(ROOT, "runs", f"{algo}_seed{seed}", CKPT[algo])
        if not os.path.exists(ck):
            print(f"{algo}_seed{seed:<5d}  checkpoint missing"); continue
        policy, cfg = load_policy(algo, ck)
        env = make_env(args, cfg)
        log = run_logged_episode(env, policy, 1000)
        env.close()
        elig = log["mask"] > 0.5
        print(f"{algo}_seed{seed:<5d}{int(elig.sum()):>20d}{100 * log['actions'][elig].mean():>13.1f}%", flush=True)