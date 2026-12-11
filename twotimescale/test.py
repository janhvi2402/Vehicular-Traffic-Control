"""
twotimescale/test.py -- single-episode sanity check of a trained AC / CA / GNN-CA run (not the evaluation protocol).
Prints the shared eval_common.run_episode metrics plus the greedy switch rate over eligible decisions.

    python -m twotimescale.test --run runs/ca_seed0
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from environment.eligibility import eligibility_from_features  # noqa: E402
from environment.eval_protocol import default_env_files, run_sanity_check  # noqa: E402
from twotimescale.evaluate import load_actor, policy_fn  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=os.path.join(PROJECT_ROOT, "runs", "ca_seed0"))
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--network", choices=["4x4", "3x3"], default="4x4")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--gui", action="store_true")
    args, _ = p.parse_known_args()
    args.net_file, args.route_file = default_env_files(args.network)
    torch.set_num_threads(1)
    cfg, actor = load_actor(args.run, args.net_file, args.checkpoint)
    base = policy_fn(actor, greedy=not args.stochastic)
    counts = {"elig": 0, "switch": 0}

    def counting(obs):
        a = base(obs)
        el = eligibility_from_features(obs["node_features"])
        counts["elig"] += int(el.sum()); counts["switch"] += int(a[el].sum())
        return a

    run_sanity_check(counting, args, cfg.episode_seconds, cfg.decision_interval)
    print(f"{'greedy switch rate (eligible)':>26s}: {counts['switch'] / max(counts['elig'], 1):.3f}   "
          f"(1.000 = always-switch collapse)")


if __name__ == "__main__":
    main()
