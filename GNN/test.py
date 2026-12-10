"""
gnn/test.py -- single-episode sanity check of a trained GNN-CA checkpoint (NOT the evaluation protocol).

    python -m gnn.test --checkpoint runs/gnn_seed0/actor_final.pt        (or press Play)
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from environment.eval_protocol import default_env_files, run_sanity_check  # noqa: E402
from gnn.config import GNNCAConfig  # noqa: E402
from gnn.evaluate import build_actor, gnn_policy_fn, DEFAULT_CHECKPOINT  # noqa: E402


def main():
    net, route = default_env_files("4x4")
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--net_file", default=net)
    p.add_argument("--route_file", default=route)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--gui", action="store_true")
    args, _ = p.parse_known_args()
    if not os.path.exists(args.checkpoint):
        sys.exit(f"ERROR: checkpoint not found: {args.checkpoint}")
    cfg = GNNCAConfig()
    actor = build_actor(cfg)
    actor.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    actor.eval()
    run_sanity_check(gnn_policy_fn(actor, "cpu", greedy=not args.stochastic), args, cfg.episode_seconds, cfg.decision_interval)


if __name__ == "__main__":
    main()
