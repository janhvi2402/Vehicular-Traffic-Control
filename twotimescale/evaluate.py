"""
twotimescale/evaluate.py -- full evaluation of a trained AC / CA / GNN-CA actor with EXACTLY the protocol of
ppo/evaluate.py and dqn/evaluate.py (environment/eval_protocol.py: seeds 1000.., same baselines, greedy actions).

    python -m twotimescale.evaluate --run runs/ca_seed0                                    -> runs/ca_seed0/eval_4x4
    python -m twotimescale.evaluate --run runs/ca_seed0 --network 3x3                      -> runs/ca_seed0/eval_3x3
    python -m twotimescale.evaluate --run runs/ca_seed0 --route_file sumo_4x4_network/routes_x2.0.rou.xml --out runs/ca_seed0/eval_4x4_x2
The algorithm and architecture are read from <run>/config.json, so the same command works for all three.
For the 3x3 network the GNN is rebuilt on the 3x3 junction graph (its weights do not depend on the graph size).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from environment.eligibility import eligibility_from_features  # noqa: E402
from environment.eval_protocol import add_standard_args, run_standard_evaluation, default_env_files  # noqa: E402
from environment.grid_env import TrafficGridEnv, GridEnvConfig  # noqa: E402
from twotimescale.config import TwoTimescaleConfig  # noqa: E402
from twotimescale.networks import build_networks  # noqa: E402

LABELS = {"ac": "AC", "ca": "CA", "gnn_ca": "GNN-CA"}


def load_actor(run_dir, net_file, checkpoint=None):
    with open(os.path.join(run_dir, "config.json")) as f:
        d = json.load(f)
    d["hidden_sizes"] = tuple(d["hidden_sizes"])
    cfg = TwoTimescaleConfig(**d)
    env = TrafficGridEnv(GridEnvConfig(net_file=net_file, route_file=net_file))   # constructor only reads the net
    actor, _ = build_networks(cfg, env.edge_index, env.n_agents)
    actor.load_state_dict(torch.load(checkpoint or os.path.join(run_dir, "actor_final.pt"), map_location="cpu"))
    actor.eval()
    return cfg, actor


def policy_fn(actor, greedy=True):
    def _policy(obs):
        x = torch.as_tensor(obs["node_features"], dtype=torch.float32)
        el = torch.as_tensor(eligibility_from_features(obs["node_features"]))
        with torch.no_grad():
            if greedy:
                return actor.act_greedy(x, el).numpy()
            return actor.dist(x, el).sample().numpy()
    return _policy


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--run", default=os.path.join(PROJECT_ROOT, "runs", "ca_seed0"))
    pre.add_argument("--network", choices=["4x4", "3x3"], default="4x4")
    a0, _ = pre.parse_known_args()
    parser = argparse.ArgumentParser(parents=[pre])
    add_standard_args(parser, os.path.join(a0.run, "actor_final.pt"), os.path.join(a0.run, f"eval_{a0.network}"),
                      network=a0.network)
    args, _ = parser.parse_known_args()
    if not os.path.exists(args.checkpoint):
        sys.exit(f"ERROR: checkpoint not found: {args.checkpoint}")
    torch.set_num_threads(1)
    cfg, actor = load_actor(args.run, args.net_file, args.checkpoint)
    run_standard_evaluation(policy_fn(actor, greedy=not args.stochastic), algo_key=cfg.algo, algo_label=LABELS[cfg.algo],
                            args=args, episode_seconds=cfg.episode_seconds, decision_interval=cfg.decision_interval)


if __name__ == "__main__":
    main()
