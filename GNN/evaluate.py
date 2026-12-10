"""
gnn/evaluate.py
===============
Full evaluation of a trained GNN-CA actor (greedy = argmax of the masked logits, like PPO / AC / CA), against exactly the baselines and
protocol of the other algorithms (environment/eval_protocol.py).

    python -m gnn.evaluate --checkpoint runs/gnn_seed0/actor_final.pt --episodes 10 --out runs/gnn_seed0/eval_4x4
    python -m gnn.evaluate --checkpoint runs/gnn_seed0/actor_final.pt --net_file sumo_3x3_network/grid3x3.net.xml \\
        --route_file sumo_3x3_network/routes3x3.rou.xml --episodes 10 --out runs/gnn_seed0/eval_3x3
scripts/run_eval.py calls this module (EVAL_ALGOS=gnn). The 3x3 run needs no retraining: the graph weights do not depend on the number of
junctions, and run_standard_evaluation hands the 3x3 adjacency to the policy through policy_fn.set_graph.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from environment.eligibility import eligibility_from_features  # noqa: E402
from environment.eval_protocol import add_standard_args, run_standard_evaluation  # noqa: E402
from gnn.config import GNNCAConfig  # noqa: E402
from gnn.network import GraphActor  # noqa: E402

DEFAULT_SEED = 0
DEFAULT_CHECKPOINT = os.path.join(PROJECT_ROOT, "runs", f"gnn_seed{DEFAULT_SEED}", "actor_final.pt")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "runs", f"gnn_seed{DEFAULT_SEED}", "eval_4x4")


def build_actor(cfg, device="cpu"):
    return GraphActor(cfg.input_dim, cfg.hidden_sizes[0], cfg.n_graph_layers, cfg.n_actions, cfg.logit_cap).to(device)


def gnn_policy_fn(actor, device="cpu", greedy=True):
    def _policy(obs):
        x = torch.as_tensor(obs["node_features"], dtype=torch.float32, device=device)
        el = torch.as_tensor(eligibility_from_features(obs["node_features"]), device=device)
        if greedy:
            return actor.act_greedy(x, el).cpu().numpy()
        with torch.no_grad():
            return actor.act(x, el)[0].cpu().numpy()
    _policy.set_graph = lambda edge_index, n_agents: actor.set_graph(edge_index, n_agents)   # called once by the evaluation harness
    return _policy


def main():
    parser = add_standard_args(argparse.ArgumentParser(), DEFAULT_CHECKPOINT, DEFAULT_OUT)
    args, _ = parser.parse_known_args()
    if not os.path.exists(args.checkpoint):
        sys.exit(f"ERROR: checkpoint not found: {args.checkpoint}")
    cfg = GNNCAConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor = build_actor(cfg, device)
    actor.load_state_dict(torch.load(args.checkpoint, map_location=device))
    actor.eval()
    run_standard_evaluation(gnn_policy_fn(actor, device, greedy=not args.stochastic), algo_key="gnn", algo_label="GNN-CA",
                            args=args, episode_seconds=cfg.episode_seconds, decision_interval=cfg.decision_interval)


if __name__ == "__main__":
    main()
