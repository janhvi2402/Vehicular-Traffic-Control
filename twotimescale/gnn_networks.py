"""
twotimescale/gnn_networks.py
Adapters so the rollout-based GNN-CA uses YOUR graph networks from gnn/network.py unchanged (residual GCN,
A_hat = D^-1/2 (A+I) D^-1/2, encoder width hidden_sizes[0] = 128, 2 graph layers, linear head).

Two things the batch trainer needs that gnn/network.py does not provide, added here without editing that file:
  * batched input (T, N, 11): gnn/network.py checks x.shape[0] == N, which only allows one time step; the graph
    product A_hat @ h already broadcasts over leading dimensions, so only the check moves to x.shape[-2];
  * dist(x, eligible), the interface the trainer and evaluate.py use for every actor.
Logit cap: None, like the MLP actors of AC/CA in this package and like PPO. The cap was added to the ONLINE agents
to stop the collapse; the clipped batch update bounds each policy change instead, and a cap would put a floor on
the policy entropy (the pinned 0.0303 seen in the pilots).
"""
from __future__ import annotations

import torch
from torch.distributions import Categorical

from gnn.network import GraphActor as _GraphActor, GraphCritic as _GraphCritic, normalized_adjacency  # noqa: F401
from ppo.actor_critic import mask_switch_logits


def _batched_features(net, x):
    if net.A_hat is None:
        raise RuntimeError("graph not set: call set_graph(edge_index, n_nodes) first")
    if x.shape[-2] != net.A_hat.shape[0]:
        raise ValueError(f"got {x.shape[-2]} node rows but the graph has {net.A_hat.shape[0]} nodes")
    return net.body(x, net.A_hat)


class GraphActor(_GraphActor):
    is_graph = True

    def __init__(self, input_dim, hidden_sizes, n_actions, edge_index, n_nodes, n_layers=2):
        super().__init__(input_dim, hidden_sizes[0], n_layers, n_actions, logit_cap=None)
        self.set_graph(edge_index, n_nodes)

    def _features(self, x):
        return _batched_features(self, x)

    def dist(self, x, eligible):
        return Categorical(logits=mask_switch_logits(self.forward(x), eligible))


class GraphCritic(_GraphCritic):
    is_graph = True

    def __init__(self, input_dim, hidden_sizes, edge_index, n_nodes, n_layers=2):
        super().__init__(input_dim, hidden_sizes[0], n_layers)
        self.set_graph(edge_index, n_nodes)

    def _features(self, x):
        return _batched_features(self, x)
