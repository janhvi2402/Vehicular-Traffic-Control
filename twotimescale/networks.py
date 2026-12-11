"""
twotimescale/networks.py
Separate actor and critic MLPs (two timescales need independent parameters and optimisers). Same architecture as
ppo.ActorCritic's trunk (11 -> 128 -> 128, tanh) but NOT shared. Both work on (..., N, 11) or (..., 11) inputs and
apply the same weights to every junction. Masking uses ppo.actor_critic.mask_switch_logits (single definition).
No logit cap: PPO has none, and the clipped update already bounds each policy change.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical

from ppo.actor_critic import mask_switch_logits


def mlp(input_dim, hidden_sizes, output_dim):
    layers, prev = [], input_dim
    for h in hidden_sizes:
        layers += [nn.Linear(prev, h), nn.Tanh()]
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


class MLPActor(nn.Module):
    is_graph = False

    def __init__(self, input_dim, hidden_sizes, n_actions):
        super().__init__()
        self.net = mlp(input_dim, hidden_sizes, n_actions)

    def forward(self, x):
        return self.net(x)

    def dist(self, x, eligible):
        return Categorical(logits=mask_switch_logits(self.forward(x), eligible))

    @torch.no_grad()
    def act_greedy(self, x, eligible):
        return mask_switch_logits(self.forward(x), eligible).argmax(dim=-1)


class MLPCritic(nn.Module):
    is_graph = False

    def __init__(self, input_dim, hidden_sizes):
        super().__init__()
        self.net = mlp(input_dim, hidden_sizes, 1)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_networks(cfg, edge_index=None, n_nodes=None):
    """Returns (actor, critic). gnn_ca needs the junction graph (env.edge_index, env.n_agents)."""
    if cfg.algo in ("ac", "ca"):
        return MLPActor(cfg.input_dim, cfg.hidden_sizes, cfg.n_actions), MLPCritic(cfg.input_dim, cfg.hidden_sizes)
    if cfg.algo == "gnn_ca":
        from twotimescale.gnn_networks import GraphActor, GraphCritic
        if edge_index is None:
            raise ValueError("gnn_ca needs edge_index")
        return (GraphActor(cfg.input_dim, cfg.hidden_sizes, cfg.n_actions, edge_index, n_nodes, cfg.gnn_layers),
                GraphCritic(cfg.input_dim, cfg.hidden_sizes, edge_index, n_nodes, cfg.gnn_layers))
    raise ValueError(cfg.algo)
