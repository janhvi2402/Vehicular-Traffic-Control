"""
gnn/network.py
==============
Graph-convolutional actor and critic for the 4x4 / 3x3 junction grids.

The graph: nodes = signalised junctions, edges = two junctions joined by a direct road (env.edge_index, built from the .net.xml).
One layer is the GCN propagation rule of Kipf & Welling used in Salmalge & Bhatnagar (Sec. 3.1):   H' = tanh( A_hat H W ),
A_hat = D^-1/2 (A + I) D^-1/2 (self-loops added). Layers are residual, h <- h + tanh(A_hat h W): a junction keeps its OWN encoding and
ADDS what its neighbours tell it. Without this, deeper plain GCNs over-smooth on small graphs (Sec. 4 of that chapter: GCAC could not learn
the 2x2 grid), and every node would end up with nearly the same features.

All weights are shared by all junctions and do not depend on the number of nodes, so a network trained on the 4x4 grid can be run on
the 3x3 grid just by calling set_graph() with the 3x3 adjacency (a true unseen-topology test).

The actor is MASKED exactly like ac/network.py: if a junction may not switch (yellow, or green < min_green) the switch logit is set to
-1e9 with the SAME function PPO uses, so the executed action is the sampled action, its log-prob is 0 and its entropy is 0.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from ppo.actor_critic import mask_switch_logits


def normalized_adjacency(edge_index, n_nodes: int) -> np.ndarray:
    """A_hat = D^-1/2 (A + I) D^-1/2 for an (2, E) edge_index (either direction is enough: it is symmetrised)."""
    A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    ei = np.asarray(edge_index, dtype=np.int64).reshape(2, -1)
    if ei.shape[1]:
        A[ei[0], ei[1]] = 1.0
        A[ei[1], ei[0]] = 1.0
    A = (A > 0).astype(np.float32)
    np.fill_diagonal(A, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(A.sum(axis=1))
    return (A * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]


class GraphBody(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_layers: int):
        super().__init__()
        self.enc = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.enc(x))
        for conv in self.convs:
            h = h + torch.tanh(A_hat @ conv(h))        # residual graph convolution
        return h


class _GraphNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_layers: int, out_dim: int):
        super().__init__()
        self.body = GraphBody(in_dim, hidden, n_layers)
        self.head = nn.Linear(hidden, out_dim)
        self.register_buffer("A_hat", None, persistent=False)      # set by set_graph(); not part of the saved weights

    def set_graph(self, edge_index, n_nodes: int):
        A = torch.as_tensor(normalized_adjacency(edge_index, n_nodes))
        self.A_hat = A.to(next(self.parameters()).device)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        if self.A_hat is None:
            raise RuntimeError("graph not set: call set_graph(env.edge_index, env.n_agents) first")
        if x.shape[0] != self.A_hat.shape[0]:
            raise ValueError(f"got {x.shape[0]} node rows but the graph has {self.A_hat.shape[0]} nodes")
        return self.body(x, self.A_hat)


class GraphActor(_GraphNet):
    def __init__(self, input_dim: int, hidden: int, n_layers: int, n_actions: int = 2, logit_cap=None):
        super().__init__(input_dim, hidden, n_layers, n_actions)
        self.logit_cap = logit_cap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.head(self._features(x))
        if self.logit_cap is not None:
            z = self.logit_cap * torch.tanh(z / self.logit_cap)     # bounded logits: P(any action) >= 1 / (1 + e^(2C))
        return z

    def masked_logits(self, x: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
        return mask_switch_logits(self.forward(x), eligible)

    def act(self, x: torch.Tensor, eligible: torch.Tensor):
        """Sample from the masked policy. Returns (action, log_prob, entropy); gradients flow through log_prob / entropy."""
        dist = Categorical(logits=self.masked_logits(x, eligible))
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    @torch.no_grad()
    def act_greedy(self, x: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
        return self.masked_logits(x, eligible).argmax(dim=-1)


class GraphCritic(_GraphNet):
    """State-value V(s_i) of every junction, from its own and its neighbours' observations."""

    def __init__(self, input_dim: int, hidden: int, n_layers: int):
        super().__init__(input_dim, hidden, n_layers, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self._features(x)).squeeze(-1)
