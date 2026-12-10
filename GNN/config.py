"""
gnn/config.py
=============
Hyperparameters of the GRAPH critic-actor (GNN-CA): the average-reward two-timescale critic-actor of Panda & Bhatnagar (AAAI-25,
Algorithm 1) with graph-convolutional function approximators for the actor and the critic.

It INHERITS every field of ca/config.py (step sizes, exponents nu / sigma, entropy bonus, reward clip, budget, seed), so the only
difference from the plain CA is the function approximator. Change a CA setting in ca/config.py and GNN-CA follows automatically.

Added fields
  n_graph_layers : number of graph-convolution layers (each aggregates one more hop of neighbouring junctions). 2 covers a
                   2-hop neighbourhood; more layers over-smooth on a 4x4 grid (Salmalge & Bhatnagar, Sec. 4).
  logit_cap      : the actor logits are bounded to [-C, C] by C*tanh(logit/C) (the projection of the policy parameters used in the
                   actor recursions of Konda-Borkar / Bhatnagar-Borkar-Guin). P(any action) can then never reach 0, so the policy
                   cannot freeze on "always switch". None = unbounded. Keep it equal to the value used for ac/ and ca/.
The hidden width is hidden_sizes[0] of CAConfig (128, the same as every other algorithm).
"""
from dataclasses import dataclass
from typing import Optional

from ca.config import CAConfig


@dataclass
class GNNCAConfig(CAConfig):
    n_graph_layers: int = 2
    logit_cap: Optional[float] = 2.0
