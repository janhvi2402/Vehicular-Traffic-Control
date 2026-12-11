"""
twotimescale/config.py
======================
Hyperparameters of the rollout-based two-timescale ACTOR-CRITIC (AC), CRITIC-ACTOR (CA) and graph CRITIC-ACTOR
(GNN-CA) agents. Everything that is not part of the learning rule is copied from ppo/config.py, so the only
differences from PPO are the ones the algorithms themselves define:

                       PPO (ppo/)            AC (algo="ac")               CA (algo="ca")             GNN-CA (algo="gnn_ca")
  objective            discounted, g=0.99    discounted, g=0.99           AVERAGE reward (no g)      average reward
  networks             one shared trunk      separate actor / critic      separate actor / critic    separate graph actor / critic
  step sizes           constant 3e-4         critic FAST, actor SLOW      actor + L FAST, critic SLOW   as CA
  advantage            GAE(0.95)             GAE(0.95)                    differential GAE(0.95):    as CA
                                                                          delta = r - L + V(s') - V(s)
  actor update         clipped surrogate     clipped surrogate            clipped surrogate          clipped surrogate
  same as PPO: 11 features, hidden (128,128) tanh, masking, reward clip 50, horizon 720 = 1 episode,
  500 updates = 360,000 env steps, 4 epochs x minibatch 64 rows, adv. normalisation over eligible rows,
  entropy 0.01, grad-norm clip 0.5, value-loss scaling by the return std, greedy evaluation.

Two timescales (Bhatnagar-Borkar-Guin Sec. V; Panda-Bhatnagar Sec. 4): lr_k = lr0 / (floor(k / decay_every) + 1)^exponent,
k = update index, the SMALLER exponent on the FASTER recursion. AC: critic 0.55, actor 0.75. CA: actor 0.55, critic 0.75,
and the average-reward estimate L uses the actor's (fast) schedule, as gamma_t = K alpha_t in Panda & Bhatnagar.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TwoTimescaleConfig:
    algo: str = "ac"                 # "ac" | "ca" | "gnn_ca"

    # ---- network (same as ppo/dqn) ----
    input_dim: int = 11
    hidden_sizes: tuple = (128, 128)
    n_actions: int = 2
    gnn_layers: int = 2              # only for gnn_ca: residual graph layers of gnn/network.py (same as gnn/config.py n_graph_layers)

    # ---- environment / budget (same as ppo) ----
    episode_seconds: int = 3600
    decision_interval: int = 5
    horizon: int = 720               # one rollout = one episode
    total_updates: int = 500         # 500 x 720 = 360,000 env steps = 500 episodes
    reward_clip: float = 50.0

    # ---- objective ----
    gamma: float = 0.99              # used by "ac" only; "ca"/"gnn_ca" are average reward
    gae_lambda: float = 0.95

    # ---- PPO-style actor update (same values as ppo) ----
    clip_epsilon: float = 0.2
    entropy_coeff: float = 0.01
    max_grad_norm: float = 0.5
    num_epochs: int = 4
    minibatch_size: int = 64         # rows; gnn_ca uses minibatch_size // n_junctions whole graphs (= 64 rows on 4x4)
    scale_value_loss: bool = True    # same as ppo: value loss divided by the rollout's return std (floor 1)

    # ---- two-timescale step sizes ----
    actor_lr0: float = 3e-4          # same base rate as ppo.learning_rate
    critic_lr0: float = 3e-4
    fast_exponent: float = 0.55
    slow_exponent: float = 0.75
    decay_every: int = 25            # updates per step-size level (20 levels over 500 updates)
    L_lr0: float = 1.0               # per-junction avg reward: L_i += L_lr0/(level+1)^actor_exp * (batch mean r_i - L_i)
    # exponents 0.55 / 0.75 satisfy Panda & Bhatnagar's conditions 0<nu<sigma<1, 2 sigma < 3 nu (1.5<1.65), 2 sigma - nu < 1 (0.95)

    # ---- bookkeeping ----
    seed: int = 0
    checkpoint_every: int = 25
    torch_threads: int = 1           # 1 thread per run so several seeds can run side by side on one CPU

    def exponents(self):
        """(actor_exponent, critic_exponent). Smaller exponent = faster recursion."""
        if self.algo == "ac":
            return self.slow_exponent, self.fast_exponent
        if self.algo in ("ca", "gnn_ca"):
            return self.fast_exponent, self.slow_exponent
        raise ValueError(f"unknown algo {self.algo!r}")

    @property
    def average_reward(self) -> bool:
        return self.algo in ("ca", "gnn_ca")


def step_size(update: int, lr0: float, exponent: float, decay_every: int) -> float:
    """lr0 / (floor((update-1) / decay_every) + 1)^exponent; update counts from 1."""
    return lr0 / ((max(update - 1, 0) // decay_every + 1) ** exponent)
