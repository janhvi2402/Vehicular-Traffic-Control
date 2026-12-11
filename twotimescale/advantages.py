"""
twotimescale/advantages.py -- advantage estimators for the rollout-based (PPO-style) AC, CA and GNN-CA agents.

All tensors are (T, N): T decision steps of one rollout (one episode = 720), N junctions.

discounted GAE (AC, gamma < 1):
    delta_t = r_t + gamma * V(s_{t+1}) * (1 - term_t) - V(s_t)
    A_t     = delta_t + gamma * lam * (1 - term_t) * A_{t+1}
average-reward (differential) GAE (CA, Panda & Bhatnagar AAAI-25, no discount):
    delta_t = r_t - L + V(s_{t+1}) * (1 - term_t) - V(s_t)          (the TD error of their Algorithm 1)
    A_t     = delta_t + lam * (1 - term_t) * A_{t+1}
lam = 1 gives the Monte-Carlo / n-step return, lam = 0 the one-step TD error of the online algorithms.

`last_value` is V(s_T), the state after the last action. The 3600 s time limit is a truncation, NOT a
termination, so it is bootstrapped through (term_t = 0), exactly as DQN and PPO do.
Returns (advantages, critic_targets) with critic_targets = advantages + values.
"""
from __future__ import annotations

import torch


def gae(rewards: torch.Tensor, values: torch.Tensor, last_value: torch.Tensor, terminated: torch.Tensor,
        lam: float, gamma: float | None = None, avg_reward: float | torch.Tensor | None = None):
    if (gamma is None) == (avg_reward is None):
        raise ValueError("give exactly one of gamma (discounted) or avg_reward (average reward)")
    T = rewards.shape[0]
    disc = 1.0 if gamma is None else gamma
    r = rewards if avg_reward is None else rewards - avg_reward
    nonterm = 1.0 - terminated.to(rewards.dtype)
    adv = torch.zeros_like(rewards)
    next_adv = torch.zeros_like(last_value)
    next_v = last_value
    for t in range(T - 1, -1, -1):
        delta = r[t] + disc * next_v * nonterm[t] - values[t]
        next_adv = delta + disc * lam * nonterm[t] * next_adv
        adv[t] = next_adv
        next_v = values[t]
    return adv, adv + values


def masked_normalize(adv: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalise advantages to mean 0 / std 1 using ONLY the rows where mask is True (eligible junctions).
    Ineligible rows can only hold, carry no policy gradient, and would otherwise dominate the statistics
    (about two thirds of all rows under a switch-heavy policy). They are returned as 0."""
    m = mask.bool()
    if m.sum() < 2:
        return torch.zeros_like(adv)
    sel = adv[m]
    out = (adv - sel.mean()) / (sel.std() + eps)
    return torch.where(m, out, torch.zeros_like(out))
