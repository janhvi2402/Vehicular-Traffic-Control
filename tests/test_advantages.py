"""Unit tests for twotimescale/advantages.py.   python -m pytest tests/test_advantages.py -q"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from twotimescale.advantages import gae, masked_normalize  # noqa: E402


def _brute_discounted(r, v, last_v, gamma, lam):
    T = r.shape[0]
    vs = torch.cat([v, last_v.unsqueeze(0)])
    deltas = r + gamma * vs[1:] - vs[:-1]
    return torch.stack([sum((gamma * lam) ** k * deltas[t + k] for k in range(T - t)) for t in range(T)])


def test_discounted_matches_bruteforce():
    torch.manual_seed(0)
    r, v, lv = torch.randn(7, 3), torch.randn(7, 3), torch.randn(3)
    adv, tgt = gae(r, v, lv, torch.zeros(7), lam=0.9, gamma=0.97)
    assert torch.allclose(adv, _brute_discounted(r, v, lv, 0.97, 0.9), atol=1e-5)
    assert torch.allclose(tgt, adv + v)


def test_lambda0_is_one_step_td():
    torch.manual_seed(1)
    r, v, lv = torch.randn(5, 2), torch.randn(5, 2), torch.randn(2)
    adv, _ = gae(r, v, lv, torch.zeros(5), lam=0.0, gamma=0.99)
    nxt = torch.cat([v[1:], lv.unsqueeze(0)])
    assert torch.allclose(adv, r + 0.99 * nxt - v, atol=1e-6)


def test_average_reward_is_differential():
    torch.manual_seed(2)
    r, v, lv = torch.randn(6, 4), torch.randn(6, 4), torch.randn(4)
    L = 0.3
    adv, _ = gae(r, v, lv, torch.zeros(6), lam=1.0, avg_reward=L)
    # lam = 1, no discount: A_t = sum_{k>=t} (r_k - L) + V(s_T) - V(s_t)
    expect = torch.flip(torch.cumsum(torch.flip(r - L, [0]), 0), [0]) + lv - v
    assert torch.allclose(adv, expect, atol=1e-5)


def test_constant_reward_offset_cancels_in_average_reward():
    torch.manual_seed(3)
    r, v, lv = torch.randn(6, 4), torch.randn(6, 4), torch.randn(4)
    a1, _ = gae(r, v, lv, torch.zeros(6), lam=0.95, avg_reward=0.2)
    a2, _ = gae(r + 5.0, v, lv, torch.zeros(6), lam=0.95, avg_reward=5.2)
    assert torch.allclose(a1, a2, atol=1e-5)


def test_termination_cuts_bootstrap():
    r, v, lv = torch.ones(3, 1), torch.zeros(3, 1), torch.full((1,), 100.0)
    term = torch.tensor([0.0, 0.0, 1.0])
    adv, _ = gae(r, v, lv, term, lam=1.0, gamma=1.0)
    assert torch.allclose(adv[:, 0], torch.tensor([3.0, 2.0, 1.0]))


def test_masked_normalize_ignores_ineligible_rows():
    adv = torch.tensor([[1.0, 100.0], [3.0, -100.0]])
    mask = torch.tensor([[True, False], [True, False]])
    out = masked_normalize(adv, mask)
    assert out[0, 1] == 0 and out[1, 1] == 0
    assert torch.isclose(out[mask].mean(), torch.tensor(0.0), atol=1e-6)
