"""Unit tests for twotimescale/ (no SUMO needed).   python -m pytest tests/test_twotimescale.py -q"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from twotimescale.config import TwoTimescaleConfig, step_size  # noqa: E402
from twotimescale.networks import build_networks  # noqa: E402
from twotimescale.gnn_networks import normalized_adjacency  # noqa: E402
from twotimescale.trainer import ppo_epochs, Learner  # noqa: E402

GRID_EDGES = np.array([[0, 1, 1, 2, 0, 3, 3, 0], [1, 0, 2, 1, 3, 0, 0, 3]])   # small 4-node graph


def test_timescales():
    ac, ca = TwoTimescaleConfig(algo="ac"), TwoTimescaleConfig(algo="ca")
    a_ac, c_ac = ac.exponents()
    a_ca, c_ca = ca.exponents()
    assert c_ac < a_ac          # AC: critic faster
    assert a_ca < c_ca          # CA: actor faster
    assert not ac.average_reward and ca.average_reward and TwoTimescaleConfig(algo="gnn_ca").average_reward
    # ratio slow/fast step size must go to 0
    r1 = step_size(1, 1, 0.75, 25) / step_size(1, 1, 0.55, 25)
    r500 = step_size(500, 1, 0.75, 25) / step_size(500, 1, 0.55, 25)
    assert r1 == 1.0 and r500 < 0.6


def test_masking_forces_hold():
    for algo in ("ac", "ca", "gnn_ca"):
        cfg = TwoTimescaleConfig(algo=algo)
        actor, critic = build_networks(cfg, GRID_EDGES, 4)
        x = torch.randn(5, 4, 11)
        el = torch.zeros(5, 4, dtype=torch.bool)
        d = actor.dist(x, el)
        assert torch.all(d.sample() == 0) and torch.allclose(d.log_prob(torch.zeros(5, 4, dtype=torch.long)), torch.zeros(5, 4))
        assert critic(x).shape == (5, 4)
        assert actor.act_greedy(x[0], el[0]).shape == (4,)


def test_gnn_mixes_neighbours_and_transfers_to_other_graph():
    cfg = TwoTimescaleConfig(algo="gnn_ca")
    actor, _ = build_networks(cfg, GRID_EDGES, 4)
    x = torch.zeros(1, 4, 11)
    base = actor(x)[0, 1].clone()
    x[0, 2, 0] = 1.0                  # change node 2 (neighbour of 1)
    assert not torch.allclose(actor(x)[0, 1], base)
    x2 = torch.zeros(1, 4, 11); x2[0, 3, 0] = 1.0   # node 3 is 2 hops from node 1 via 0 -> still reached with 2 layers
    A = normalized_adjacency(GRID_EDGES, 4)
    assert np.allclose(A, A.T)
    actor.set_graph(np.array([[0, 1], [1, 0]]), 2)  # rebuild on another graph
    assert actor(torch.zeros(3, 2, 11)).shape == (3, 2, 2)


def test_update_moves_policy_toward_positive_advantage():
    """Synthetic check of the clipped actor update: switch gets +advantage in every eligible state."""
    torch.manual_seed(0)
    for algo in ("ac", "ca", "gnn_ca"):
        cfg = TwoTimescaleConfig(algo=algo, num_epochs=4, minibatch_size=16)
        L = Learner(cfg, "cpu", GRID_EDGES, 4)
        T, N = 40, 4
        obs = torch.randn(T, N, 11)
        el = torch.ones(T, N, dtype=torch.bool)
        with torch.no_grad():
            d = L.actor.dist(obs, el)
            act = d.sample()
            old = d.log_prob(act)
            p0 = d.probs[..., 1].mean().item()
        adv = torch.where(act == 1, 1.0, -1.0)
        tgt = torch.randn(T, N)
        ppo_epochs(cfg, L.actor, L.critic, L.actor_opt, L.critic_opt, obs, act, old, adv, tgt, el,
                   np.random.default_rng(0))
        with torch.no_grad():
            p1 = L.actor.dist(obs, el).probs[..., 1].mean().item()
        assert p1 > p0, (algo, p0, p1)


def test_critic_fits_targets():
    torch.manual_seed(1)
    cfg = TwoTimescaleConfig(algo="ca", num_epochs=30, minibatch_size=32)
    L = Learner(cfg, "cpu", GRID_EDGES, 4)
    T, N = 40, 4
    obs = torch.randn(T, N, 11)
    tgt = obs[..., 0] * 2.0
    el = torch.ones(T, N, dtype=torch.bool)
    with torch.no_grad():
        act = torch.zeros(T, N, dtype=torch.long)
        old = L.actor.dist(obs, el).log_prob(act)
        e0 = (L.critic(obs) - tgt).pow(2).mean().item()
    ppo_epochs(cfg, L.actor, L.critic, L.actor_opt, L.critic_opt, obs, act, old, torch.zeros(T, N), tgt, el,
               np.random.default_rng(0))
    with torch.no_grad():
        assert (L.critic(obs) - tgt).pow(2).mean().item() < 0.5 * e0


class _FakeActor:
    def __init__(self, rule):
        self.rule = rule

    def act_greedy(self, x, eligible):
        return torch.where(eligible, self.rule(x), torch.zeros_like(eligible)).long()


def test_diagnostics_detect_always_switch_timer_and_adaptive():
    from twotimescale.trainer import greedy_diagnostics
    torch.manual_seed(0)
    obs = torch.rand(200, 16, 11)
    obs[..., 10] = torch.randint(2, 19, (200, 16)).float() * 5 / 90       # elapsed green 10..90 s in 5 s steps
    el = torch.rand(200, 16) > 0.3
    always = _FakeActor(lambda x: torch.ones(x.shape[:-1], dtype=torch.bool))
    timer = _FakeActor(lambda x: x[..., 10] * 90 >= 30 - 1e-3)                  # fixed-time: switch after 30 s
    adaptive = _FakeActor(lambda x: x[..., 0] + x[..., 2] > x[..., 1] + x[..., 3])   # queue-based (max-pressure-like)
    r, t = greedy_diagnostics(always, obs, el, 90)
    assert r == 1.0 and t == 0.0
    r, t = greedy_diagnostics(timer, obs, el, 90)
    assert 0.0 < r < 1.0 and t == 0.0
    r, t = greedy_diagnostics(adaptive, obs, el, 90)
    assert 0.3 < r < 0.7 and t > 0.5
