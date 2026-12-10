"""
tests/test_gnn.py -- tests of the graph networks and the GNN-CA agent. Needs torch only (no SUMO), runs in seconds.

    python tests/test_gnn.py        # plain runner, prints PASS/FAIL per test
"""
from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from environment.eligibility import eligibility_from_features  # noqa: E402
from gnn.config import GNNCAConfig  # noqa: E402
from gnn.network import GraphActor, GraphCritic, normalized_adjacency  # noqa: E402
from gnn.agent import GNNCAAgent  # noqa: E402

MIN_G, MAX_G = 10, 90


def path_edges(n):
    return np.array([[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)], dtype=np.int64).T


def synthetic_obs(n=16, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.random((n, 11)).astype(np.float32)
    f[:, 9] = (np.arange(n) % 4 == 0).astype(np.float32)                 # some junctions in yellow
    f[:, 10] = np.where(np.arange(n) % 3 == 0, 0.05, 0.5)               # some below min_green
    return f, eligibility_from_features(f, MIN_G, MAX_G)


def test_normalized_adjacency():
    A = normalized_adjacency(path_edges(3), 3)          # degrees with self-loops: 2, 3, 2
    assert np.allclose(A, A.T) and (np.diag(A) > 0).all()
    assert abs(A[0, 1] - 1 / np.sqrt(2 * 3)) < 1e-6 and abs(A[0, 0] - 1 / 2) < 1e-6 and A[0, 2] == 0


def test_receptive_field_is_two_hops():
    torch.manual_seed(0)
    actor = GraphActor(11, 16, 2); actor.set_graph(path_edges(6), 6)
    x = torch.rand(6, 11)
    base = actor(x)[0]
    x_far = x.clone(); x_far[3] += 1.0                  # 3 hops from node 0: must NOT matter with 2 layers
    x_near = x.clone(); x_near[2] += 1.0                # 2 hops from node 0: must matter
    assert torch.allclose(actor(x_far)[0], base, atol=1e-6)
    assert not torch.allclose(actor(x_near)[0], base, atol=1e-6)


def test_logit_cap_keeps_exploration():
    torch.manual_seed(0)
    actor = GraphActor(11, 16, 2, logit_cap=2.0); actor.set_graph(path_edges(6), 6)
    with torch.no_grad():
        actor.head.bias.copy_(torch.tensor([0.0, 100.0]))      # absurdly strong preference for "switch"
    z = actor(torch.rand(6, 11))
    assert z.abs().max() <= 2.0 + 1e-6
    assert torch.softmax(z, -1)[:, 0].min() >= 1 / (1 + np.exp(4.0)) - 1e-6      # P(hold) can never fall below ~1.8%


def test_masking():
    torch.manual_seed(0)
    actor = GraphActor(11, 16, 2, logit_cap=2.0); actor.set_graph(path_edges(16), 16)
    f, el = synthetic_obs()
    x, elt = torch.as_tensor(f), torch.as_tensor(el)
    assert (~el).sum() > 0 and el.sum() > 0
    for _ in range(30):
        a, lp, ent = actor.act(x, elt)
        assert (a[~elt] == 0).all() and (lp[~elt] == 0).all() and (ent[~elt] == 0).all()
    assert (actor.act_greedy(x, elt)[~elt] == 0).all()


def test_same_weights_run_on_another_graph_size():
    torch.manual_seed(0)
    actor = GraphActor(11, 16, 2); critic = GraphCritic(11, 16, 2)
    for net in (actor, critic):
        net.set_graph(path_edges(16), 16); net(torch.rand(16, 11))
        net.set_graph(path_edges(9), 9); net(torch.rand(9, 11))            # 4x4 weights, 3x3 graph
    try:
        actor(torch.rand(16, 11)); raise AssertionError("a size mismatch must be refused")
    except ValueError:
        pass
    fresh = GraphActor(11, 16, 2)
    try:
        fresh(torch.rand(4, 11)); raise AssertionError("using a network before set_graph must be refused")
    except RuntimeError:
        pass


def test_agent_act_and_update_finite():
    torch.manual_seed(0)
    agent = GNNCAAgent(GNNCAConfig(), "cpu"); agent.set_graph(path_edges(16), 16)
    f, el = synthetic_obs()
    w0 = [p.clone() for p in agent.actor.parameters()]; c0 = [p.clone() for p in agent.critic.parameters()]
    for step in range(1, 6):
        a = agent.act(f, el)
        assert a.dtype == np.int64 and (a[~el] == 0).all()
        m = agent.update(f, np.random.default_rng(step).normal(size=16).astype(np.float32), False, step)
        assert all(np.isfinite(v) for v in m.values()) and set(m) == set(agent.metric_names), m
    assert any(not torch.equal(p, q) for p, q in zip(agent.actor.parameters(), w0)), "actor did not change"
    assert any(not torch.equal(p, q) for p, q in zip(agent.critic.parameters(), c0)), "critic did not change"


def test_td_error_matches_average_reward_recursion():
    torch.manual_seed(0)
    cfg = GNNCAConfig()
    ag = GNNCAAgent(cfg, "cpu"); ag.set_graph(path_edges(16), 16)
    f, el = synthetic_obs(); f2, _ = synthetic_obs(seed=1)
    r = np.random.default_rng(0).normal(size=16).astype(np.float32)
    ag.act(f, el)
    L0 = np.linspace(-1, 1, 16).astype(np.float32); ag.avg_reward = L0.copy()
    with torch.no_grad():
        v, vn = ag.critic(torch.as_tensor(f)), ag.critic(torch.as_tensor(f2))
    exp_td = torch.as_tensor(r) - torch.as_tensor(L0) + vn - v
    m = ag.update(f2, r, False, 1)
    assert abs(m["abs_td_error"] - exp_td.abs().mean().item()) < 1e-5
    from environment.online_trainer import step_size
    g = cfg.avg_reward_k * step_size(1, cfg.actor_lr0, cfg.actor_exponent, ag.decay_every)
    assert np.allclose(ag.avg_reward, L0 + g * (r - L0), atol=1e-7)
    assert not hasattr(cfg, "gamma")


TESTS = [test_normalized_adjacency, test_receptive_field_is_two_hops, test_logit_cap_keeps_exploration, test_masking,
         test_same_weights_run_on_another_graph_size, test_agent_act_and_update_finite, test_td_error_matches_average_reward_recursion]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception:
            failed += 1; print(f"FAIL  {t.__name__}"); traceback.print_exc()
    sys.exit(1 if failed else 0)
