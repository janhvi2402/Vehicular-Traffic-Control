"""
tests/test_nstep.py -- no SUMO needed, runs in seconds:   & $py tests\\test_nstep.py
Checks the n-step TD machinery of ac/nstep.py:
  1. nstep_td_error equals the hand-computed return (discounted and average-reward forms, with and without bootstrap)
     and the gradient reaches the critic only through V(s_0) (the bootstrap value is detached);
  2. NStepLearner updates every transition exactly once per episode (the buffer is flushed at the episode end with shorter returns);
  3. a terminated episode does not bootstrap;
  4. an ACAgent with n_step > 1 runs act/update with finite metrics.
Needs `n_step: int = 1` in ac/config.py.
"""
import os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ac.network import CriticNetwork
from ac.nstep import nstep_td_error
from ac.config import ACConfig
from ac.agent import ACAgent

N, D = 16, 11


def _critic():
    torch.manual_seed(0)
    return CriticNetwork(D, (8,))


def test_nstep_td_error_matches_hand_computation():
    c = _critic(); g = 0.9
    xs = [torch.rand(N, D) for _ in range(3)]; rs = [-torch.rand(N) for _ in range(3)]; boot = torch.rand(N, D)
    with torch.no_grad():
        v0, vb = c(xs[0]), c(boot)
        want_boot = rs[0] + g * rs[1] + g ** 2 * rs[2] + g ** 3 * vb - v0
        want_term = rs[0] + g * rs[1] + g ** 2 * rs[2] - v0
        L = torch.full((N,), -1.2)
        want_avg = sum(r - L for r in rs) + vb - v0
    assert torch.allclose(nstep_td_error(c, xs, rs, boot, True, gamma=g), want_boot, atol=1e-5)
    assert torch.allclose(nstep_td_error(c, xs, rs, boot, False, gamma=g), want_term, atol=1e-5)
    assert torch.allclose(nstep_td_error(c, xs, rs, boot, True, gamma=None, L=L), want_avg, atol=1e-5)


def test_gradient_only_through_v_of_first_state():
    c = _critic(); g = 0.9
    xs = [torch.rand(N, D) for _ in range(3)]; rs = [-torch.rand(N) for _ in range(3)]; boot = torch.rand(N, D)
    nstep_td_error(c, xs, rs, boot, True, gamma=g).sum().backward()
    g1 = [p.grad.clone() for p in c.parameters()]
    c.zero_grad()
    (-c(xs[0])).sum().backward()                      # td = const - V(x0): its gradient is exactly -grad V(x0)
    g2 = [p.grad.clone() for p in c.parameters()]
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g1, g2)), "the bootstrap value must be detached"


def _agent(n):
    cfg = ACConfig(); cfg.n_step = n; cfg.hidden_sizes = (8,); cfg.episode_seconds = 50; cfg.decision_interval = 5
    cfg.total_env_steps = 1000
    return ACAgent(cfg, "cpu")


def _run(agent, steps, terminated_at=None):
    calls, orig = [], agent._nstep_learn
    def wrapped(item0, xs, rs, boot_x, bootstrap):
        calls.append((len(xs), bool(bootstrap))); return orig(item0, xs, rs, boot_x, bootstrap)
    agent._nstep_learn = wrapped
    torch.manual_seed(1); rng = np.random.default_rng(0); lens = []
    for step in range(1, steps + 1):
        f = rng.random((N, D)).astype(np.float32); el = rng.random(N) < 0.5
        a = agent.act(f, el)
        assert a.shape == (N,) and not a[~el].any(), "ineligible rows must hold"
        m = agent.update(rng.random((N, D)).astype(np.float32), -rng.random(N).astype(np.float32), step == terminated_at, step)
        assert all(np.isfinite(v) for v in m.values()), m
        lens.append(len(agent._buf))
        if step == terminated_at: break
    return calls, lens


def test_every_transition_learned_once_per_episode():
    calls, lens = _run(_agent(3), 10)                  # episode = 50 s / 5 s = 10 steps
    assert len(calls) == 10, calls
    assert [c[0] for c in calls[-3:]] == [3, 2, 1], calls
    assert all(c[1] for c in calls), "time-limit end must bootstrap through"
    assert lens[-1] == 0 and max(lens) <= 2, lens


def test_terminated_does_not_bootstrap():
    calls, lens = _run(_agent(3), 10, terminated_at=2)
    assert len(calls) == 2 and not any(c[1] for c in calls), calls


def test_one_step_path_still_works():
    calls, _ = _run(_agent(1), 4) if False else ([], None)         # n_step = 1 uses the old code path (covered by test_online_agents.py)
    agent = _agent(1); rng = np.random.default_rng(0)
    f = rng.random((N, D)).astype(np.float32); el = rng.random(N) < 0.5
    agent.act(f, el); m = agent.update(rng.random((N, D)).astype(np.float32), -rng.random(N).astype(np.float32), False, 1)
    assert all(np.isfinite(v) for v in m.values())


if __name__ == "__main__":
    fails = 0
    for t in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception as e:
            import traceback; fails += 1; print(f"FAIL  {t.__name__}"); traceback.print_exc()
    sys.exit(1 if fails else 0)