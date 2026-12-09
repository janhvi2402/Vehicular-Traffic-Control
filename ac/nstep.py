"""
ac/nstep.py -- n-step TD learning for the online actor-critic (ac/) and critic-actor (ca/) agents.

Why: with a one-step TD error the actor only sees the IMMEDIATE cost of a switch (yellow time, switch penalty, a reset of accumulated waiting),
so "switch as soon as allowed" always looks best and the policy saturates on it within a few episodes (see the pilot logs). The effect of holding a
green (a platoon discharging, a queue clearing) appears a few 5 s steps later. An n-step return carries it back to the decision:
    discounted (AC):       G_t = r_t + g r_{t+1} + ... + g^(n-1) r_{t+n-1} + g^n V(s_{t+n});          delta_t = G_t - V(s_t)
    average reward (CA):   delta_t = sum_{k<n} (r_{t+k} - L) + V(s_{t+n}) - V(s_t)                    (differential values, no discount)
n_step = 1 is the original one-step algorithm (the agents then use their old code path unchanged).

Online and replay-free: every env step the OLDEST pending transition is updated with its n-step return; at the end of an episode (3600 s time limit,
bootstrapped through exactly like the other algorithms) all pending transitions are flushed with shorter returns. The actor update re-evaluates
log pi(a_t | s_t) with the CURRENT actor (the action was drawn at most n-1 steps ago: a small, standard off-policy lag, as in A3C).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Categorical


def nstep_td_error(critic, xs, rs, boot_x, bootstrap: bool, gamma=None, L=None) -> torch.Tensor:
    """xs: list of m state tensors (x_0..x_{m-1}); rs: list of m reward tensors; boot_x: state after the last reward.
    gamma given -> discounted; gamma None -> average reward with L (tensor of the current running averages).
    The result carries gradient only through V(x_0) (the bootstrap value is detached)."""
    with torch.no_grad():
        v_boot = critic(boot_x) if bootstrap else torch.zeros_like(rs[0])
    if gamma is None:
        G = sum(r - L for r in rs) + v_boot
    else:
        G = sum((gamma ** k) * r for k, r in enumerate(rs)) + (gamma ** len(rs)) * v_boot
    return G - critic(xs[0])


class NStepLearner:
    """Mixin for ACAgent / CAAgent. The agent must provide: cfg (n_step, entropy_coeff, episode_seconds, decision_interval), device,
    actor, critic, actor_opt, critic_opt, and _td_nstep(xs, rs, boot_x, bootstrap) -> td tensor."""

    def _nstep_reset(self):
        self._buf = []
        self._cur = None
        self._last_metrics = {"critic_loss": 0.0, "actor_loss": 0.0, "entropy": 0.0, "abs_td_error": 0.0}
        self._adv_mu, self._adv_var = 0.0, 1.0

    def _nstep_act(self, feats, eligible) -> np.ndarray:
        x = torch.as_tensor(feats, dtype=torch.float32, device=self.device)
        el = torch.as_tensor(eligible, dtype=torch.bool, device=self.device)
        with torch.no_grad():
            a = Categorical(logits=self.actor.masked_logits(x, el)).sample()
        self._cur = (x, a, el)
        return a.cpu().numpy().astype(np.int64)

    def _nstep_update(self, next_feats, rewards, terminated, step):
        """Returns the metrics of the last learning event of this env step, or None if nothing was learned yet."""
        cfg = self.cfg
        n = cfg.n_step
        x, a, el = self._cur
        r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        self._buf.append((x, a, el, r))
        steps_per_episode = cfg.episode_seconds // cfg.decision_interval
        episode_end = bool(terminated) or (step % steps_per_episode == 0)
        next_x = torch.as_tensor(next_feats, dtype=torch.float32, device=self.device)
        metrics = None
        while self._buf and (len(self._buf) >= n or episode_end):
            m = min(n, len(self._buf))
            xs = [b[0] for b in self._buf[:m]]
            rs = [b[3] for b in self._buf[:m]]
            boot_x = self._buf[m][0] if m < len(self._buf) else next_x
            bootstrap = not (bool(terminated) and m == len(self._buf))
            metrics = self._nstep_learn(self._buf[0], xs, rs, boot_x, bootstrap)
            self._buf.pop(0)
            if not episode_end:
                break
        if episode_end:
            self._buf = []
        return metrics

    def _nstep_learn(self, item0, xs, rs, boot_x, bootstrap):
        x0, a0, el0, _ = item0
        td = self._td_nstep(xs, rs, boot_x, bootstrap)                       # gradient flows into the critic only through V(x_0)
        critic_loss = td.pow(2).mean()
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        dist = Categorical(logits=self.actor.masked_logits(x0, el0))          # re-evaluated with the current actor
        logp, ent = dist.log_prob(a0), dist.entropy()
        adv = td.detach()
        self._adv_mu = 0.99 * self._adv_mu + 0.01 * adv.mean().item()
        self._adv_var = 0.99 * self._adv_var + 0.01 * adv.var().item()
        if getattr(self.cfg, "adv_norm", False):
            adv = (adv - self._adv_mu) / (self._adv_var ** 0.5 + 1e-8)
        actor_loss = -(logp * adv).mean() - self.cfg.entropy_coeff * ent.mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(), "entropy": ent.mean().item(),
                "abs_td_error": td.detach().abs().mean().item()}