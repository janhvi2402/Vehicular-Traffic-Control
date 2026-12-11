"""
scripts/pilot_actor.py -- short training runs to find AC / CA settings that do NOT collapse to "always switch".
The environment and the reward are not touched. Everything is overridden HERE, so nothing in ac/, ca/ or environment/ changes until you pick a winner.
Runs on pilot seed 9 (never used for the real runs), 60 episodes by default.   & $py scripts\\pilot_actor.py --algo ac --n_step 5

Options (all optional):
  --n_step N            TD look-ahead in steps (needs `n_step: int = 1` in the config). 1 = the old one-step rule.
  --logit_cap C         bound the actor logits to [-C, C] with C*tanh(logit/C), so P(any action) never reaches 0.  Applied here ONLY if the
                        network does not already bound its logits (checked below); otherwise the network's own setting is used.
  --actor_lr X          override actor_lr0 (config default 3e-4)
  --entropy X           override entropy_coeff (config default 0.01)
  --reward_scale X      multiply the (clipped) rewards by X before learning
  --warmup_episodes N   (ac, one-step update only) critic-only learning for the first N episodes
  --episodes N          pilot length (default 60; do not go below ~60, a collapse can be delayed)

JUDGE BY THE FINAL LINES, NOT BY ENTROPY: a logit cap keeps entropy above 0 even when the policy still sits on "always switch".
PASS needs all of: greedy switch rate < 92% (PPO ~80%, DQN ~66%, always-switch 100%), eligible fraction (last 10 episodes) >= 0.37
(always-switch = 0.333), greedy-episode waiting < 97 (always-switch 98.8, PPO ~92, max-pressure ~82).
"""
import argparse, csv, os, shutil, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.online_trainer import train_online, set_lr, step_size
from environment.eval_protocol import default_env_files
from ac.network import ActorNetwork

ap = argparse.ArgumentParser()
ap.add_argument("--algo", choices=["ac", "ca"], required=True)
ap.add_argument("--n_step", type=int, default=None)
ap.add_argument("--logit_cap", type=float, default=None)
ap.add_argument("--actor_lr", type=float, default=None)
ap.add_argument("--entropy", type=float, default=None)
ap.add_argument("--reward_scale", type=float, default=1.0)
ap.add_argument("--warmup_episodes", type=int, default=0)
ap.add_argument("--episodes", type=int, default=60)
ap.add_argument("--seed", type=int, default=9)
ap.add_argument("--adv_norm", action="store_true")
a = ap.parse_args()

if a.warmup_episodes and a.algo != "ac":
    sys.exit("--warmup_episodes is implemented for ac only.")
if a.warmup_episodes and (a.n_step or 1) != 1:
    sys.exit("--warmup_episodes copies the ONE-step update; it is not valid together with --n_step > 1.")


def logit_bound_of_network() -> float:
    """Largest |logit| the network can output when its weights are made huge: ~thousands if unbounded, ~C if the network caps its logits."""
    net = ActorNetwork(11, (128, 128), 2)
    with torch.no_grad():
        for p in net.parameters(): p.mul_(50.0)
        return float(net(torch.randn(64, 11) * 5.0).abs().max())


bound = logit_bound_of_network()
network_capped = bound < 100.0
print(f"actor logits already bounded by the network: {'YES (max |logit| about %.1f)' % bound if network_capped else 'no'}")
if a.logit_cap is not None:
    if network_capped:
        print("WARNING: --logit_cap ignored here because network.py already bounds the logits; change the cap in the network/config instead.")
    else:
        _cap = a.logit_cap
        ActorNetwork.forward = lambda self, x: _cap * torch.tanh(self.net(x) / _cap)      # pilot-only patch (training AND greedy check)
elif network_capped:
    print("NOTE: the network caps logits even without --logit_cap, so EVERY pilot in this run has a cap; entropy cannot be used as a collapse signal.")

if a.algo == "ac":
    from ac.config import ACConfig as Cfg
    from ac.agent import ACAgent as BaseAgent
else:
    from ca.config import CAConfig as Cfg
    from ca.agent import CAAgent as BaseAgent

kw = {}
if a.actor_lr is not None: kw["actor_lr0"] = a.actor_lr
if a.entropy is not None: kw["entropy_coeff"] = a.entropy
if a.n_step is not None: kw["n_step"] = a.n_step
if a.adv_norm: kw["adv_norm"] = True
try:
    cfg = Cfg(**kw)
except TypeError as e:
    sys.exit(f"config rejected the overrides ({e}). If it says n_step, add  n_step: int = 1  to the config dataclass.")
cfg.seed = a.seed
steps_per_episode = cfg.episode_seconds // cfg.decision_interval
cfg.total_env_steps = a.episodes * steps_per_episode
cfg.lr_decay_every_fraction = 2880 / cfg.total_env_steps        # same 2,880-step decay interval as the 500-episode run
cfg.checkpoint_every = 10 ** 9
warmup_steps = a.warmup_episodes * steps_per_episode


class PilotAgent(BaseAgent):
    """The real agent plus (optionally) reward scaling and a critic-only warm-up. Same update equations otherwise."""

    def update(self, next_feats, rewards, terminated, step):
        rewards = rewards * a.reward_scale
        if warmup_steps == 0 or step > warmup_steps:
            return super().update(next_feats, rewards, terminated, step)
        if not hasattr(self, "_v"):
            raise RuntimeError("this ACAgent version has no one-step state (_v); the warm-up copy does not apply to it.")
        c = self.cfg                                       # ---- warm-up step: ACAgent's one-step update WITHOUT the actor update ----
        c_lr = step_size(step, c.critic_lr0, self.critic_exp, self.decay_every)
        a_lr = step_size(step, c.actor_lr0, self.actor_exp, self.decay_every)
        set_lr(self.critic_opt, c_lr)
        r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            v_next = torch.zeros_like(self._v) if terminated else self.critic(torch.as_tensor(next_feats, dtype=torch.float32, device=self.device))
        td = r + c.gamma * v_next - self._v
        critic_loss = td.pow(2).mean()
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()
        return {"critic_loss": critic_loss.item(), "actor_loss": 0.0, "entropy": self._ent.mean().item(),
                "abs_td_error": td.detach().abs().mean().item(), "critic_lr": c_lr, "actor_lr": a_lr}


tag = (f"{a.algo}_n{getattr(cfg, 'n_step', 1)}_cap{a.logit_cap if a.logit_cap is not None else ('net' if network_capped else 'none')}"
       f"_lr{cfg.actor_lr0:g}_ent{cfg.entropy_coeff:g}_rs{a.reward_scale:g}_wu{a.warmup_episodes}")
out = os.path.join(ROOT, "runs", f"pilot_actor_{tag}")
shutil.rmtree(out, ignore_errors=True)
net, route = default_env_files("4x4")
train_online(PilotAgent, cfg, net, route, out, algo=a.algo)

rows = list(csv.DictReader(open(os.path.join(out, "train_log.csv"))))
print(f"\n{tag}")
print(f"{'episode':>8s}{'entropy':>10s}{'eligible':>10s}{'waiting':>10s}{'|td|':>8s}")
for i in sorted({0, 1, 2, 4, 9, 19, 29, 39, 49, 59, len(rows) - 1}):
    if i < len(rows):
        r = rows[i]
        print(f"{i:8d}{float(r['entropy']):10.4f}{float(r['eligible_fraction']):10.3f}{float(r['mean_waiting_time_ep']):10.1f}{float(r['abs_td_error']):8.3f}")

last = rows[-10:]
ent = float(np.mean([float(r["entropy"]) for r in last])); el = float(np.mean([float(r["eligible_fraction"]) for r in last]))
wt = float(np.mean([float(r["mean_waiting_time_ep"]) for r in last]))
print(f"\nlast 10 training episodes: entropy {ent:.4f}, eligible {el:.3f}, waiting {wt:.1f}   (sampled policy, includes exploration)")

greedy_rate = greedy_wait = None
try:                                                 # greedy switch rate of the final actor on evaluation seed 1000
    from diagnostics.diag_common import load_policy, make_env, run_logged_episode
    policy, pcfg = load_policy(a.algo, os.path.join(out, "actor_final.pt"))
    env = make_env(argparse.Namespace(net_file=net, route_file=route), pcfg)
    log = run_logged_episode(env, policy, 1000); env.close()
    elig = log["mask"] > 0.5
    greedy_rate, greedy_wait = 100 * float(log["actions"][elig].mean()), float(np.mean(log["wait"]))
    print(f"greedy switch rate at eligible decisions: {greedy_rate:.1f}%   (100% = always-switch)")
    print(f"greedy episode waiting: {greedy_wait:.1f}   (always-switch 98.8, PPO ~92, max-pressure ~82)")
except Exception as e:
    print("greedy check skipped:", repr(e))

checks = [("greedy switch rate < 92%", greedy_rate is not None and greedy_rate < 92.0),
          ("eligible fraction (last 10) >= 0.37", el >= 0.37),
          ("greedy waiting < 97", greedy_wait is not None and greedy_wait < 97.0)]
print("\nVERDICT for " + tag)
for name, ok in checks: print(f"  {'PASS' if ok else 'FAIL'}  {name}")
print("  => " + ("PASSES all three" if all(ok for _, ok in checks) else "does NOT pass (collapsed or not good enough)"))