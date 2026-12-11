"""
twotimescale/trainer.py
=======================
Rollout-based two-timescale AC / CA / GNN-CA. The loop is ppo/train.py's loop (same rollout length, same env seeds,
same masking assertion, same truncation bootstrap, same epochs/minibatches, same advantage normalisation over
eligible rows, same entropy bonus and gradient clipping). What differs is only what the algorithm defines:

  * actor and critic are separate networks with separate Adam optimisers;
  * their step sizes decay with different exponents (config.step_size): AC = critic fast / actor slow,
    CA and GNN-CA = actor fast / critic slow (reversed timescales);
  * CA and GNN-CA use the average-reward (differential) TD error delta = r - L + V(s') - V(s) with a running
    estimate L of the average reward per junction per step, updated on the actor's (fast) timescale.

Per update k (= one 720-step episode):
  1. roll out the current stochastic policy for 720 steps (16 junction transitions per step);
  2. L <- L + eta_k (mean clipped reward of the rollout - L)                        [CA / GNN-CA only]
  3. advantages and critic targets by (differential) GAE(lambda) with the critic of step 1;
  4. 4 epochs over the rollout in minibatches of 64 rows:
        critic:  minimise ((V(s) - target) / return_std)^2           step size b_k (critic schedule)
        actor:   maximise clipped surrogate + 0.01 * entropy         step size a_k (actor schedule)

Writes runs/<name>_seed<N>/ : config.json, train_log.csv (one row per update, PPO's columns + extras),
actor_final.pt, critic_final.pt, state_*.pt (full resumable state).
"""
from __future__ import annotations

import csv
import dataclasses
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from environment.grid_env import TrafficGridEnv, GridEnvConfig
from environment.eligibility import eligibility_from_features
from environment.seeds import training_env_seed
from twotimescale.advantages import gae
from twotimescale.config import TwoTimescaleConfig, step_size
from twotimescale.networks import build_networks

LOG_COLUMNS = ["update", "env_step", "episode", "episode_reward", "total_waiting_time", "throughput",
               "policy_loss", "value_loss", "entropy", "mean_waiting_time_ep", "mean_vehicle_wait_ep",
               "switch_rate_eligible", "eligible_fraction", "avg_reward_L", "actor_lr", "critic_lr", "approx_kl",
               "clip_fraction", "greedy_switch_rate", "timer_score"]


def _set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def ppo_epochs(cfg, actor, critic, actor_opt, critic_opt, obs, actions, old_logp, adv, targets, eligible, rng):
    """obs (T,N,F); actions/old_logp/adv/targets/eligible (T,N). MLP: minibatches of rows (exactly ppo/train.py);
    graph networks: minibatches of whole time steps with the same number of rows."""
    T, N = actions.shape
    graph = getattr(actor, "is_graph", False)
    ret_scale = max(float(targets.std()), 1.0) if cfg.scale_value_loss else 1.0
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_fraction": []}
    if graph:
        units, per_mb = T, max(1, cfg.minibatch_size // N)
    else:
        obs, actions, old_logp = obs.reshape(T * N, -1), actions.reshape(-1), old_logp.reshape(-1)
        adv, targets, eligible = adv.reshape(-1), targets.reshape(-1), eligible.reshape(-1)
        units, per_mb = T * N, cfg.minibatch_size
    for _ in range(cfg.num_epochs):
        idx = torch.as_tensor(rng.permutation(units))
        for s in range(0, units, per_mb):
            mb = idx[s:s + per_mb]
            # critic
            v = critic(obs[mb])
            value_loss = ((v - targets[mb]) / ret_scale).pow(2).mean()
            critic_opt.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            critic_opt.step()
            # actor
            dist = actor.dist(obs[mb], eligible[mb])
            logp = dist.log_prob(actions[mb])
            entropy = dist.entropy().mean()
            ratio = torch.exp(logp - old_logp[mb])
            a = adv[mb]
            surr = torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon) * a)
            policy_loss = -surr.mean()
            actor_opt.zero_grad()
            (policy_loss - cfg.entropy_coeff * entropy).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            actor_opt.step()
            with torch.no_grad():
                el = eligible[mb]
                lr_ = (logp - old_logp[mb])[el]
                stats["approx_kl"].append(float((-lr_).mean()) if lr_.numel() else 0.0)
                stats["clip_fraction"].append(float(((ratio[el] - 1).abs() > cfg.clip_epsilon).float().mean())
                                              if lr_.numel() else 0.0)
            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy.item())
    return {k: float(np.mean(v)) for k, v in stats.items()}


def greedy_diagnostics(actor, obs, eligible, max_green):
    """Greedy-policy check on the rollout's own states (no extra simulation).
    greedy_switch_rate: share of eligible decisions where argmax = switch (1.0 = always-switch collapse).
    timer_score: share of eligible decisions NOT explained by elapsed green time alone. Decisions are grouped by elapsed
    green (5 s bins); within each bin a timer (fixed-time or always-switch) policy is all-hold or all-switch, so
    2*min(p, 1-p) = 0. Weighted mean over bins: 0 = pure timer, > 0 = the decision also depends on the traffic state."""
    with torch.no_grad():
        g = actor.act_greedy(obs, eligible)
    el = eligible.bool()
    n = int(el.sum())
    if n == 0:
        return 0.0, 0.0
    ga = g[el].float()
    elapsed = torch.round(obs[..., 10][el] * max_green / 5.0)
    score = 0.0
    for b in torch.unique(elapsed):
        m = elapsed == b
        pb = ga[m].mean().item()
        score += int(m.sum()) * 2.0 * min(pb, 1.0 - pb)
    return float(ga.mean()), score / n


class Learner:
    """Networks, optimisers and the average-reward estimate; everything a checkpoint must hold."""

    def __init__(self, cfg: TwoTimescaleConfig, device, edge_index=None, n_nodes=None):
        self.cfg, self.device = cfg, device
        self.actor, self.critic = build_networks(cfg, edge_index, n_nodes)
        self.actor.to(device), self.critic.to(device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr0)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr0)
        self.L = None          # (N,) average reward per junction per step (CA / GNN-CA), as ca/agent.py

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(), "L": self.L}

    def load_state_dict(self, d):
        self.actor.load_state_dict(d["actor"]); self.critic.load_state_dict(d["critic"])
        self.actor_opt.load_state_dict(d["actor_opt"]); self.critic_opt.load_state_dict(d["critic_opt"])
        self.L = d["L"]


def train(cfg: TwoTimescaleConfig, net_file: str, route_file: str, out_dir: str, use_gui=False,
          resume_from: str | None = None, chunk_updates: int | None = None):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)
    torch.set_num_threads(cfg.torch_threads)
    device = "cpu"     # the networks are tiny; SUMO is the bottleneck
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    env = TrafficGridEnv(GridEnvConfig(net_file=net_file, route_file=route_file, episode_seconds=cfg.episode_seconds,
                                       decision_interval=cfg.decision_interval, seed=cfg.seed, use_gui=use_gui))
    N = env.n_agents
    learner = Learner(cfg, device, env.edge_index, N)
    actor, critic = learner.actor, learner.critic
    a_exp, c_exp = cfg.exponents()

    start_update, episode = 0, 0
    if resume_from:
        st = torch.load(resume_from, map_location=device, weights_only=False)
        learner.load_state_dict(st["learner"])
        start_update, episode = int(st["update"]), int(st["episode"])
        print(f"Resumed {cfg.algo} from {resume_from}: update {start_update}, episode {episode}")
    end_update = cfg.total_updates if chunk_updates is None else min(start_update + chunk_updates, cfg.total_updates)
    rng = np.random.default_rng(cfg.seed + start_update)
    print(f"{cfg.algo}: actor exponent {a_exp}, critic exponent {c_exp} (smaller = faster); "
          f"{'average reward' if cfg.average_reward else f'discounted gamma={cfg.gamma}'}; GAE lambda {cfg.gae_lambda}; "
          f"actor={type(actor).__name__}; updates {start_update + 1}..{end_update}", flush=True)

    log_path = os.path.join(out_dir, "train_log.csv")
    appending = bool(resume_from) and os.path.exists(log_path)
    log_file = open(log_path, "a" if appending else "w", newline="")
    writer = csv.writer(log_file)
    if not appending:
        writer.writerow(LOG_COLUMNS)

    obs, _ = env.reset(seed=training_env_seed(cfg.seed, episode))
    ep_reward, ep_wait, ep_steps = 0.0, 0.0, 0
    last_ep = {"reward": float("nan"), "wait": float("nan"), "veh": float("nan")}
    env_step = start_update * cfg.horizon
    T = cfg.horizon
    t0 = time.time()

    for update in range(start_update + 1, end_update + 1):
        a_lr = step_size(update, cfg.actor_lr0, a_exp, cfg.decay_every)
        c_lr = step_size(update, cfg.critic_lr0, c_exp, cfg.decay_every)
        _set_lr(learner.actor_opt, a_lr); _set_lr(learner.critic_opt, c_lr)

        b_obs = np.zeros((T, N, cfg.input_dim), np.float32)
        b_act = np.zeros((T, N), np.int64)
        b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T, N), np.float32)
        b_rew = np.zeros((T, N), np.float32)
        b_done = np.zeros(T, np.float32)
        b_elig = np.zeros((T, N), bool)
        raw_rew = np.zeros((T, N), np.float32)     # clipped rewards WITHOUT the truncation bootstrap (for L)

        for t in range(T):
            feats = obs["node_features"]
            elig = eligibility_from_features(feats, env.cfg.min_green, env.cfg.max_green)
            with torch.no_grad():
                x = torch.as_tensor(feats, dtype=torch.float32)
                el = torch.as_tensor(elig)
                dist = actor.dist(x, el)
                a = dist.sample()
                logp, v = dist.log_prob(a), critic(x)
            a_np = a.numpy().astype(np.int64)
            next_obs, reward, terminated, truncated, info = env.step(a_np)
            assert np.array_equal(a_np, info["executed_actions"]), "executed action mismatch"
            r = np.clip(info["agent_rewards"], -cfg.reward_clip, cfg.reward_clip).astype(np.float32)
            raw_rew[t] = r
            done = terminated or truncated
            if truncated and not terminated:
                # time-limit cut: fold the bootstrap of the TRUE next state into the reward (same as ppo/train.py),
                # then mark the step done so GAE does not bootstrap from the next, freshly reset, episode
                with torch.no_grad():
                    v_next = critic(torch.as_tensor(next_obs["node_features"], dtype=torch.float32)).numpy()
                r = r + (1.0 if cfg.average_reward else cfg.gamma) * v_next
            b_obs[t], b_act[t], b_logp[t], b_val[t], b_rew[t], b_done[t], b_elig[t] = \
                feats, a_np, logp.numpy(), v.numpy(), r, float(done), elig
            ep_reward += reward; ep_wait += info["total_waiting_time"]; ep_steps += 1; env_step += 1
            obs = next_obs
            if done:
                last_ep = {"reward": ep_reward, "wait": ep_wait / ep_steps, "veh": info["mean_vehicle_wait"]}
                ep_reward, ep_wait, ep_steps = 0.0, 0.0, 0
                episode += 1
                if update < end_update or t < T - 1:
                    obs, _ = env.reset(seed=training_env_seed(cfg.seed, episode))

        with torch.no_grad():
            last_v = critic(torch.as_tensor(obs["node_features"], dtype=torch.float32))
        if b_done[-1]:
            last_v = torch.zeros_like(last_v)        # already folded into the reward above
        rew_t, val_t = torch.as_tensor(b_rew), torch.as_tensor(b_val)
        done_t = torch.as_tensor(b_done)[:, None]
        if cfg.average_reward:
            eta = cfg.L_lr0 / ((update - 1) // cfg.decay_every + 1) ** a_exp
            batch_mean = raw_rew.mean(axis=0)                       # one average-reward estimate per junction (N,)
            learner.L = batch_mean.copy() if learner.L is None else learner.L + min(eta, 1.0) * (batch_mean - learner.L)
            adv, targets = gae(rew_t, val_t, last_v, done_t, cfg.gae_lambda,
                               avg_reward=torch.as_tensor(learner.L, dtype=torch.float32))
        else:
            adv, targets = gae(rew_t, val_t, last_v, done_t, cfg.gae_lambda, gamma=cfg.gamma)

        elig_t = torch.as_tensor(b_elig)
        sel = adv[elig_t]
        adv = (adv - sel.mean()) / (sel.std() + 1e-8)     # same normalisation as ppo/train.py (eligible rows)
        stats = ppo_epochs(cfg, actor, critic, learner.actor_opt, learner.critic_opt, torch.as_tensor(b_obs),
                           torch.as_tensor(b_act), torch.as_tensor(b_logp), adv, targets, elig_t, rng)

        g_rate, t_score = greedy_diagnostics(actor, torch.as_tensor(b_obs), elig_t, env.cfg.max_green)
        n_elig = int(b_elig.sum())
        switch_rate = float(b_act[b_elig].mean()) if n_elig else 0.0
        row = [update, env_step, episode, last_ep["reward"], info["total_waiting_time"], info["throughput"],
               stats["policy_loss"], stats["value_loss"], stats["entropy"], last_ep["wait"], last_ep["veh"],
               switch_rate, float(b_elig.mean()), float(np.mean(learner.L)) if learner.L is not None else float("nan"), a_lr, c_lr,
               stats["approx_kl"], stats["clip_fraction"], g_rate, t_score]
        writer.writerow(row); log_file.flush()
        el_t = time.time() - t0
        print(f"update {update:>4d} | ep {episode:>4d} | wait/step {last_ep['wait']:7.1f} | veh wait {last_ep['veh']:6.1f} | "
              f"switch|elig {switch_rate:.3f} | greedy {g_rate:.3f} | timer {t_score:.3f} | entropy {stats['entropy']:.3f} | kl {stats['approx_kl']:.4f} | "
              f"L {float(np.mean(learner.L)) if learner.L is not None else float('nan'):.3f} | "
              f"{el_t / 60:6.1f} min, ETA {el_t / (update - start_update) * (end_update - update) / 3600:5.2f} h", flush=True)

        if update >= 60 and (g_rate > 0.97 or t_score < 0.02):
            print(f"WARNING update {update}: greedy switch rate {g_rate:.3f}, timer score {t_score:.3f} -> the greedy policy looks "
                  f"like {'always-switch' if g_rate > 0.97 else 'a fixed timer'}; see scripts/check_runs.py", flush=True)
        if update % cfg.checkpoint_every == 0 and update < cfg.total_updates:
            torch.save(actor.state_dict(), os.path.join(out_dir, f"actor_update{update}.pt"))
            torch.save({"learner": learner.state_dict(), "update": update, "episode": episode},
                       os.path.join(out_dir, f"state_update{update}.pt"))

    finished = end_update >= cfg.total_updates
    tag = "final" if finished else "latest"
    torch.save(actor.state_dict(), os.path.join(out_dir, f"actor_{tag}.pt"))
    torch.save(critic.state_dict(), os.path.join(out_dir, f"critic_{tag}.pt"))
    torch.save({"learner": learner.state_dict(), "update": end_update, "episode": episode},
               os.path.join(out_dir, f"state_{tag}.pt"))
    with open(os.path.join(out_dir, "resume_state.json"), "w") as f:
        json.dump({"update": end_update, "episode": episode, "done_training": finished}, f)
    log_file.close()
    env.close()
    print(f"Done: updates {start_update + 1}..{end_update} of {cfg.total_updates}; episodes {episode}. "
          f"Saved {os.path.join(out_dir, f'actor_{tag}.pt')}", flush=True)
    return out_dir
