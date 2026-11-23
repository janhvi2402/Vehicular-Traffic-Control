"""
scripts/pilot_reward.py -- run ONCE, before the full retraining. Decides lambda_s (the only free constant of the new reward) and sanity-checks CA.
For every (algorithm, lambda_s) it trains a SHORT run on a pilot seed (default 9, never used for the real runs), evaluates it greedily on
3 evaluation episodes and prints the per-junction, per-step objective components. Nothing here touches runs/<algo>_seed{0,1,2}.

    python scripts/pilot_reward.py                           # PPO and CA, lambda_s in {0, 0.5, 2.0}, 60 episodes each (several hours)
    PILOT_ALGOS=ca PILOT_LAMBDAS=0.5 PILOT_EPISODES=50 python scripts/pilot_reward.py     # only the CA sanity check

What to look for
  * CA (the reason for the redesign): the training waiting time must now FALL, not rise, and mean_avg_reward (avg_reward_final.npy) must be close to -J.
  * lambda_s: pick the smallest value that stops chattering you consider unreasonable (phase changes per junction per episode far above
    ~120) WITHOUT raising congestion; lambda_s = 0 is the pure delay objective. Put the chosen value in GridEnvConfig.lambda_s and rerun
    scripts/preflight_check.py.
"""
import json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGOS = os.environ.get("PILOT_ALGOS", "ppo,ca").split(",")
LAMS = [float(x) for x in os.environ.get("PILOT_LAMBDAS", "0,0.5,2.0").split(",")]
EPISODES, SEED, EVAL_EPISODES, NJ = int(os.environ.get("PILOT_EPISODES", 60)), int(os.environ.get("PILOT_SEED", 9)), 3, 16
ALPHA, DT = 0.5, 5
CKPT = {"dqn": "qnet_final.pt", "ppo": "actor_critic_final.pt", "ac": "actor_final.pt", "ca": "actor_final.pt"}


def train_cmd(algo, out):
    if algo == "ppo": return [sys.executable, "-m", "ppo.train", "--updates", str(EPISODES), "--seed", str(SEED), "--out", out]
    return [sys.executable, "-m", f"{algo}.train", "--episodes", str(EPISODES), "--seed", str(SEED), "--out", out]


rows = []
for algo in ALGOS:
    for lam in LAMS:
        name = f"pilot_{algo}_lam{lam:g}"; out = os.path.join(ROOT, "runs", name)
        env = dict(os.environ, TLS_LAMBDA_S=str(lam))
        if not os.path.exists(os.path.join(out, CKPT[algo])):
            subprocess.run(train_cmd(algo, out), cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, "-m", f"{algo}.evaluate", "--checkpoint", os.path.join(out, CKPT[algo]), "--episodes", str(EVAL_EPISODES),
                        "--fixed_cycle_seconds", "10", "--out", os.path.join(out, "eval_4x4")], cwd=ROOT, env=env, check=True)
        s = json.load(open(os.path.join(out, "eval_4x4", "summary.json")))["algo"]
        q, w = s["mean_queue_length"]["mean"] / NJ, s["mean_waiting_time"]["mean"] / NJ
        ch = (s["n_switch_votes"]["mean"] + s["n_forced_switches"]["mean"]) / NJ
        j = ALPHA * q + (1 - ALPHA) * w / DT + lam * ch / (3600 // DT)
        L = None
        p = os.path.join(out, "avg_reward_final.npy")
        if os.path.exists(p): L = float(np.load(p).mean())
        rows.append((algo, lam, q, w, ch, j, L, s["mean_vehicle_wait"]["mean"]))
print(f"\n{'algo':5s}{'lambda_s':>9s}{'queue/jct':>10s}{'wait/jct':>9s}{'veh wait':>9s}{'chg/jct':>9s}{'J':>8s}{'avg reward L':>14s}")
for a, lam, q, w, ch, j, L, vw in rows:
    print(f"{a:5s}{lam:9g}{q:10.2f}{w:9.2f}{vw:9.2f}{ch:9.1f}{j:8.3f}{('%.3f' % L) if L is not None else '-':>14s}")
print("\nCA check: avg reward L (training, includes exploration) should be close to -J (greedy evaluation). Reference rows to compare against: "
      "max-pressure and always-switch from runs/*/eval_4x4/summary.json via scripts/compute_objective_J.py.")