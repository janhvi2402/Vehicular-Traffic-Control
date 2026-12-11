# Two-timescale AC, CA and GNN-CA (rollout-based)

## Why this replaces the online AC/CA

The online one-step AC/CA (`ac/agent.py`, `ca/`) collapsed to always-switch on every seed. The pilots ruled out
masking bugs and the reward sign. The cause is the one-step online update. The discounted value is about −230 per
junction, so a 1% critic error in V(s′) is as large as a whole reward. Every one-step TD error is therefore mostly
critic error, and the actor, updated after every step on 16 rows, locks onto it within one or two episodes.
PPO learns on the same problem because it uses large batches, GAE, advantage normalisation and a clipped update.

The new agents keep the defining parts of each algorithm and use PPO's batch machinery for the rest. This follows
Panda & Bhatnagar (AAAI-25), whose own baselines include PPO-AC and PPO-CA:

| | AC | CA | GNN-CA |
|---|---|---|---|
| objective | discounted, γ = 0.99 | average reward | average reward |
| TD error | r + γV(s′) − V(s) | r − L + V(s′) − V(s) | r − L + V(s′) − V(s) |
| fast recursion | critic (exp 0.55) | actor and L (exp 0.55) | actor and L (exp 0.55) |
| slow recursion | actor (exp 0.75) | critic (exp 0.75) | critic (exp 0.75) |
| networks | separate MLP actor, MLP critic | separate MLP actor, MLP critic | separate graph actor, graph critic (2 residual GCN layers on env.edge_index) |

These settings are identical to PPO: 11 features, hidden (128, 128) tanh, masking, reward clip 50, 720-step rollout
(one episode), 500 updates, GAE λ = 0.95, 4 epochs × 64-row minibatches, clip 0.2, entropy 0.01, gradient-norm
clip 0.5, value-loss scaling, advantage normalisation over eligible rows, and greedy evaluation.

The step sizes are lr0/(⌊k/25⌋+1)^exponent, where k is the update index and lr0 = 3e-4 for both networks.

Report it as: "two-timescale actor-critic and critic-actor with neural function approximation, trained with batch
rollouts, GAE and a clipped policy update (the PPO-AC / PPO-CA construction of Panda & Bhatnagar); the online TD(0)
versions of the algorithms collapsed to always-switch (Section X)."

## Commands (PowerShell, project root, `conda activate traffic`)

```
python -m pytest tests/test_advantages.py tests/test_twotimescale.py -q            # 11 tests, no SUMO
python -m twotimescale.train --algo ca --seed 9 --updates 500 --chunk_updates 10 --out runs/pilot_ca   # 10-episode pilot
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1                     # 9 runs: ac, ca, gnn_ca x seeds 0,1,2
Get-Content logs\ca_seed0.log -Tail 3                                            # progress
python -m twotimescale.test --run runs\ca_seed0                                  # 1 episode + greedy switch rate
powershell -ExecutionPolicy Bypass -File scripts\eval_all.ps1                    # evaluate all 5 algos on 4x4 + 3x3, tables
python scripts\compare_all.py --eval_dir eval_4x4                                # table only
```

To resume a run that died: `python -m twotimescale.train --algo ca --seed 0 --resume runs\ca_seed0\state_update<N>.pt`.

## Collapse and fixed-timer guard (new)

Every update, the trainer also scores the GREEDY policy on that episode's own states (no extra simulation):
* `greedy` is the greedy switch rate over eligible decisions. **1.000 means the always-switch collapse.**
* `timer` is the share of decisions not explained by elapsed green time. **0 means a fixed-time controller or
  always-switch**, and above 0 means the decision depends on queues and waiting.

After update 60 the trainer prints a WARNING if greedy > 0.97 or timer < 0.02. `python scripts/check_runs.py`
gives a verdict for all runs. Pilot reference values (greedy / timer): CA after 30 updates 0.74 / 0.47, AC after
50 updates 0.88 / 0.24, fixed-time 10 s 1.00 / 0.00.

## What to watch in the logs

* `switch|elig` is the share of eligible decisions that switch. **1.000 means the always-switch collapse.** PPO ends
  around 0.8 greedy.
* `wait/step` is the episode's mean waiting time. Always-switch scores about 98 and max-pressure about 82.
* `L` (CA and GNN-CA) is the average reward per junction per step. It should rise (become less negative) as the
  policy improves.
* `kl` is the approximate KL divergence per update. It should stay below about 0.02.
