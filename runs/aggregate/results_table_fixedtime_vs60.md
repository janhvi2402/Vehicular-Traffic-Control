### 4x4 grid  (90 s plan (main 40/side 40), 60 s plan (main 30/side 20); algorithms: mean ± std over dqn: 3, ppo: 3, ac: 3, ca: 3, gnn_ca: 3 training seeds)

| Policy | Waiting time (veh*s, per-step mean) | Wait per vehicle (s) | Queue length (veh) | Throughput (veh) | Phase changes / junction / episode | Teleports / episode | Improvement vs Fixed-time 60 s: Waiting time (%) | Improvement vs Fixed-time 60 s: Wait per vehicle (%) | Improvement vs Fixed-time 60 s: Queue length (%) |
|---|---|---|---|---|---|---|---|---|---|
| Random | 244.53 (±7.40, eval eps) | 27.89 (±0.33, eval eps) | 26.73 (±0.35, eval eps) | 3770.20 (±3.49, eval eps) | 179.34 | 0.00 (±0.00, eval eps) | 31.0 | 17.8 | 21.4 |
| Fixed 10 s (tuned) | 98.80 (±0.74, eval eps) | 20.52 (±0.12, eval eps) | 18.36 (±0.12, eval eps) | 3781.40 (±3.26, eval eps) | 240.00 | 0.00 (±0.00, eval eps) | 72.1 | 39.5 | 46.0 |
| Fixed-time 60 s | 354.14 (±4.15, eval eps) | 33.91 (±0.26, eval eps) | 34.00 (±0.28, eval eps) | 3754.20 (±3.92, eval eps) | 120.00 | 0.00 (±0.00, eval eps) | 0.0 | -0.0 | 0.0 |
| Max-pressure | 82.25 (±1.41, eval eps) | 18.72 (±0.17, eval eps) | 16.26 (±0.18, eval eps) | 3779.70 (±3.63, eval eps) | 206.61 | 0.00 (±0.00, eval eps) | 76.8 | 44.8 | 52.2 |
| DQN | 82.78 ± 0.48 | 18.82 ± 0.07 | 16.36 ± 0.06 | 3780.57 ± 0.49 | 205.37 ± 0.58 | 0.00 ± 0.00 | 76.6 ± 0.1 | 44.5 ± 0.2 | 51.9 ± 0.2 |
| PPO | 85.17 ± 0.49 | 19.01 ± 0.07 | 16.51 ± 0.08 | 3781.53 ± 0.50 | 222.84 ± 2.87 | 0.00 ± 0.00 | 76.0 ± 0.1 | 43.9 ± 0.2 | 51.5 ± 0.2 |
| AC | 85.06 ± 0.45 | 19.00 ± 0.10 | 16.54 ± 0.11 | 3779.77 ± 0.32 | 207.55 ± 0.38 | 0.00 ± 0.00 | 76.0 ± 0.1 | 44.0 ± 0.3 | 51.4 ± 0.3 |
| CA | 85.12 ± 0.42 | 19.00 ± 0.04 | 16.53 ± 0.04 | 3781.03 ± 0.55 | 207.43 ± 0.38 | 0.00 ± 0.00 | 76.0 ± 0.1 | 44.0 ± 0.1 | 51.4 ± 0.1 |
| GNN-CA | 86.06 ± 1.85 | 18.88 ± 0.23 | 16.39 ± 0.26 | 3783.13 ± 1.91 | 232.77 ± 11.57 | 0.00 ± 0.00 | 75.7 ± 0.5 | 44.3 ± 0.7 | 51.8 ± 0.8 |

### 3x3 grid  (90 s plan (main 40/side 40), 60 s plan (main 30/side 20); algorithms: mean ± std over dqn: 3, ppo: 3, ac: 3, ca: 3, gnn_ca: 3 training seeds)

| Policy | Waiting time (veh*s, per-step mean) | Wait per vehicle (s) | Queue length (veh) | Throughput (veh) | Phase changes / junction / episode | Teleports / episode | Improvement vs Fixed-time 60 s: Waiting time (%) | Improvement vs Fixed-time 60 s: Wait per vehicle (%) | Improvement vs Fixed-time 60 s: Queue length (%) |
|---|---|---|---|---|---|---|---|---|---|
| Random | 230.80 (±8.43, eval eps) | 24.89 (±0.31, eval eps) | 24.83 (±0.40, eval eps) | 3872.70 (±4.73, eval eps) | 180.14 | 0.00 (±0.00, eval eps) | 34.6 | 17.2 | 19.7 |
| Fixed 10 s (tuned) | 99.01 (±1.24, eval eps) | 18.50 (±0.15, eval eps) | 17.45 (±0.16, eval eps) | 3879.60 (±2.80, eval eps) | 240.00 | 0.00 (±0.00, eval eps) | 72.0 | 38.5 | 43.6 |
| Fixed-time 60 s | 353.14 (±6.46, eval eps) | 30.07 (±0.28, eval eps) | 30.92 (±0.30, eval eps) | 3868.30 (±2.19, eval eps) | 120.00 | 0.00 (±0.00, eval eps) | -0.0 | 0.0 | -0.0 |
| Max-pressure | 89.16 (±1.42, eval eps) | 17.38 (±0.16, eval eps) | 16.10 (±0.19, eval eps) | 3881.90 (±3.21, eval eps) | 223.39 | 0.00 (±0.00, eval eps) | 74.8 | 42.2 | 47.9 |
| DQN | 87.82 ± 0.64 | 17.26 ± 0.07 | 15.99 ± 0.07 | 3882.43 ± 0.80 | 221.39 ± 0.76 | 0.00 ± 0.00 | 75.1 ± 0.2 | 42.6 ± 0.2 | 48.3 ± 0.2 |
| PPO | 156.94 ± 114.71 | 19.07 ± 2.78 | 18.14 ± 3.35 | 3878.37 ± 7.46 | 228.91 ± 4.35 | 0.00 ± 0.00 | 55.6 ± 32.5 | 36.6 ± 9.3 | 41.3 ± 10.8 |
| AC | 92.96 ± 0.31 | 17.69 ± 0.03 | 16.47 ± 0.04 | 3881.43 ± 1.76 | 225.78 ± 0.40 | 0.00 ± 0.00 | 73.7 ± 0.1 | 41.2 ± 0.1 | 46.7 ± 0.1 |
| CA | 93.56 ± 0.72 | 17.77 ± 0.07 | 16.53 ± 0.07 | 3881.70 ± 1.31 | 225.92 ± 0.31 | 0.00 ± 0.00 | 73.5 ± 0.2 | 40.9 ± 0.2 | 46.5 ± 0.2 |
| GNN-CA | 92.27 ± 0.71 | 17.62 ± 0.12 | 16.35 ± 0.14 | 3884.17 ± 2.27 | 236.53 ± 4.96 | 0.00 ± 0.00 | 73.9 ± 0.2 | 41.4 ± 0.4 | 47.1 ± 0.5 |

Notes: waiting time is the sum of SUMO per-vehicle waiting time over all incoming lanes (default 100 s memory), averaged over steps; wait per vehicle counts only completed trips; baselines are deterministic given the evaluation seeds.
