### 4x4 grid  (fixed-time baseline: 10.0 s; algorithms: mean � std over dqn: 3, ppo: 3, ac: 3, ca: 3, gnn_ca: 3 training seeds)

| Policy | Waiting time (veh*s, per-step mean) | Wait per vehicle (s) | Queue length (veh) | Throughput (veh) | Phase changes / junction / episode | Teleports / episode | Improvement vs Fixed 10 s (tuned): Waiting time (%) | Improvement vs Fixed 10 s (tuned): Wait per vehicle (%) | Improvement vs Fixed 10 s (tuned): Queue length (%) |
|---|---|---|---|---|---|---|---|---|---|
| Random | 244.53 (�7.40, eval eps) | 27.89 (�0.33, eval eps) | 26.73 (�0.35, eval eps) | 3770.20 (�3.49, eval eps) | 179.34 | 0.00 (�0.00, eval eps) | -147.5 | -35.9 | -45.5 |
| Fixed 10 s (tuned) | 98.80 (�0.74, eval eps) | 20.52 (�0.12, eval eps) | 18.36 (�0.12, eval eps) | 3781.40 (�3.26, eval eps) | 240.00 | 0.00 (�0.00, eval eps) | 0.0 | 0.0 | 0.0 |
| Max-pressure | 82.25 (�1.41, eval eps) | 18.72 (�0.17, eval eps) | 16.26 (�0.18, eval eps) | 3779.70 (�3.63, eval eps) | 206.61 | 0.00 (�0.00, eval eps) | 16.8 | 8.8 | 11.4 |
| DQN | 82.78 � 0.48 | 18.82 � 0.07 | 16.36 � 0.06 | 3780.57 � 0.49 | 205.37 � 0.58 | 0.00 � 0.00 | 16.2 � 0.5 | 8.3 � 0.3 | 10.9 � 0.3 |
| PPO | 85.17 � 0.49 | 19.01 � 0.07 | 16.51 � 0.08 | 3781.53 � 0.50 | 222.84 � 2.87 | 0.00 � 0.00 | 13.8 � 0.5 | 7.4 � 0.3 | 10.1 � 0.4 |
| AC | 85.06 � 0.45 | 19.00 � 0.10 | 16.54 � 0.11 | 3779.77 � 0.32 | 207.55 � 0.38 | 0.00 � 0.00 | 13.9 � 0.5 | 7.4 � 0.5 | 9.9 � 0.6 |
| CA | 85.12 � 0.42 | 19.00 � 0.04 | 16.53 � 0.04 | 3781.03 � 0.55 | 207.43 � 0.38 | 0.00 � 0.00 | 13.8 � 0.4 | 7.4 � 0.2 | 10.0 � 0.2 |
| GNN-CA | 86.06 � 1.85 | 18.88 � 0.23 | 16.39 � 0.26 | 3783.13 � 1.91 | 232.77 � 11.57 | 0.00 � 0.00 | 12.9 � 1.9 | 8.0 � 1.1 | 10.7 � 1.4 |

### 3x3 grid  (fixed-time baseline: 10.0 s; algorithms: mean � std over dqn: 3, ppo: 3, ac: 3, ca: 3, gnn_ca: 3 training seeds)

| Policy | Waiting time (veh*s, per-step mean) | Wait per vehicle (s) | Queue length (veh) | Throughput (veh) | Phase changes / junction / episode | Teleports / episode | Improvement vs Fixed 10 s (tuned): Waiting time (%) | Improvement vs Fixed 10 s (tuned): Wait per vehicle (%) | Improvement vs Fixed 10 s (tuned): Queue length (%) |
|---|---|---|---|---|---|---|---|---|---|
| Random | 230.80 (�8.43, eval eps) | 24.89 (�0.31, eval eps) | 24.83 (�0.40, eval eps) | 3872.70 (�4.73, eval eps) | 180.14 | 0.00 (�0.00, eval eps) | -133.1 | -34.6 | -42.3 |
| Fixed 10 s (tuned) | 99.01 (�1.24, eval eps) | 18.50 (�0.15, eval eps) | 17.45 (�0.16, eval eps) | 3879.60 (�2.80, eval eps) | 240.00 | 0.00 (�0.00, eval eps) | 0.0 | 0.0 | 0.0 |
| Max-pressure | 89.16 (�1.42, eval eps) | 17.38 (�0.16, eval eps) | 16.10 (�0.19, eval eps) | 3881.90 (�3.21, eval eps) | 223.39 | 0.00 (�0.00, eval eps) | 10.0 | 6.1 | 7.8 |
| DQN | 87.82 � 0.64 | 17.26 � 0.07 | 15.99 � 0.07 | 3882.43 � 0.80 | 221.39 � 0.76 | 0.00 � 0.00 | 11.3 � 0.6 | 6.7 � 0.4 | 8.4 � 0.4 |
| PPO | 156.94 � 114.71 | 19.07 � 2.78 | 18.14 � 3.35 | 3878.37 � 7.46 | 228.91 � 4.35 | 0.00 � 0.00 | -58.5 � 115.9 | -3.1 � 15.0 | -3.9 � 19.2 |
| AC | 92.96 � 0.31 | 17.69 � 0.03 | 16.47 � 0.04 | 3881.43 � 1.76 | 225.78 � 0.40 | 0.00 � 0.00 | 6.1 � 0.3 | 4.4 � 0.2 | 5.6 � 0.2 |
| CA | 93.56 � 0.72 | 17.77 � 0.07 | 16.53 � 0.07 | 3881.70 � 1.31 | 225.92 � 0.31 | 0.00 � 0.00 | 5.5 � 0.7 | 4.0 � 0.4 | 5.2 � 0.4 |
| GNN-CA | 92.27 � 0.71 | 17.62 � 0.12 | 16.35 � 0.14 | 3884.17 � 2.27 | 236.53 � 4.96 | 0.00 � 0.00 | 6.8 � 0.7 | 4.8 � 0.7 | 6.3 � 0.8 |

Notes: waiting time is the sum of SUMO per-vehicle waiting time over all incoming lanes (default 100 s memory), averaged over steps; wait per vehicle counts only completed trips; baselines are deterministic given the evaluation seeds.
