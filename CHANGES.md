# Final AC / CA / GNN-CA code (10 Dec)

## Untouched (byte-identical to your uploads, checked with cmp)
environment/grid_env.py (environment and queue_wait reward), environment/eligibility.py, environment/seeds.py,
environment/eval_protocol.py, environment/eval_common.py (baselines, metrics), environment/online_trainer.py,
ppo/*, dqn/*, gnn/*, ca/*, ac/*.
So DQN and PPO need no retraining, and all five algorithms are trained and evaluated on the same environment,
reward, masking, seeds, budget (500 episodes) and evaluation protocol.

## New (all in new files)
twotimescale/            the AC, CA and GNN-CA used in the final comparison (README.md inside explains the method)
  trainer.py             batch rollouts + GAE + clipped actor; separate actor/critic, two step-size timescales;
                         average-reward TD error r - L + V(s') - V(s) with one L per junction for CA / GNN-CA;
                         greedy switch rate + timer score logged every update, WARNING after update 60 if collapsed
  gnn_networks.py        thin adapter around YOUR gnn/network.py (batched input, no logit cap)
tests/test_advantages.py, tests/test_twotimescale.py   12 tests
scripts/run_all.ps1      trains ac, ca, gnn_ca x seeds 0,1,2 (moves the old online runs to runs_online/ first)
scripts/check_runs.py    health verdict per run: adaptive / always-switch / fixed timer
scripts/eval_all.ps1     evaluates DQN, PPO, AC, CA, GNN-CA on 4x4 and 3x3, then builds the tables
scripts/compare_all.py   the comparison table (mean +- std over the 3 training seeds)

## Runs
runs/ac_seed{0,1,2}, runs/ca_seed{0,1,2}, runs/gnn_ca_seed{0,1,2}   (new)
runs_online/ac_seed*, runs_online/ca_seed*                           (old online runs, negative result)

## Scripts and diagnostics updated for the new runs (10 Dec, 21:00)
Every pipeline script now includes GNN-CA (gnn_ca) and loads the new AC / CA / GNN-CA runs through twotimescale/
(old online runs, which have no "gae_lambda" in config.json, still load the old way):
  diagnostics/diag_common.py (load_policy), compare_algorithms.py, analyze_switching_behavior.py,
  plot_switch_timing.py, plot_congestion_timeseries.py
  scripts/run_eval.py, make_results_table.py, make_topology_plot.py, plot_training_curves.py, compute_objective_J.py,
  make_all_figures.py, make_fixed_time_figures.py, check_matched_budget.py, check_switch_rate.py, smoke_test.py (rewritten)
Bug fixed: diagnostics/analyze_switching_behavior.py never filled the counts for its error bars and crashed for every
algorithm (ValueError: yerr shape (0,)).
New: scripts/tidy_project.ps1 (moves pilots / smoke runs / old online runs / obsolete scripts out of the way; deletes nothing).
Tested end to end here: train -> run_eval (4x4 + 3x3, incl. GNN-CA on 3x3) -> compare_algorithms, make_results_table,
plot_training_curves, compute_objective_J, all three diagnostics, check_matched_budget, check_runs.
