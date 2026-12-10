"""
gnn/train.py
============
Trains the graph critic-actor (gnn/agent.py) with the shared online trainer (environment/online_trainer.py): same seeds, masking, reward,
reward clip, truncation handling, budget and logging as DQN, PPO, AC and CA.

    python -m gnn.train --seed 0                       # -> runs/gnn_seed0/ (500 episodes = 360,000 env steps)
    python -m gnn.train --seed 9 --episodes 2 --out runs/smoke_gnn
Or press Play (edit DEFAULT_SEED).
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from environment.online_trainer import cli_run  # noqa: E402
from gnn.config import GNNCAConfig  # noqa: E402
from gnn.agent import GNNCAAgent  # noqa: E402

DEFAULT_SEED = 0                 # Play button: EDIT THIS to train another seed (output folder follows: runs/gnn_seed<N>)
DEFAULT_TOTAL_EPISODES = 500     # must equal dqn / ppo / ac / ca


if __name__ == "__main__":
    cli_run("gnn", GNNCAConfig, GNNCAAgent, PROJECT_ROOT, default_seed=DEFAULT_SEED, default_episodes=DEFAULT_TOTAL_EPISODES)
