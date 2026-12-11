"""
twotimescale/train.py -- train AC, CA or GNN-CA (see twotimescale/config.py and trainer.py).

    python -m twotimescale.train --algo ac     --seed 0      -> runs/ac_seed0/      (500 updates = 500 episodes)
    python -m twotimescale.train --algo ca     --seed 0      -> runs/ca_seed0/
    python -m twotimescale.train --algo gnn_ca --seed 0      -> runs/gnn_ca_seed0/
    python -m twotimescale.train --algo ca --seed 9 --updates 10 --out runs/pilot_ca     (pilot)
    python -m twotimescale.train --algo ca --seed 0 --resume runs/ca_seed0/state_update100.pt   (continue a run)

The old online one-step runs live in runs/ac_seed*, runs/ca_seed* from before: MOVE them to runs_online/ first
(this script refuses to overwrite a folder that already holds actor_final.pt).
"""
from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from twotimescale.config import TwoTimescaleConfig  # noqa: E402
from twotimescale.trainer import train  # noqa: E402

DEFAULT_ALGO = "ca"      # Play button: edit these two
DEFAULT_SEED = 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ac", "ca", "gnn_ca"], default=DEFAULT_ALGO)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--net_file", default=os.path.join(PROJECT_ROOT, "sumo_4x4_network", "grid4x4.net.xml"))
    p.add_argument("--route_file", default=os.path.join(PROJECT_ROOT, "sumo_4x4_network", "routes.rou.xml"))
    p.add_argument("--out", default=None, help="default runs/<algo>_seed<seed>")
    p.add_argument("--updates", type=int, default=None, help="total updates (default 500 = matched budget)")
    p.add_argument("--chunk_updates", type=int, default=None, help="stop after this many updates (resume later)")
    p.add_argument("--resume", default=None, help="state_update<N>.pt or state_latest.pt")
    p.add_argument("--horizon", type=int, default=None, help="SMOKE TESTS ONLY (default 720 = one episode)")
    p.add_argument("--episode_seconds", type=int, default=None, help="SMOKE TESTS ONLY")
    p.add_argument("--gui", action="store_true")
    args, _ = p.parse_known_args()

    cfg = TwoTimescaleConfig(algo=args.algo, seed=args.seed)
    if args.updates is not None:
        cfg.total_updates = args.updates
    if args.horizon is not None:
        cfg.horizon = args.horizon
    if args.episode_seconds is not None:
        cfg.episode_seconds = args.episode_seconds
    if cfg.horizon * cfg.decision_interval != cfg.episode_seconds:
        print(f"NOTE: horizon {cfg.horizon} x {cfg.decision_interval}s != episode_seconds {cfg.episode_seconds}: "
              f"rollouts are not aligned with episodes (fine for smoke tests, not for reported runs)")
    out = args.out or os.path.join(PROJECT_ROOT, "runs", f"{args.algo}_seed{args.seed}")
    if not args.resume and os.path.exists(os.path.join(out, "actor_final.pt")):
        sys.exit(f"STOP: {out} already holds a finished run (actor_final.pt). Move it (e.g. to runs_online/) or pass --out.")
    train(cfg, args.net_file, args.route_file, out, use_gui=args.gui, resume_from=args.resume,
          chunk_updates=args.chunk_updates)


if __name__ == "__main__":
    main()
