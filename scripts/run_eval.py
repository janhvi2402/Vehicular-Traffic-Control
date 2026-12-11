"""
scripts/run_eval.py  -- replaces run_matched_eval.sh so it runs from the VS Code Play button.
Evaluates every (algo, train seed) in RUNS on the trained 4x4 grid and the unseen 3x3 grid. EDIT the block below.
Output: runs/<algo>_seed<N>/eval_4x4/ and eval_3x3/  (read by diagnostics/compare_algorithms.py).
"""
import glob, hashlib, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from environment.sumo_info import stamp_summary
# ------------------------------- EDIT ------------------------------- #
ALGOS = os.environ.get("EVAL_ALGOS", "dqn,ppo,ac,ca,gnn_ca").split(",")     # env vars let you launch one process per seed/algorithm in parallel
SEEDS = [int(x) for x in os.environ.get("EVAL_SEEDS", "0,1,2").split(",")]   # e.g. EVAL_SEEDS=1 python scripts/run_eval.py
EPISODES = 10                    # evaluation episodes (seeds 1000..)
CYCLE_4X4 = "auto"               # "auto" = read the tuned value from runs/fixed_cycle_choice.json (run scripts/sweep_fixed_cycle.py first)
CYCLE_3X3 = "auto"               # or put a number of seconds here to force it
# --------------------------------------------------------------------- #
CKPT = {"dqn": "qnet_final.pt", "ppo": "actor_critic_final.pt", "ac": "actor_final.pt", "ca": "actor_final.pt", "gnn_ca": "actor_final.pt"}

def first_existing(folder, patterns):
    for pat in patterns:
        hits = glob.glob(os.path.join(ROOT, folder, pat))
        if hits: return hits[0]
    sys.exit(f"ERROR: none of {patterns} found in {folder}/ -- check the real file names on disk.")

def _files_hash(*paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(open(p, "rb").read())
    return h.hexdigest()[:12]


def _resolve_cycle(tag, setting, net, route):
    if setting != "auto":
        return float(setting)
    choice_file = os.path.join(ROOT, "runs", "fixed_cycle_choice.json")
    if not os.path.exists(choice_file):
        sys.exit("ERROR: run scripts/sweep_fixed_cycle.py first (it tunes the fixed-cycle baseline once for all algorithms).")
    c = json.load(open(choice_file))[tag]
    if c["files_hash"] != _files_hash(net, route):
        sys.exit(f"ERROR: the {tag} network/route files changed since the sweep -- re-run scripts/sweep_fixed_cycle.py.")
    return float(c["chosen"])


NETS = {
    "4x4": (first_existing("sumo_4x4_network", ["grid4x4.net.xml", "grid4x4_net.xml"]),
            first_existing("sumo_4x4_network", ["routes.rou.xml", "routes_rou.xml"]), CYCLE_4X4),
    "3x3": (first_existing("sumo_3x3_network", ["grid3x3.net.xml", "grid3x3_net.xml"]),
            first_existing("sumo_3x3_network", ["routes3x3.rou.xml", "routes3x3_rou.xml"]), CYCLE_3X3),
}

NETS = {tag: (net, route, _resolve_cycle(tag, cyc, net, route)) for tag, (net, route, cyc) in NETS.items()}
print("fixed-cycle baseline used:", {t: v[2] for t, v in NETS.items()})

for algo in ALGOS:
    for seed in SEEDS:
        run_dir = os.path.join("runs", f"{algo}_seed{seed}")
        ckpt = os.path.join(ROOT, run_dir, CKPT[algo])
        if not os.path.exists(ckpt):
            print(f"SKIP {algo} seed {seed}: no checkpoint at {ckpt}"); continue
        for name, (net, route, cycle) in NETS.items():
            cfg_json = os.path.join(ROOT, run_dir, "config.json")
            # AC / CA trained by twotimescale/ have "algo" and "gae_lambda" in config.json (old online AC / CA have neither).
            # Only ac / ca / gnn_ca are ever routed there: dqn and ppo always use their own evaluate.py.
            cj = json.load(open(cfg_json)) if os.path.exists(cfg_json) else {}
            new_code = algo in ("ac", "ca", "gnn_ca") and cj.get("algo") == algo and "gae_lambda" in cj
            module = ["twotimescale.evaluate", "--run", os.path.join(ROOT, run_dir)] if (algo == "gnn_ca" or new_code) else [f"{algo}.evaluate"]
            cmd = [sys.executable, "-m", *module, "--checkpoint", ckpt, "--net_file", net, "--route_file", route,
                   "--episodes", str(EPISODES), "--out", os.path.join(ROOT, run_dir, f"eval_{name}")]
            if cycle is not None: cmd += ["--fixed_cycle_seconds", str(cycle)]
            print("\n$", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            _sp = os.path.join(ROOT, run_dir, f"eval_{name}", "summary.json")
            if os.path.exists(_sp):
                print("SUMO used:", stamp_summary(_sp)["version"], flush=True)
print("\nAll evaluations complete.")
