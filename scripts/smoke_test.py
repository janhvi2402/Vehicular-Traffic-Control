"""
scripts/smoke_test.py -- Play button, a few minutes. Checks the FINAL code before the long runs:
unit tests, then a 2-episode (shortened) run of the new AC, CA and GNN-CA with an evaluation episode, and the wasted-vote check.
Uses runs/smoke_* folders (deleted and recreated each time; never touches the real runs).
"""
import os, shutil, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def run(*cmd):
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run([PY, *cmd], cwd=ROOT, check=True)


run("-m", "pytest", "-q", "tests/test_advantages.py", "tests/test_twotimescale.py")
if os.path.exists(os.path.join(ROOT, "tests", "test_gnn.py")):
    run("tests/test_gnn.py")
for algo in ("ac", "ca", "gnn_ca"):
    out = os.path.join("runs", f"smoke_{algo}")
    shutil.rmtree(os.path.join(ROOT, out), ignore_errors=True)
    run("-m", "twotimescale.train", "--algo", algo, "--seed", "0", "--updates", "2", "--horizon", "60",
        "--episode_seconds", "300", "--out", out)
    run("-m", "twotimescale.test", "--run", out, "--seed", "1000")
    lines = open(os.path.join(ROOT, out, "train_log.csv")).read().strip().splitlines()
    assert len(lines) == 3, f"{out}/train_log.csv should have a header + 2 rows"
run("scripts/count_wasted_votes.py", "--algo", "ca", "--checkpoint", "runs/smoke_ca/actor_final.pt")
print("\nSMOKE TEST PASSED (the numbers above come from 300 s episodes and mean nothing)")
