# scripts/eval_all.ps1 -- evaluate every finished run on 4x4 and 3x3 with the shared protocol, then build the tables.
#     powershell -ExecutionPolicy Bypass -File scripts\eval_all.ps1
# Runs evaluations in parallel (one process per run and network). DQN/PPO use their own evaluate.py
# (same protocol, environment/eval_protocol.py baselines). Fixed-cycle is fixed at 10 s (the sweep winner) so all
# runs skip the sweep and use the same baseline.

$env:OMP_NUM_THREADS = "1"
New-Item -ItemType Directory -Force -Path logs | Out-Null
$procs = @()
foreach ($s in 0, 1, 2) {
    foreach ($net in @("4x4", "3x3")) {
        if ($net -eq "4x4") { $nf = "sumo_4x4_network\grid4x4.net.xml"; $rf = "sumo_4x4_network\routes.rou.xml" }
        else { $nf = "sumo_3x3_network\grid3x3.net.xml"; $rf = "sumo_3x3_network\routes3x3.rou.xml" }
        foreach ($a in @("ac", "ca", "gnn_ca")) {
            if (Test-Path "runs\${a}_seed$s\actor_final.pt") {
                $procs += Start-Process -PassThru -NoNewWindow -FilePath "python" -ArgumentList "-u", "-m", "twotimescale.evaluate",
                    "--run", "runs\${a}_seed$s", "--network", $net, "--fixed_cycle_seconds", "10" `
                    -RedirectStandardOutput "logs\eval_${a}_seed${s}_$net.log" -RedirectStandardError "logs\eval_${a}_seed${s}_$net.err"
            }
        }
        if (Test-Path "runs\dqn_seed$s\qnet_final.pt") {
            $procs += Start-Process -PassThru -NoNewWindow -FilePath "python" -ArgumentList "-u", "-m", "dqn.evaluate",
                "--checkpoint", "runs\dqn_seed$s\qnet_final.pt", "--net_file", $nf, "--route_file", $rf,
                "--out", "runs\dqn_seed$s\eval_$net", "--fixed_cycle_seconds", "10" `
                -RedirectStandardOutput "logs\eval_dqn_seed${s}_$net.log" -RedirectStandardError "logs\eval_dqn_seed${s}_$net.err"
        }
        if (Test-Path "runs\ppo_seed$s\actor_critic_final.pt") {
            $procs += Start-Process -PassThru -NoNewWindow -FilePath "python" -ArgumentList "-u", "-m", "ppo.evaluate",
                "--checkpoint", "runs\ppo_seed$s\actor_critic_final.pt", "--net_file", $nf, "--route_file", $rf,
                "--out", "runs\ppo_seed$s\eval_$net", "--fixed_cycle_seconds", "10" `
                -RedirectStandardOutput "logs\eval_ppo_seed${s}_$net.log" -RedirectStandardError "logs\eval_ppo_seed${s}_$net.err"
        }
        # keep at most 14 evaluations running at once
        while (($procs | Where-Object { -not $_.HasExited }).Count -ge 14) { Start-Sleep 20 }
    }
}
$procs | Wait-Process
python scripts\compare_all.py --eval_dir eval_4x4
python scripts\compare_all.py --eval_dir eval_3x3
