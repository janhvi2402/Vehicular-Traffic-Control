# scripts/run_all.ps1 -- start the 9 matched training runs (AC, CA, GNN-CA x seeds 0,1,2) in parallel.
# Run from the project root in the "traffic" conda env:
#     conda activate traffic
#     powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
# Each run uses 1 torch thread + 1 SUMO process, so 9 runs fit on 16 cores. Logs: logs\<algo>_seed<N>.log
# Progress:   Get-Content logs\ca_seed0.log -Tail 3
# If a run dies, continue it:  python -m twotimescale.train --algo ca --seed 0 --resume runs\ca_seed0\state_update<N>.pt

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
New-Item -ItemType Directory -Force -Path logs | Out-Null

# old online one-step runs must not be overwritten: move them once
New-Item -ItemType Directory -Force -Path runs_online | Out-Null
foreach ($a in @("ac", "ca")) { foreach ($s in 0, 1, 2) {
    $d = "runs\${a}_seed$s"
    # old online runs have no "gae_lambda" in config.json; the new rollout runs do
    if ((Test-Path "$d\config.json") -and -not (Select-String -Path "$d\config.json" -Pattern "gae_lambda" -Quiet)) {
        Move-Item $d "runs_online\${a}_seed$s"; Write-Host "moved old online run $d -> runs_online\" } } }

foreach ($a in @("ac", "ca", "gnn_ca")) {
    foreach ($s in 0, 1, 2) {
        $log = "logs\${a}_seed$s.log"
        Start-Process -NoNewWindow -FilePath "python" `
            -ArgumentList "-u", "-m", "twotimescale.train", "--algo", $a, "--seed", "$s" `
            -RedirectStandardOutput $log -RedirectStandardError "logs\${a}_seed$s.err"
        Write-Host "started $a seed $s -> $log"
    }
}
