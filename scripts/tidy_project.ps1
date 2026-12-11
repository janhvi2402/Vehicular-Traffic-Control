# scripts/tidy_project.ps1 -- MOVES (never deletes) everything the final comparison does not use out of runs/ and scripts/.
#     powershell -ExecutionPolicy Bypass -File scripts\tidy_project.ps1
# Why: several scripts scan runs\*\eval_* and runs\*_seed* (check_baseline_consistency, switching_report, compare tables);
# pilot / smoke folders with their own eval_ results would be mixed into the final numbers or flagged as mismatches.
# Nothing is lost: delete runs_archive\ yourself AFTER the report is submitted, if you want the disk space.

New-Item -ItemType Directory -Force -Path runs_archive, runs_online, scripts\_archive | Out-Null

# 1) old online AC / CA runs (no "gae_lambda" in config.json) -> runs_online\  (the documented negative result)
foreach ($a in @("ac", "ca", "gnn")) { foreach ($d in Get-ChildItem runs -Directory -Filter "${a}_seed*" -ErrorAction SilentlyContinue) {
    $cfg = Join-Path $d.FullName "config.json"
    if (-not ((Test-Path $cfg) -and (Select-String -Path $cfg -Pattern "gae_lambda" -Quiet))) {
        Move-Item $d.FullName (Join-Path "runs_online" $d.Name); Write-Host "runs_online  <- $($d.Name)" } } }

# 2) pilots, smoke tests and other experiments -> runs_archive\
foreach ($pat in @("pilot*", "smoke*", "*test*")) { foreach ($d in Get-ChildItem runs -Directory -Filter $pat -ErrorAction SilentlyContinue) {
    Move-Item $d.FullName (Join-Path "runs_archive" $d.Name); Write-Host "runs_archive <- $($d.Name)" } }

# 3) scripts that only served the old online AC / CA -> scripts\_archive\
foreach ($f in @("pilot_actor.py", "summarize_pilots.py", "pilot_reward.py", "check_critic_values.py", "check_configs.py", "switch_cost_probe.py")) {
    if (Test-Path "scripts\$f") { Move-Item "scripts\$f" "scripts\_archive\$f" -Force; Write-Host "scripts\_archive <- $f" } }

Write-Host "`nKept in runs\ (needed for the final comparison):"
Get-ChildItem runs | ForEach-Object { Write-Host "  $($_.Name)" }
