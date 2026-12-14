# Week 9: every open item of the last slide that can be run, in priority order. Resumable: stop with Ctrl+C at any time,
# run the same command again and finished runs (and finished learning-rate choices) are skipped.
# Run from the repo root, ONE copy at a time (all steps write the same runs.jsonl):
#   powershell -ExecutionPolicy Bypass -File tools\run_week9_finish.ps1
# Output also goes to logs\week9_finish.log. Times are estimates from the laptop's earlier runs.

$py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Path logs\week9_finish.log -Append | Out-Null

function Step($title, $cmdArgs) {
    Write-Host ""
    Write-Host "=== $title  ($(Get-Date -Format 'dd.MM HH:mm')) ==="
    & $py @cmdArgs
    if ($LASTEXITCODE -ne 0) { Write-Host "STOPPED: this step failed. Send me logs\week9_finish.log."; Stop-Transcript | Out-Null; exit 1 }
}

# Item 8: masked learning rate was at the top of the grid (0.01). Same rule (seed 0, P = 40, n = 10, validation loss), grid extended upwards.
# Separate folder, so the locked choice in results/week9 is not touched. About 20 minutes.
Step "1/9 masked lr above the grid (0.01, 0.03, 0.1)" @("tools/week9_naive.py","--tune","--approved","--conditions","masked_sign","--lr-grid","0.01","0.03","0.1","--out","results/week9_lrcheck")

# Item 4: the middle rungs of the ladder. Learning rate tuned with the same rule and grid as every other condition. About 2 hours.
Step "2/9 ladder: learning rates" @("tools/week9_naive.py","--tune","--approved","--conditions","random_sign","random_free","degree_sign","degree_free")

# Item 4: the ladder runs, n = 10, P = 40 and 80, 10 seeds. About 10 hours.
Step "3/9 ladder: random and degree-preserving masks, with and without sign" @("tools/week9_naive.py","--approved","--conditions","random_sign","random_free","degree_sign","degree_free","--seeds","10","--P","40","80","--n","10")

# Item 7: rho and curves at more cells (seeds 0-2). About 1.5 hours.
Step "4/9 rho at P = 80, 320 (n = 10) and P = 40 (n = 30)" @("tools/week9_naive.py","--approved","--conditions","masked_sign","--seeds","3","--P","80","320","--n","10","--out","results/week9_curves")
Step "4/9 (cont.)" @("tools/week9_naive.py","--approved","--conditions","masked_sign","--seeds","3","--P","40","--n","30","--out","results/week9_curves")

# Item 4: the sign-free true mask on the rest of the n = 10 grid. About 4.5 hours.
Step "5/9 sign-free true mask at P = 10, 20, 160, 320" @("tools/week9_naive.py","--approved","--conditions","masked_free","--seeds","10","--P","10","20","160","320","--n","10")

# Item 1: equal-unit dense control, seeds 3-9. About 7 hours.
Step "6/9 equal-unit dense to 10 seeds" @("tools/week9_naive.py","--approved","--conditions","dense_units","--seeds","10","--P","40","80","--n","1","3","10")

# Item 3: n = 30 to 10 seeds at the small P. About 2.5 hours.
Step "7/9 n = 30 at P = 10, 20 to 10 seeds" @("tools/week9_naive.py","--approved","--conditions","masked_sign","dense_params","--seeds","10","--P","10","20","--n","30")

# Item 2: n = 100 at P = 40 and 80 (3 seeds). About 10 hours.
Step "8/9 n = 100 at P = 40, 80" @("tools/week9_naive.py","--approved","--conditions","masked_sign","dense_params","--seeds","3","--P","40","80","--n","100")

# Item 3: n = 30 to 10 seeds at the large P. About 13 hours.
Step "9/9 n = 30 at P = 160, 320 to 10 seeds" @("tools/week9_naive.py","--approved","--conditions","masked_sign","dense_params","--seeds","10","--P","160","320","--n","30")

Step "figures and tables" @("tools/week9_figures.py")
Step "rerun check and rho" @("tools/check_curves.py")
Write-Host ""
Write-Host "ALL DONE $(Get-Date -Format 'dd.MM HH:mm'). Tell Claude: it updates the notebook, README and numbers, then you run tools\commit_week9_final.ps1."
Stop-Transcript | Out-Null
