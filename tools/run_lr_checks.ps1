# Two learning-rate checks for male CNS (about 3 hours, 40 runs). Run AFTER step 8 of run_week9_finish.ps1:
# when "=== 9/9" appears, press Ctrl+C, run this, then run run_week9_finish.ps1 again (step 9 resumes).
#   powershell -ExecutionPolicy Bypass -File tools\run_lr_checks.ps1
# Separate result folders, so results/week9 (the locked runs) is not touched. Resumable like the main script.

$py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
New-Item -ItemType Directory -Force logs | Out-Null
Start-Transcript -Path logs\lr_checks.log -Append | Out-Null

function Step($title, $cmdArgs) {
    Write-Host ""
    Write-Host "=== $title  ($(Get-Date -Format 'dd.MM HH:mm')) ==="
    & $py @cmdArgs
    if ($LASTEXITCODE -ne 0) { Write-Host "STOPPED: this step failed. Send me logs\lr_checks.log."; Stop-Transcript | Out-Null; exit 1 }
}

# Check 1: masked + sign in male CNS with lr 0.03 (the extended grid chose 0.03 over 0.01; see results/week9_lrcheck/lr_scores.json).
# lr_choice.json in that folder already holds malecns/masked_sign = 0.03. About 1.7 hours.
Step "1/2 male CNS masked_sign with lr 0.03 (n = 10, P = 40, 80, 10 seeds)" @("tools/week9_naive.py","--approved","--datasets","malecns","--conditions","masked_sign","--seeds","10","--P","40","80","--n","10","--out","results/week9_lrcheck")

# Check 2: degree-preserving + sign in male CNS with lr 0.01, the rate every other rung uses (the tuning chose 0.001). About 1.4 hours.
New-Item -ItemType Directory -Force results\week9_lr_degree | Out-Null
if (-not (Test-Path results\week9_lr_degree\lr_choice.json)) { Set-Content -Path results\week9_lr_degree\lr_choice.json -Value '{"malecns/degree_sign": 0.01}' -Encoding Ascii }
Step "2/2 male CNS degree_sign with lr 0.01 (n = 10, P = 40, 80, 10 seeds)" @("tools/week9_naive.py","--approved","--datasets","malecns","--conditions","degree_sign","--seeds","10","--P","40","80","--n","10","--out","results/week9_lr_degree")

Write-Host ""
Write-Host "LR CHECKS DONE $(Get-Date -Format 'dd.MM HH:mm'). Now run tools\run_week9_finish.ps1 again for step 9."
Stop-Transcript | Out-Null
