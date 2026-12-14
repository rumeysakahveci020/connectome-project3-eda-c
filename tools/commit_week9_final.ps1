# Week 9, final: commit the runs, notebook, figures, tables and README, then move the week9 tag to this commit.
# Run from the repo root: powershell -ExecutionPolicy Bypass -File tools\commit_week9_final.ps1

$py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "1/3 Check that the notebook runs from start to end"
& $py -m jupyter nbconvert --to notebook --execute --inplace notebooks/week9_naive.ipynb
if ($LASTEXITCODE -ne 0) { Write-Host "Notebook failed, nothing committed."; exit 1 }

Write-Host "2/3 Commit and push"
git add README.md notebooks/week9_naive.ipynb tools/week9_naive.py tools/week9_figures.py tools/commit_week9_final.ps1 tools/run_week9_finish.ps1 figures/week9 results/week9 results/week9_curves tools/run_lr_checks.ps1
if (Test-Path results/week9_lrcheck) { git add results/week9_lrcheck }
if (Test-Path results/week9_lr_degree) { git add results/week9_lr_degree }
git commit -m "week9: open items of the last slide (ladder, lr check, rho cells, more seeds); notebook, figures, README"
git push

Write-Host "3/3 Move tag week9"
git tag -f week9
git push origin week9 --force
git log --oneline -1 week9
