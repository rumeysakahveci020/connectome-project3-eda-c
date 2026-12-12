# Week 9, final: commit the updated notebook, figures, tables and README, then move the week9 tag to this commit.
# Run from the repo root: powershell -ExecutionPolicy Bypass -File tools\commit_week9_final.ps1

Write-Host "1/3 Check that the notebook runs from start to end"
jupyter nbconvert --to notebook --execute --inplace notebooks/week9_naive.ipynb
if ($LASTEXITCODE -ne 0) { Write-Host "Notebook failed, nothing committed."; exit 1 }

Write-Host "2/3 Commit and push"
git add README.md notebooks/week9_naive.ipynb tools/week9_figures.py tools/commit_week9_final.ps1 figures/week9 results/week9/tables
git commit -m "week9: notebook, figures, tables and README on all 1,028 runs"
git push

Write-Host "3/3 Move tag week9"
git tag -f week9
git push origin week9 --force
git log --oneline -1 week9
