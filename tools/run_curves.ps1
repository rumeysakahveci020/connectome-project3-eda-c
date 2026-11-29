# rho and per-epoch learning curves. Re-runs seeds 0-2 at n = 10, P = 40 for the three conditions, both datasets (18 runs, about 1-2 h).
# The new training code also logs rho (share of the squared gradient on the coordinates the clipping zeroes), train loss and validation loss per epoch.
# Results go to results/week9_curves so the main runs.jsonl stays untouched. Resumable: Ctrl+C any time, run again.
# Run from the repo root: powershell -ExecutionPolicy Bypass -File tools\run_curves.ps1
New-Item -ItemType Directory -Force results\week9_curves | Out-Null
Copy-Item results\week9\lr_choice.json results\week9_curves\lr_choice.json -ErrorAction SilentlyContinue
python tools/week9_naive.py --approved --conditions masked_sign masked_free dense_params --seeds 3 --P 40 --n 10 --out results/week9_curves
python tools/check_curves.py
Write-Host "Finished. Commit results/week9_curves/runs.jsonl."
