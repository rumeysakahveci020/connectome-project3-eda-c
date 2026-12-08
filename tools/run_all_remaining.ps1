# Week 9: everything that is still missing. Resumable: if it stops, run it again.
# Start it only AFTER the current n=30 run has finished (two runs must not write runs.jsonl at the same time).
# Run from the repo root: powershell -ExecutionPolicy Bypass -File tools\run_all_remaining.ps1

Write-Host "1/7 n=100 at the two smallest P (3 seeds)"
python tools/week9_naive.py --approved --conditions masked_sign dense_params --seeds 3 --P 10 20 --n 100

Write-Host "2/7 learning rate for the equal-unit dense control (seed 0, validation loss only)"
python tools/week9_naive.py --tune --approved --conditions dense_units

Write-Host "3/7 equal-unit dense control, n=10, P=40 and 80 (3 seeds)"
python tools/week9_naive.py --approved --conditions dense_units --seeds 3 --P 40 80 --n 10

Write-Host "4/7 equal-unit dense control, n=1 and 3, P=40 and 80 (3 seeds)"
python tools/week9_naive.py --approved --conditions dense_units --seeds 3 --P 40 80 --n 1 3

Write-Host "5/7 rho and learning curves at n=1,3 (P=40), seeds 0-2"
python tools/week9_naive.py --approved --conditions masked_sign masked_free dense_params --seeds 3 --P 40 --n 1 3 --out results/week9_curves

Write-Host "6/7 rho and learning curves at P=20 and 160 (n=10), seeds 0-2"
python tools/week9_naive.py --approved --conditions masked_sign masked_free dense_params --seeds 3 --P 20 160 --n 10 --out results/week9_curves
python tools/check_curves.py

Write-Host "7/7 n=30 at P=40 and 80 with 10 seeds instead of 3 (adds seeds 3-9)"
python tools/week9_naive.py --approved --conditions masked_sign dense_params --seeds 10 --P 40 80 --n 30

Write-Host "Finished. Send me results/week9/runs.jsonl, results/week9_curves/runs.jsonl and the full log."
