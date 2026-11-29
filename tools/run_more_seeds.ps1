# More seeds, in priority order. Resumable: finished runs are skipped, so you can stop (Ctrl+C) any time and start again.
# Run from the repo root: powershell -ExecutionPolicy Bypass -File tools\run_more_seeds.ps1
# Keep the laptop plugged in. Each step prints one line per run.

# Step A (about 4 h): key cells n = 10, P = 40 and 80, all three conditions, seeds up to 9
python tools/week9_naive.py --approved --conditions masked_sign dense_params masked_free --seeds 10 --P 40 80 --n 10

# Step B (about 4-5 h): the other P at n = 10, the two main conditions, seeds up to 9
python tools/week9_naive.py --approved --conditions masked_sign dense_params --seeds 10 --P 10 20 160 --n 10
python tools/week9_naive.py --approved --conditions masked_sign dense_params --seeds 10 --P 320 --n 10

# Step C: n = 1 and 3 at P = 40 and 80, the two main conditions, seeds up to 9
python tools/week9_naive.py --approved --conditions masked_sign dense_params --seeds 10 --P 40 80 --n 1 3

Write-Host "Finished. Send me results/week9/runs.jsonl (or just commit and push it)."
