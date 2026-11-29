"""Check that the instrumented re-runs reproduce the main runs (same seed, same split, same learning rate -> same test accuracy), then print rho."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rd = lambda p: [json.loads(l) for l in (ROOT / p).read_text().splitlines()]
main = {(r["dataset"], r["condition"], r["seed"], r["P"], r["n"]): r for r in rd("results/week9/runs.jsonl")}
new = rd("results/week9_curves/runs.jsonl")
diff = []
for r in new:
    m = main.get((r["dataset"], r["condition"], r["seed"], r["P"], r["n"]))
    if m is not None:
        diff.append(abs(m["test_acc"] - r["test_acc"]))
print(f"{len(new)} re-runs, {len(diff)} matched, max |test acc difference| = {max(diff) if diff else float('nan'):.4f}")
for d in ("fafb", "malecns"):
    rho = [r["rho_mean"] for r in new if r["dataset"] == d and "rho_mean" in r]
    if rho:
        print(f"{d}: rho (mean over steps and epochs, masked_sign) = {np.mean(rho):.3f}, range {min(rho):.3f}-{max(rho):.3f}, below 0.5 in {sum(x < 0.5 for x in rho)}/{len(rho)} runs")
