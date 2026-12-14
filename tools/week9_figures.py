"""Figures and tables of the Week 9 naive result, from results/week9/runs.jsonl only (no network, no cache).

    python tools/week9_figures.py                # writes figures/week9/*.png and results/week9/tables/*.csv

fig1_learning_curves   the headline: test accuracy against training copies per pattern (log axis), mean and one standard deviation over seeds, one panel per dataset
fig2_curves_by_P       the same for every P of the grid
fig3_violations        share of signed weights with the wrong sign after the optimiser step and before the clipping, per epoch
fig4_parameters        nominal against effective parameter counts
fig5_ablation          test accuracy when a fraction of the units is ablated (same ablation sets across conditions within a seed)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"masked_sign": "#1f5f99", "dense_params": "#c4500a", "dense_units": "#6b8e23"}
LABELS = {"masked_sign": "masked + sign (biological)", "dense_params": "dense, same parameters (H units)", "dense_units": "dense, same units (N units)"}
DS = {"fafb": "FlyWire", "malecns": "male CNS"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def load(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def band(ax, x, groups, cond, **kw):
    m = groups.mean()
    s = groups.std(ddof=1).fillna(0)
    ax.plot(m.index, m.values, "-o", color=COLORS[cond], label=LABELS[cond], **kw)
    ax.fill_between(m.index, (m - s).values, (m + s).values, color=COLORS[cond], alpha=0.18)


def curves(df, P, ax, ds):
    d = df[(df.dataset == ds) & (df.P == P)]
    for cond in [c for c in COLORS if c in set(d.condition)]:
        band(ax, None, d[d.condition == cond].groupby("n")["test_acc"], cond)
    ax.plot(sorted(d.n.unique()), [d.groupby("n")["majority_test_acc"].mean().loc[n] for n in sorted(d.n.unique())], "--", color="#7a828c", label="trivial: commonest training label")
    ax.set_xscale("log"); ax.set_xlabel("training copies per pattern"); ax.set_ylim(0.4, 1.02)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "results" / "week9" / "runs.jsonl"))
    ap.add_argument("--fig", default=str(ROOT / "figures" / "week9"))
    ap.add_argument("--headline-P", type=int, default=40)
    ap.add_argument("--cell", type=int, nargs=2, default=[40, 10], help="the (P, n) cell for the violation, parameter and ablation figures")
    ap.add_argument("--threshold", type=float, default=0.9, help="test accuracy that defines sample efficiency")
    a = ap.parse_args(argv)
    df = load(Path(a.runs))
    fig_dir, tab_dir = Path(a.fig), Path(a.runs).parent / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in DS if d in set(df.dataset)]

    summ = df.groupby(["dataset", "condition", "P", "n"]).agg(seeds=("seed", "nunique"), test_acc_mean=("test_acc", "mean"), test_acc_sd=("test_acc", lambda x: x.std(ddof=1)),
                                                              val_acc_mean=("val_acc", "mean"), epochs_mean=("epochs_run", "mean"), majority_mean=("majority_test_acc", "mean")).reset_index()
    summ.to_csv(tab_dir / "summary.csv", index=False)
    eff = []
    for (ds, cond, P), g in summ.groupby(["dataset", "condition", "P"]):
        ok = g[g.test_acc_mean >= a.threshold].sort_values("n")
        eff.append({"dataset": ds, "condition": cond, "P": P, f"smallest_n_reaching_{a.threshold}": int(ok.n.iloc[0]) if len(ok) else None})
    pd.DataFrame(eff).to_csv(tab_dir / "sample_efficiency.csv", index=False)

    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        curves(df, a.headline_P, ax, ds)
        ax.set_title(f"{DS[ds]}, P = {a.headline_P} patterns")
    axes[0][0].set_ylabel("test accuracy")
    axes[0][-1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Look at the gap between the lines and at how far each sits above the dashed trivial line", fontsize=10, y=0.01, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(fig_dir / "fig1_learning_curves.png", dpi=200); plt.close(fig)

    Ps = sorted(df.P.unique())
    fig, axes = plt.subplots(len(datasets), len(Ps), figsize=(3.0 * len(Ps), 2.9 * len(datasets)), squeeze=False, sharey=True)
    for i, ds in enumerate(datasets):
        for j, P in enumerate(Ps):
            curves(df, P, axes[i][j], ds)
            axes[i][j].set_title(f"{DS[ds]}, P = {P}", fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_curves_by_P.png", dpi=170); plt.close(fig)

    cell = df[(df.P == a.cell[0]) & (df.n == a.cell[1])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        d = cell[(cell.dataset == ds) & (cell.condition == "masked_sign")]
        if len(d):
            L = min(len(v) for v in d.violation_per_epoch)
            M = np.array([v[:L] for v in d.violation_per_epoch])
            ax.plot(range(1, L + 1), M.mean(0), color=COLORS["masked_sign"]); ax.fill_between(range(1, L + 1), M.mean(0) - M.std(0, ddof=1), M.mean(0) + M.std(0, ddof=1), alpha=0.18, color=COLORS["masked_sign"])
        ax.set_title(f"{DS[ds]} (P = {a.cell[0]}, n = {a.cell[1]})"); ax.set_xlabel("epoch"); ax.set_ylabel("wrong-signed share of signed weights\n(after the step, before clipping)")
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_violations.png", dpi=200); plt.close(fig)

    par = cell.groupby(["dataset", "condition"])[["nominal_params", "mask_weights", "effective_nonzero", "units"]].mean().reset_index()
    par.to_csv(tab_dir / "parameter_counts.csv", index=False)
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        p = par[(par.dataset == ds) & par.condition.isin(list(COLORS))].set_index("condition")
        x = np.arange(len(p))
        for k, (col, lab, c) in enumerate([("nominal_params", "nominal (stored)", "#c9ced4"), ("mask_weights", "inside the mask", "#8fb3d6"), ("effective_nonzero", "non-zero after training", "#1f5f99")]):
            ax.bar(x + (k - 1) * 0.26, p[col], 0.26, label=lab, color=c)
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([c.replace("_", "\n") for c in p.index], fontsize=9); ax.set_title(DS[ds]); ax.set_ylabel("weights (log)")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_parameters.png", dpi=200); plt.close(fig)

    rows = []
    for _, r in cell.iterrows():
        for f, acc in r["ablation_test_acc"].items():
            rows.append({"dataset": r["dataset"], "condition": r["condition"], "seed": r["seed"], "fraction": float(f), "test_acc": acc})
    ab = pd.DataFrame(rows)
    ab.groupby(["dataset", "condition", "fraction"])["test_acc"].agg(["mean", "std"]).reset_index().to_csv(tab_dir / "ablation.csv", index=False)
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for cond in [c for c in COLORS if c in set(ab[ab.dataset == ds].condition)]:
            band(ax, None, ab[(ab.dataset == ds) & (ab.condition == cond)].groupby("fraction")["test_acc"], cond)
        ax.set_title(DS[ds]); ax.set_xlabel("fraction of units ablated"); ax.set_ylim(0.4, 1.02)
    axes[0][0].set_ylabel("test accuracy"); axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig5_ablation.png", dpi=200); plt.close(fig)
    # fig6: the ladder (n = 10, P = 40 and 80): random map, degree-preserving map, true map; each without (light) and with (dark) the sign constraint
    LAD = [("random", "random_free", "random_sign"), ("degree-\npreserving", "degree_free", "degree_sign"), ("true\nconnectome", "masked_free", "masked_sign")]
    lad = df[(df.n == 10) & df.P.isin([40, 80])]
    if set(c for _, f, s_ in LAD for c in (f, s_)) <= set(lad.condition):
        fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 3.9), squeeze=False, sharey=True)
        for ax, ds in zip(axes[0], datasets):
            d = lad[lad.dataset == ds]
            for k, P in enumerate([40, 80]):
                for i, (lab, free, sign) in enumerate(LAD):
                    for j, (cond, col) in enumerate([(free, "#9ec3e6"), (sign, "#1f5f99")]):
                        v = d[(d.condition == cond) & (d.P == P)].test_acc
                        x = k * 4 + i + (j - 0.5) * 0.38
                        ax.bar(x, v.mean(), 0.36, yerr=v.std(ddof=1), color=col, capsize=2, error_kw={"lw": 0.8},
                               label=(["no sign constraint", "sign constraint (real signs)"][j] if (k, i) == (0, 0) else None))
                chk = Path(a.runs).parent.parent / "week9_lr_degree" / "runs.jsonl"
                if chk.exists():   # male CNS degree_sign rerun with lr 0.01, the rate of every other rung (the tuned 0.001 under-trains it)
                    c = load(chk); v = c[(c.dataset == ds) & (c.P == P) & (c.n == 10)].test_acc
                    if len(v):
                        ax.errorbar(k * 4 + 1 + 0.19, v.mean(), yerr=v.std(ddof=1), fmt="D", color="black", ms=5, capsize=2, lw=0.8,
                                    label="degree-preserving + sign, lr 0.01 (check)")
                dense = d[(d.condition == "dense_params") & (d.P == P)].test_acc.mean()
                ax.hlines(dense, k * 4 - 0.5, k * 4 + 2.5, colors=COLORS["dense_params"], linestyles="--", lw=1.2, label="parameter-matched dense" if k == 0 else None)
            ax.set_xticks([k * 4 + i for k in range(2) for i in range(3)]); ax.set_xticklabels([lab for _ in range(2) for lab, _, _ in LAD], fontsize=8)
            for k, P in enumerate([40, 80]):
                ax.text(k * 4 + 1, 1.005, f"P = {P}", ha="center", fontsize=9)
            ax.set_ylim(0.6, 1.03); ax.set_title(f"{DS[ds]} (n = 10, 10 seeds)", pad=14)
        axes[0][0].set_ylabel("test accuracy (mean, sd)")
        hl = {}
        for ax in axes[0]:
            for h, l in zip(*ax.get_legend_handles_labels()):
                hl.setdefault(l, h)
        fig.legend(list(hl.values()), list(hl.keys()), frameon=False, fontsize=9, loc="lower center", ncol=len(hl))
        fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(fig_dir / "fig6_ladder.png", dpi=200); plt.close(fig)
    print("wrote", sorted(p.name for p in fig_dir.iterdir()), "and", sorted(p.name for p in tab_dir.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
