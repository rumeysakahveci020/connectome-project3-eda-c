# Project 3: Decomposing the Biological Prior: data cache and workstream C

Workstream C (neurotransmitters and local circuits) of the EDA, rebuilt on the **corrected shared tables** (`eda_shared` v0.2.0, Week 4 *Shared Data Corrections*). Everything below can be regenerated from `data/cache`; the notebooks make no network calls.

## Layout
    config.py              v0.2.0, copied unchanged from the shared package
    eda_shared/            v0.2.0, copied unchanged (not edited); pytest eda_shared/tests -> 49 tests
    src/                   fetch, cache, validators, C1-C6 code
    data/raw/              downloads (in .gitignore)      data/cache/   parquet caches (in .gitignore)
    notebooks/00_integration.ipynb   validators, assert_interchangeable, Step 0 counts
    notebooks/eda_C.ipynb            C1-C6, C5b (mushroom body type mix)
    figures/eda/           14 figures drawn on the corrected tables
    figures/eda_v0.1.1/    the 14 figures from before the corrections, kept so the change is visible
    reports/eda_C.md       one-page summary         reports/step0_C.md   Step 0 on the corrected tables
    tools/                 rebuild_all.py, step0.py, verify_outputs.py, final_check.py, make_summary.py, synthetic dry run

## What changed with the corrections (and what this repository does about it)
| # | Correction | Where it is applied |
| --- | --- | --- |
| 1 | `nt_type_corrected` (FAFB: `nt_known` where it names one transmitter; male CNS: Kenyon-cell types are acetylcholine) | `add_nt_type_corrected` in `src/fetch_fafb.py` and `src/fetch_malecns.py`. **C1, C3, C4 and C5b use `nt_type_corrected`.** C2 studies the classifier's own output, so it keeps `nt_type` and `nt_confidence`. |
| 2 | Shared `super_class` levels, raw value kept in `super_class_source` | `map_super_class`; the local provisional map (`src/provisional_maps.py`) is deleted |
| 3 | FAFB neuron set = the 783 proofread list (139,255) | `align_to_proofread` |
| 4 | Male CNS brain part cropped by synapse location | `malecns_brain_part`; needs edgeroi with one row per primary neuropil (below) |
| 5 | Relative-weight denominator = brain-part input | not used in workstream C (no relative weights); noted for Project 3's later work |
| 6 | One region rule for both datasets (all synapses, inputs plus outputs, ties alphabetical) | `region_from_counts` with `fafb_neuropil_counts` and `malecns_neuropil_counts`; the local region functions and the two group rows are deleted |

## Inputs (`data/raw/`)
| Dataset | File | Used for |
| --- | --- | --- |
| FAFB | `proofread_connections_783.feather` (Zenodo 10676866, Buhmann synapses, one row per pair and neuropil) | edges, edgeroi |
| FAFB | `Supplemental_file1_neuron_annotations.tsv`, annotation release v3.2.0 | labels |
| FAFB | `proofread_root_ids_783.npy` (Zenodo 10676866) | the neuron set |
| FAFB | **new:** `per_neuron_neuropil_count_pre_783.feather`, `per_neuron_neuropil_count_post_783.feather` (Zenodo 10676866) | region |
| male CNS | neuPrint `male-cns:v1.0` (`NEUPRINT_TOKEN` in a gitignored `.env`): neuron table, per-ROI table, primary ROIs; saved as `neuprint_malecns_v1.0_traced.pkl` | labels, region |
| male CNS | **new:** `syn-partners-male-cns-v1.0-minconf-0.5.feather` (6.8 GB, one row per synapse with `primary_post`) | edgeroi with one row per primary neuropil |
| male CNS | optional: `connectome-weights-male-cns-v1.0-minconf-0.5.feather` | cross-check of the per-neuropil counts |

**How the male CNS edgeroi is built.** `read_syn_partners` streams the syn-partners file batch by batch and counts synapses per (pre, post, `primary_post`) between Traced neurons; a missing `primary_post` is `<unspecified>`, self-connections are dropped (D9). The sum over neuropils is checked against `connectome-weights` (`weights_check` in `data/cache/step0_malecns.json`). Which file defines the per-neuropil table was not stated in the Corrections; this construction should be confirmed with the group.

## Build, Step 0, rebuild
    python -m pytest eda_shared/tests tests            # 49 shared tests + ours
    python -m src.build_cache --fafb-edges data/raw/proofread_connections_783.feather \
        --fafb-annotations data/raw/Supplemental_file1_neuron_annotations.tsv --fafb-proofread-ids data/raw/proofread_root_ids_783.npy \
        --fafb-count-pre data/raw/per_neuron_neuropil_count_pre_783.feather --fafb-count-post data/raw/per_neuron_neuropil_count_post_783.feather \
        --malecns-syn-partners data/raw/syn-partners-male-cns-v1.0-minconf-0.5.feather \
        --malecns-weights data/raw/connectome-weights-male-cns-v1.0-minconf-0.5.feather
    python tools/step0.py                              # the Step 0 table (also reports/step0_C.md); paste it below
    python tools/rebuild_all.py --skip-build           # tests, notebooks (100 null graphs), summary, verification (about 25 minutes)

## Step 0 on the corrected tables
| Quantity | Value | Note |
| --- | --- | --- |
| FAFB neurons | 139,255  OK | the 783 proofread list |
| FAFB annotation rows kept | 139,241  OK |  |
| FAFB proofread ids added (unknown labels) | 14  OK |  |
| FAFB annotation rows dropped | 7  OK |  |
| FAFB super_class optic | 77,537  OK |  |
| FAFB super_class central | 32,383  OK |  |
| FAFB super_class sensory | 16,904  OK |  |
| FAFB super_class visual_projection | 8,038  OK |  |
| FAFB super_class ascending | 1,750  OK |  |
| FAFB super_class descending | 1,303  OK |  |
| FAFB super_class sensory_ascending | 612  OK |  |
| FAFB super_class visual_centrifugal | 524  OK |  |
| FAFB super_class motor | 110  OK |  |
| FAFB super_class endocrine | 80  OK |  |
| FAFB super_class unknown | 14  OK |  |
| FAFB edges at tau = 1 | 15,091,983 |  |
| FAFB edges at >= 5 synapses | 2,700,513  OK | published Buhmann count |
| FAFB neurons with region unknown | 281 |  |
| FAFB region ties (alphabetical rule) | 232 |  |
| FAFB regions (neurons per region, top 8) | ME_R 29,012; ME_L 28,691; LO_L 8,027; LOP_R 7,033; LO_R 6,071; GNG 5,954; LOP_L 5,436; LA_L 5,083 |  |
| FAFB self-connections dropped | 0  OK |  |
| MaleCNS Traced neurons (before the crop) | 165,122  OK |  |
| MaleCNS brain part: neurons kept | 144,414 |  |
| MaleCNS brain part: neurons dropped | 20,708 |  |
| MaleCNS ascending kept | 1,841 |  |
| MaleCNS sensory_ascending kept | 534 |  |
| MaleCNS brain edges at tau = 1 | 21,706,010 |  |
| MaleCNS brain edges at >= 5 synapses | 5,143,528 |  |
| MaleCNS synapses in brain / nerve cord / no location | 99,982,458 / 24,041,864 / 251 |  |
| MaleCNS self-connections dropped | 101  OK |  |
| MaleCNS per-neuropil counts equal connectome-weights | True | {'weights_pairs': 25563096, 'weights_synapses': 124024573, 'syn_partners_pairs': 25563096, 'syn_partners_synapses': 124024573, 'agree': True} |
| FAFB central population (is_optic False, region known) | 45,203 |  |
| MaleCNS central population (is_optic False, region known) | 45,642 |  |
| Transmitter correction fafb / known_nt | 77,169 rows, 18,513 change |  |
| Transmitter correction fafb / predicted | 62,086 rows, 0 change |  |
| Transmitter correction malecns / kc_override | 4,064 rows, 4,064 change |  |
| Transmitter correction malecns / predicted | 140,350 rows, 0 change |  |
| FAFB dopamine neurons before -> after | 5,909 -> 638 | reference 5,909 -> 638 |
| Kenyon-cell types (print once, confirm only Kenyon cells) | fafb:KCa'b'-ap1 1; fafb:KCab 1,643; fafb:KCab-p 128; fafb:KCapbp-ap1 280; fafb:KCapbp-ap2 298; fafb:KCapbp-m 338; fafb:KCg-d 295; fafb:KCg-m 2,189; fafb:KCg-s1 2; fafb:KCg-s2 2; fafb:KCg-s3 1; malecns:KC 2; malecns:KCa'b'-ap1 199; malecns:KCa'b'-ap2 291; malecns:KCa'b'-m 205; malecns:KCab-c 488; malecns:KCab-m 536; malecns:KCab-p 129; malecns:KCab-s 657; malecns:KCg 1; malecns:KCg-d 206; malecns:KCg-m 1,342; malecns:KCg-s1 2; malecns:KCg-s2 2; malecns:KCg-s3 2; malecns:KCg-s4 2 |  |


## Mappings
- side (FAFB): left, right, center; the source value `na` -> unknown. Male CNS: somaSide, else rootSide; L, R, M -> left, right, center.
- nt_type: FAFB `top_nt`; male CNS `predictedNt` (Data Conventions D4), `unclear` -> unknown. `nt_type_corrected` = the Week 4 rule. consensusNt is kept in `data/cache/malecns_nt_consensus_v1.0.parquet` for the C2b check; it is not a column of the neurons table.
- region: Week 4 correction 6 (see the table above).

## Deviations and open points
1. C6 uses a symmetric log axis for the z-scores, because a single motif (111U) hides the others on a linear axis. The triad census is computed with igraph (the plan names networkx `triadic_census`); the counts are identical, checked by a test.
2. Male CNS edge count at 5 synapses: see `reports/step0_C.md`; to be agreed with the group.
3. The male CNS `nt_type_corrected` is the Kenyon-cell override only; `consensusNt` differs elsewhere (agreement in C2b). A project that wants `consensusNt` for all male CNS neurons builds its own column.
4. The mushroom-body selection is by region (neuropils MB_CA, MB_PED, MB_VL, MB_ML); the week 2 subgraph was selected by cell type, so both are shown in C5.
5. Files removed because the shared package replaced them: `src/provisional_maps.py`, `tools/check_roiinfo_rule.py`, `tools/compare_region_rules.py`, `tools/check_unspecified_regions.py`, `tools/check_unassigned.py`, `tools/check_fafb_ids.py`, `tools/redo_figures_c1.py`, `tools/redo_figures_c2_c3.py`.

## Dry run without the real downloads
    python tools/make_synthetic_raw.py data/synthetic          # prints the build command for the synthetic files
Nothing in the synthetic files is real data; never put those numbers in a report or a figure you hand in.


---

## Week 9: naive result and failure argument

Decomposing the Biological Prior: FlyWire FAFB 783 and MaleCNS v1.0 mushroom-body subgraph.
Tag `week9`. Results: `results/week9/` (1,488 runs), `results/week9_curves/` (108 instrumented re-runs: rho and per-epoch curves), `results/week9_lrcheck/` and `results/week9_lr_degree/` (learning-rate checks), figures: `figures/week9/`, notebook: `notebooks/week9_naive.ipynb`.

## Locked choices
| Item | Value |
|---|---|
| Graph | Union selection (region rule OR mushroom body cell type), tau = 5 |
| FlyWire | 5,670 units, 47,329 edges (KC 5,177, MBON 96) |
| Male CNS | 4,515 units, 103,580 edges (KC 4,064, MBON 97) |
| Task | Random binary patterns, d = 50, f = 0.5, noise 0.1; validation and test on fresh noisy copies |
| P | 10, 20, 40, 80, 160, 320 |
| n (copies per pattern) | 1, 3, 10, 30 on every P; 100 at P = 10, 20, 40, 80 |
| Model | Recurrent ReLU, T = 3 steps (longest KC to MBON path + 1) |
| Conditions | `masked_sign` (real mask and signs, clipped to sign after every Adam step); `dense_params` (parameter-matched dense, H = 218 FlyWire / 322 male CNS); `masked_free` (same mask, no sign constraint); `dense_units` (dense on the same N units, N x N weights); ladder: `random_sign` / `random_free` (E random pairs on the same units) and `degree_sign` / `degree_free` (true graph rewired with every in- and out-degree kept), same sign vector, with and without the sign constraint |
| Seeds | `masked_sign` and `dense_params`: 10 seeds at n = 1, 3, 10, 30 (every P), 3 seeds at n = 100. `masked_free`: 10 seeds at n = 10 (every P) and n = 1, 3 (P = 40, 80). `dense_units`: 10 seeds at n = 1, 3, 10, P = 40, 80. Ladder: 10 seeds at n = 10, P = 40, 80 |
| Training | Adam, 200 epochs, early stopping patience 20, batch 64 |
| Learning rate | Chosen once per (dataset, condition) on seed 0 at P = 40, n = 10, validation loss only, grid 1e-4 to 1e-2: masked_sign, masked_free and the ladder 0.01 (except male CNS degree_sign 0.001), dense_params 0.003, dense_units 0.001 |
| Metric | Test accuracy; majority baseline 0.51-0.57 |

## Deviations from the plan
- T = 2 in early code never read direct KC to MBON edges; fixed to T = 3 (every run in `runs.jsonl` has T = 3).
- n = 100 only at P <= 80 with 3 seeds (a single run at P = 160 or 320 takes over 1 hour on the laptop).
- The ladder and the sign-free control are run only where listed above (laptop time).
- rho and per-epoch curves logged at P = 40 (n = 1, 3, 10, 30), P = 20, 80, 160, 320 (n = 10), seeds 0-2 (`results/week9_curves`). Same-seed reruns are not bitwise identical (108 matched reruns: max accuracy difference 0.045).
- Masked lr is at the top of the locked grid. Extended grid (0.01, 0.03, 0.1, same rule): FlyWire keeps 0.01; male CNS prefers 0.03 on validation loss (0.213 against 0.237) but is worse on test with it, so the locked 0.01 stays.
- The single-seed tuning rule picked lr 0.001 for male CNS degree_sign (validation loss 0.386 against 0.428 at 0.01), which under-trains it; it is rerun with 0.01 in `results/week9_lr_degree` (`tools/run_lr_checks.ps1`). The locked runs stay in `runs.jsonl`.
- Run graphs have 5,625 (FlyWire) and 4,514 (male CNS) units versus 5,670 and 4,515 in the lock note. Edges are identical. The difference is isolated units (no edge at tau = 5), removed by build_units: 45 in FlyWire and 1 in male CNS (checked, see units_check.txt).
- The first line of `runs.jsonl` (FlyWire, masked_sign, P = 40, n = 30, seed 0) was started as a timing run. It used the same code, split, learning rate and T as the later runs, so it is kept as seed 0 of that cell.

## Main findings
Dense minus masked + sign, 10 seeds (seeds where dense is higher):
- n = 10: P = 10 and 20 equal (|difference| at most 0.006); P = 40: +0.030 FlyWire, +0.046 male CNS (10/10); P = 80: +0.027, +0.040 (10/10); P = 160: +0.013 (8/10), +0.009 (9/10); P = 320: +0.019 (8/10), -0.003 (5/10).
- n = 1 and 3: masked ahead at small P, dense ahead at large P (n = 3, P = 320: +0.116 FlyWire, +0.103 male CNS). At n = 1 the parameter-matched dense network stops near chance in 19/60 (FlyWire) and 21/60 (male CNS) runs, masked in 4 and 5.
- More data closes the gap: n = 30 differences are at most 0.013 except male CNS P = 40 (+0.039) and FlyWire P = 320 (+0.035); at n = 100 (P = 10-80, 3 seeds) both reach 0.98-0.995.

Ladder, n = 10, P = 40 / 80, 10 seeds (paired differences):
- Structure: true map minus random map (same E, same signs), with sign: +0.049 / +0.080 FlyWire, +0.049 / +0.131 male CNS.
- Degree structure carries that advantage: the degree-preserving map matches the true map without sign (true minus degree: +0.001 / -0.036 FlyWire, +0.012 / -0.010 male CNS) and with sign (+0.008 / +0.020 FlyWire; male CNS with lr 0.01: +0.010 / 0.000). Nothing in the exact wiring beyond each unit's in- and out-degree shows up at this n and P.
- The sign constraint costs at most 0.045 on the true and degree-preserving maps and up to 0.093 on the random map (male CNS P = 80).
- Learning-rate checks (`results/week9_lrcheck`, `results/week9_lr_degree`): the locked rule gave male CNS degree_sign lr 0.001, which under-trains it (0.869 / 0.784); with lr 0.01, the rate of every other rung, it reaches 0.895 / 0.912. The earlier gap between the true and degree-preserving signed maps in male CNS was this tuning artifact. Male CNS masked_sign with lr 0.03 (preferred on validation loss) is worse on test (0.876 / 0.856 against 0.906 / 0.912), so 0.01 stays.

Other controls:
- Sign-free true mask (n = 10, every P): little change in FlyWire (|difference| at most 0.007, except -0.031 at P = 80 from two sign-free runs that stopped early at epochs 27 and 35); +0.012 to +0.035 in male CNS for P >= 40.
- Equal-unit dense (10 seeds): the weakest condition; 2-4 of 10 seeds stop near chance in every cell, so the instability is not a small-sample effect.
- Clipping: on average 14.3% (FlyWire) and 15.1% (male CNS) of the signed weights have the wrong sign after a step and are set to zero; 17% and 15% of the mask weights end exactly at zero. rho is 0.1-1.6%, below 1/2 in 48/48 instrumented runs.

## Reproduce
```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/week9_naive.ipynb   # every number above, and the figures (calls tools/week9_figures.py)
python tools/week9_figures.py                                                    # figures/week9/*.png and results/week9/tables/*.csv only
python tools/check_curves.py                                                     # rerun reproducibility and rho
powershell -ExecutionPolicy Bypass -File tools\run_week9_finish.ps1              # every run above (resumable; about 50 hours on the laptop)
```
The notebook reads only the `runs.jsonl` files: no network and no data cache. Exact versions: `requirements_pinned.txt`.

## Left for week 11
- A descent argument for Adam with projection (the bound holds for a plain gradient step only).
- The ladder at the other P and n; why the dense-masked gap changes sign with P and n.
- A stable equal-unit dense control (needs a learning-rate or optimizer change).
- The from-scratch model.
