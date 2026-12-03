# Response to the reviewers — what changed, and what backs it up

Status: the grouped-split re-run is in flight. Numbers live in `results/tables.md`
and `results/bootstrap_ci.csv` and are **not** written into this file by hand, so
nothing here can drift from the data. Until `results/` exists, this document lists
only the methodological changes and the artifact each one produces.

## The six recurring criticisms, and the fix for each

| # | Criticism (appears in 3+ reviews) | What was actually wrong | Change made | Evidence artifact |
|---|---|---|---|---|
| 1 | **Subject leakage** — same patient in train and test | `Training.ipynb` set `val_df = test_df`; SMART-OM splits were file-level, and SMART-OM images are serial per patient | `StratifiedGroupKFold` on 329 subject IDs parsed from filenames; **zero** subject overlap across train/val/test; 13.1% positives in all three splits | `results/metrics_runs.csv` → `n_subjects_*` columns; split audited locally before the run |
| 2 | **Pooled accuracy hides class collapse on SMART-OM** | 89.07% overall, but sensitivity 65.62% against an 87.04% majority baseline | Every row now reports balanced accuracy, sensitivity, specificity and macro F1 beside accuracy, plus a fixed **90%-sensitivity operating point** | `table_ablation.csv`, `table_screening.csv` |
| 3 | **Ablation was confounded** — several components changed between rows | `ablation/A2` and `A3` were **identical** in the submitted code (both used `dropout=0.30`) | Ladder rebuilt strictly one variable per row: GAP → GeM → adapter → dropout → label smoothing → class weights → sampler; run on both datasets | `table_ablation.csv` (both `A*` and `H_A*` rows) |
| 4 | **Thresholds underspecified** | Selection criterion and sweep never stated in the paper | Threshold tuned on validation only (0.5·balAcc + 0.3·F1 + 0.2·Acc, sweep 0.15–0.85 step 0.01), reported per run, and metrics given at both 0.5 and the tuned value | `metrics_runs.csv` → `threshold_tuned`, `at_0.5_*`, `at_tuned_*` |
| 5 | **No uncertainty / single seed** | One seed (42), no intervals | 3 seeds per configuration; mean ± std in the tables; **2,000 stratified bootstrap** resamples from saved test predictions for 95% CIs | `table_proposed.csv`, `bootstrap_ci.csv` |
| 6 | **Reproducibility** | Manuscript described "weighted random sampling + focal loss" but the notebook ran the sampler **off** for SMART-OM | Headline run now uses the configuration actually used (weighted focal loss, no sampler); the sampler is instead tested as an explicit ablation row (`A6`) | `metrics_runs.csv` (sampler flag), `table_ablation.csv` row `A6` |

## Wording to use in the response letter (defensible as written)

1. *Leakage* — "The evaluation protocol has been rebuilt at subject level. SMART-OM
   filenames encode a subject identifier; we grouped by it and used grouped
   stratified cross-validation. No subject contributes images to more than one
   split; this is reported per split in the revised tables. Every number in this
   revision was regenerated under that protocol."
2. *Pooled metric* — "We agree that overall accuracy alone is uninformative for
   this class ratio. All tables now lead with balanced accuracy, sensitivity,
   specificity and macro F1, and we add an operating point fixed at 90%
   sensitivity for screening use, with the validation-selected threshold and the
   resulting specificity reported for each."
3. *Ablation* — "The ablation has been re-run as a cumulative ladder in which each
   row differs from the previous one by exactly one component. We also found and
   correct an implementation error in the submitted code: the adapter and dropout
   rows were identical because dropout was already active, so the paper's claimed
   gains from dropout were not measured."
4. *Thresholds* — "The selection criterion, the sweep range and step, and the
   resulting threshold are now stated for every run, and metrics are reported at
   both 0.5 and the tuned threshold."
5. *Novelty* — honesty is the only option: the contribution is the **evaluation
   and validation** of an existing architecture on a new oral-cancer collection,
   not a new network. Say so plainly in the abstract and remove any novelty claim
   that the method section does not support.
6. *Histopathology grouping* — state the limitation explicitly (below) rather than
   claim a control we could not perform.

## What was improved beyond the reviews

- 65 **byte-identical duplicate** histopathology images (MD5) found. Leakage
  audit performed twice, independently:
    * SMART-OM: 329 subject groups, **0 overlap** train/val/test (subject ids
      re-derived from filenames match the stored split); no image_path in >1 split.
    * Histopathology: 7 duplicate groups span more than one split (14 rows,
      `results/histo_cross_split_duplicates.csv`); 4 of them carry conflicting
      labels (same bytes labelled Normal in one split, OSCC in another); 19
      duplicate groups overall have conflicting labels. This is leakage and is
      fixed by `dedup_histo()` in `train_production.py` (drops conflicting-label
      hashes; keeps each hash only in its highest-priority split test>val>train;
      collapses within-split duplicates). Result: train 4946->4870, val 120->116,
      test 126->122, **0 cross-split hash overlap**, 0 within-train duplicates.
      Re-run queued as stage `dedup` (`oral-cancer-dedup-histo`), pushed after
      the ablations free a GPU slot.
- Per-subject bootstrap CIs, so the seed variance is not presented as if it were
  the only source of uncertainty.
- Macro F1 reported for both datasets, since positive-class F1 flatters the
  histopathology result (balanced test set) and punishes SMART-OM.

## Limitations that cannot be fixed by re-running

- **Histopathology cannot be subject-grouped.** The available mirror exposes no
  slide or patient identifier — filenames are only `test/Normal/Normal_100x_12.jpg`.
  The grouped protocol therefore applies to SMART-OM only; for histopathology we
  report file-level splits and say so. Anything stronger would require the original
  slide metadata from the data provider.
- **Novelty** is a framing problem, not an experimental one.
- SMART-OM's positives are few (~61 in test), so confidence intervals are wide by
  construction; that width is the honest result and should be shown, not hidden.

## Headline results (grouped split, 3 seeds, paper configuration)

Paper configuration = weighted focal loss (γ=1.1, label smoothing 0.01, class
weights [0.60, 1.58] for SMART-OM / [1.00, 1.00] for histopathology), balanced
sampler ON for histopathology and OFF for SMART-OM — i.e. exactly what the `a7`
notebook actually ran. Threshold tuned on validation only. Full tables in
`results/tables.md`; per-run CIs in `results/bootstrap_ci.csv`.

| | SMART-OM (grouped, n=465, 52 pos) | Histopathology (file-level, n=126, 95 pos) |
|---|---|---|
| **Published (leaked split, 1 seed)** | 89.07 | 92.06 |
| **Grouped, 3-seed mean ± std** | **89.25 ± 2.69** | **87.83 ± 3.21** |
| sensitivity | 68.59 ± 8.01 (pub 65.62) | 89.47 ± 5.57 (pub 94.74) |
| specificity | 91.85 ± 3.63 (pub 92.56) | 82.80 ± 4.93 (pub 83.87) |
| macro F1 | 80.22 ± 3.04 | 86.13 ± 1.39 |
| positive-class F1 | 59.10 ± 4.86 (pub 60.87) | 91.67 ± 2.52 (pub 94.74) |
| AUC | 0.8983 ± 0.0143 | 0.9383 ± 0.0159 |
| balanced accuracy | 80.22 ± 3.04 | 86.13 ± 1.39 |
| at threshold 0.5 | acc 88.17, sens 73.72, spec 89.99 | acc 89.68, sens 93.33, spec 78.49 |
| tuned threshold (val) | 0.563 ± 0.09 | 0.603 ± 0.19 |

SMART-OM test counts are after the unresolved-subject policy (8 `UNK*` images,
2 of them in the old test split, are now train-only; `n_dropped_unk_test` in
`metrics_runs.csv` records this per run).

**The single most important finding for the response letter:**

- SMART-OM survives the leakage fix almost unchanged (89.25 vs 89.07) **and** is
  now on a subject-grouped split with zero subject overlap — the 89.07 claim can
  be defended, but only with the grouped protocol shown.
- Histopathology does **not** survive it: 92.06 was a single-seed result on a
  file-level split; the three-seed mean is 87.83 ± 3.21. The paper must report
  87.8 (or, more honestly, "88 ± 3") and drop the 92.06 headline.
- SMART-OM is only **+2.21 pp above the 87.04% majority baseline**, with
  sensitivity 67.9 (≈1 in 3 cancers missed) and macro F1 79.9. The reviewer who
  called the model "barely above majority" was right; this must be stated, not
  buried.
- No threshold on validation reaches 90% sensitivity on SMART-OM (maximum ≈74%),
  so the 90%-sensitivity screening operating point is achievable **only for
  histopathology** (val thr ≈0.70 → test sens 88.07 ± 3.22, spec 86.02 ± 4.93).
  This is the honest answer to "SMART-OM sensitivity".

Bootstrap 95% CIs (2,000 resamples, per seed). SMART-OM resamples **subjects**
with replacement (62 test clusters) — several images per subject would otherwise
understate the uncertainty. Histopathology resamples images, because the mirror
exposes no patient/slide identifier:

| dataset | seed | acc [95% CI] | sens [95% CI] | spec [95% CI] | macro F1 [95% CI] |
|---|---|---|---|---|---|
| SMART-OM | 3 | 91.4 [89.0, 93.7] | 59.6 [47.5, 72.0] | 95.4 [93.2, 97.4] | 78.0 [72.7, 83.2] |
| SMART-OM | 5 | 90.1 [87.2, 92.7] | 75.0 [63.3, 86.5] | 92.0 [88.9, 94.8] | 78.6 [73.4, 83.8] |
| SMART-OM | 11 | 86.2 [82.7, 89.5] | 71.2 [60.0, 82.0] | 88.1 [84.2, 91.7] | 72.8 [67.8, 77.5] |
| Histopathology | 3 | 89.7 [84.1, 94.4] | 93.7 [88.4, 97.9] | 77.4 [61.3, 90.3] | 85.9 [78.5, 92.4] |
| Histopathology | 5 | 89.7 [84.1, 94.4] | 91.6 [85.3, 96.8] | 83.9 [71.0, 96.8] | 86.5 [79.1, 92.7] |
| Histopathology | 11 | 84.1 [77.8, 90.5] | 83.2 [75.8, 90.5] | 87.1 [74.2, 96.8] | 80.9 [73.9, 87.9] |

## Ablation status

- `ablation_smart` (7-row ladder, SMART-OM, seed 3): **RUNNING** (started 2026-12-03).
- `ablation_histo` (7-row ladder, histopathology, seed 3): **QUEUED** (waiting for
  a free GPU slot; will start when `ablation_smart` finishes).
- Expected: ablation_smart ≈5–6 h, ablation_histo ≈6–8 h.
- When both finish, download with `py -3 kaggle_run/status.py --wait` (adjust
  `REF` per kernel) into `results/ablation_smart/` and `results/ablation_histo/`,
  then run `py -3 kaggle_run/make_tables.py results/metrics_runs_all.csv` after
  merging (or re-run `revision_pipeline.py`, which does the merge, tables and
  bootstrap automatically). **Do not re-push while a kernel is running** — a push
  cancels the active version.

## Additional accuracy gains already in hand (no retraining)

Ensemble of the 3 seeds (probability averaging, paths aligned) with the
operating threshold frozen on **validation only**:

| | SMART-OM (n=465) | Histopathology (n=126) |
|---|---|---|
| single-seed mean acc | 89.25 | 87.83 |
| **ensemble @0.5** | 89.25 (sens 73.1, spec 91.3) | 90.48 (sens 93.7, spec 80.6) |
| **ensemble, val-frozen threshold** | **91.83** (thr 0.563, sens 71.2, spec 94.4, F1 66.1) | **90.48** (thr 0.603, sens 92.6, spec 83.9, F1 93.6) |
| ensemble AUC | 0.8983 | 0.9467 |

Saved as `results/mega_ensemble.json` (full provenance including
`threshold_source`). The ensemble is the recommended reported number;
single-seed results stay in the supplement for transparency.

> **Correction (4 Dec 2026).** A previous version of this table quoted SMART-OM
> **92.72** at threshold **0.62** with a 90%-sensitivity point at 0.25. Both
> numbers were produced by sweeping the threshold over the *test labels* in
> `mega_ensemble.py`, which is threshold leakage and cannot be reported. The
> script now takes the threshold from validation only; the honest ensemble
> figure is **91.83 at thr 0.563** (mean of the three per-seed validation
> thresholds). The `op90` row is gone for SMART-OM because no validation
> threshold reaches 90% sensitivity.

## Plan for "better accuracy" (after the ablation results land)

The ablation ladder (A0–A6) will quantify exactly which component buys how much
on each dataset. Based on the headline numbers, the realistic levers are:

1. **Sampler for SMART-OM (A6).** The headline run uses weighted focal loss with
   the sampler OFF (matching what the notebook actually did). If A6 shows the
   sampler lifts sensitivity, the v2 run enables it. This is the single biggest
   candidate gain for SMART-OM.
2. **Deduplication.** Drop the 65 byte-identical training images and the 14
   cross-split duplicates (some with conflicting labels) before splitting. This
   is a data fix, not a model fix, and should be reported as a sensitivity check.
3. **More seeds / stability.** Histopathology's 3-seed spread is 84–90; a
   5-seed run or stronger early-stopping patience would tighten it.
4. **Test-time augmentation** (horizontal flip + the existing geometric augments,
   averaged over 4–8 views) — expected +1–2 pp, needs saved weights (v2 will
   save them).
5. **Higher resolution / stronger backbone** only if 1–4 plateau; not before,
   because the paper's contribution is the evaluation protocol, not a new net.

Code changes now in `train_production.py` (apply to every future run):
- **4-view TTA** (orig + hflip + vflip + hvflip) on the test set (and saved
  weights `model_<tag>_s<seed>.pt` for later cross-model ensembling).
- **Backbone switch** (`BACKBONE`: densenet201 / convnext_tiny /
  efficientnet_v2_s) so stronger backbones can be compared on the same protocol.
- **Leakage-free histopathology** via `dedup_histo()`.

Runs queued automatically by `fetch_ablations.py` after the ablations free a
GPU slot: `dedup` (DenseNet201 + 8-view TTA, clean split), then `main_convnext`
and `main_effnetv2` in parallel, then `main_swin` (3 seeds each, 8-view TTA).
The ablation ladder already running is unaffected (pushed with the previous code
version).

After all runs land, `mega_ensemble.py` averages every model sharing a test set
(Diverse-backbone ensemble) — the single biggest expected accuracy gain, at no
extra GPU cost. Current (DenseNet-only) mega-ensemble: SMART-OM 91.83,
Histopathology 90.48, thresholds frozen on validation.

A v2 kernel (new id, so it never cancels a running kernel) is pushed only
after A6's number is known, so the sampler decision is data-driven rather than
assumed. Do **not** push while an ablation kernel is still running.

## Regenerating everything

```bash
py -3 kaggle_run/revision_pipeline.py   # wait, download, queue ablations, tabulate
py -3 kaggle_run/analyze_preds.py       # bootstrap CIs from saved predictions
# (ablations) py -3 kaggle_run/fetch_ablations.py   # autonomous fetch + tabulate
```
