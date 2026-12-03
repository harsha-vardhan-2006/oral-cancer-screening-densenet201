# Phase-1 audit fixes — scientific correctness (4 Dec 2026)

Every claim in the external audit was re-checked against the source before any
change. This file records what was verified, what was changed, and the numbers
before/after. Code changes are in `kaggle_run/`; no result was retrained.

## 1. Ensemble threshold leakage — CONFIRMED, FIXED

**Claim:** `kaggle_run/mega_ensemble.py` picked its operating threshold by
maximising a score on the *test* labels.

**Verified:** the old loop swept `t ∈ [0.15, 0.85]`, computed
`0.5·balAcc + 0.3·F1 + 0.2·Acc` **on the test set**, and kept the argmax. The
same sweep was used for the 90%-sensitivity point. Both were test-optimised.

**Fixed** (`mega_ensemble.py` rewritten). Threshold precedence is now:

1. `val` — every model saved validation predictions (`yv`/`pv`). The ensemble's
   mean validation probability is tuned on validation, frozen, and applied once
   to test. New kernels save those arrays.
2. `val_seed` — the group has no saved validation predictions (runs made before
   this fix), so the frozen threshold is the **mean of the per-seed
   validation-tuned thresholds** already recorded in `metrics_runs.csv`.
3. `none` — neither available: only `@0.5` and AUC are reported.

Test labels are never read to choose a threshold. Each block in
`results/mega_ensemble.json` now records `threshold_source`.

**Numbers before → after**

| | before (test-tuned, invalid) | after (validation-frozen) |
|---|---|---|
| SMART-OM accuracy | 92.72 @ thr 0.62 | **91.83 @ thr 0.563** |
| SMART-OM sens / spec | 70.4 / 95.6 | 71.2 / 94.4 |
| SMART-OM 90%-sens point | spec 74.3 @ thr 0.25 | **not attainable** (no validation threshold reaches 90% sens) |
| Histopathology accuracy | 90.48 @ thr 0.56 | **90.48 @ thr 0.603** |
| Histopathology sens / spec | 92.6 / 83.9 | 92.6 / 83.9 |

The DenseNet-only SMART-OM ensemble gain is therefore **+2.58 pp over the
single-seed mean**, not +3.64 pp. Histopathology's number happens to be
unchanged — it was already near-flat around 0.5.

## 2. Eight unresolved SMART-OM subject IDs — CONFIRMED, FIXED

**Claim:** 8 images get artificial `UNK*` ids and could straddle splits.

**Verified:** exactly 8 images, `UNK000`–`UNK007`, each its own group. The old
split put 4 in train, 2 in val, 2 in test — including `6765.jpg` (val) and
`6766.jpg` (test), consecutive file numbers in the same site folder, which is
exactly the pattern that suggests one subject.

**Fixed** (`train_production.grouped_split`): `UNK*` subjects are forced into
the **training split only** and are never evaluated, so an unresolvable grouping
cannot leak. The split now asserts zero subject overlap for train/val,
train/test and val/test.

| split | before | after |
|---|---|---|
| train | 1,522 | 1,526 |
| val | 480 | 478 |
| test | 467 | 465 (52 positives) |
| subject overlap | 0 recorded | 0 asserted |

`smartom_grouped_split.csv` gained an `unresolved_subject` column;
`results/smartom_grouped_split_prepolicy.csv` keeps the previous assignment.
`mega_ensemble.py`, `analyze_preds.py` and `rebuild_metrics.py` all exclude the
`UNK*` rows from evaluation, so the evaluated set is identical in every table
(`n_dropped_unk_test` records the count per run).

The models were trained before this change, so the 4 training-split `UNK`
images were already in training; dropping the 2 test images makes the
**evaluation** exactly consistent with the stated policy without retraining.

## 3. Image-level bootstrap — CONFIRMED, FIXED

**Claim:** resampling images understates uncertainty when a subject has several
images.

**Fixed** (`analyze_preds.py`): SMART-OM now uses a **subject-level cluster
bootstrap**, stratified by subject class, over 62 test clusters. Histopathology
still resamples images because the mirror exposes no patient/slide identifier —
that is a stated limitation, not an oversight. `bootstrap_ci.csv` gained
`resample` and `n_clusters` columns.

Effect: the SMART-OM sensitivity CI is wider than the image-level one, which is
the honest reading. Sensitivity remains the weakest quantity:

| run | accuracy [95% CI] | sensitivity [95% CI] |
|---|---|---|
| s3 | 91.4 [89.0, 93.7] | 59.6 [47.5, 72.0] |
| s5 | 90.1 [87.2, 92.7] | 75.0 [63.3, 86.5] |
| s11 | 86.2 [82.7, 89.5] | 71.2 [60.0, 82.0] |

## 4. Histopathology leakage / dedup stage — OPEN, UNCHANGED

The audit is right that the saved histopathology predictions came from the
original 5,192-image split and that `dedup_histo()` has not produced results
yet. Nothing was re-labelled here. Status: `dedup_histo()` is implemented and
verified locally (5,192 → 5,108 images, 0 cross-split hash overlap, 0
within-train duplicates); the `dedup` stage is queued behind `ablation_smart`
in `fetch_ablations.py`. Until it lands, every histopathology table must be
labelled **"file-level split, exact-hash dedup pending"**.

Patient/slide-level grouping remains impossible: the Kaggle mirror has no
patient or slide column and no filename convention that encodes one. This is
reported as a limitation.

## 5. Per-seed tables regenerated under the new policy — DONE

`rebuild_metrics.py` now excludes `UNK*` test rows and adds
`n_dropped_unk_test`; `make_tables.py` was re-run, so `metrics_runs.csv` (62
columns), `table_proposed.csv`, `table_ablation.csv`, `table_screening.csv` and
`bootstrap_ci.csv` are all on the same 465-image SMART-OM test set.

Proposed configuration, 3 seeds, validation-tuned threshold:

| dataset | accuracy | sensitivity | specificity | positive F1 | AUC |
|---|---|---|---|---|---|
| SMART-OM | 89.25 ± 2.69 | 68.59 ± 8.01 | 91.85 ± 3.63 | 59.10 ± 4.86 | 0.8983 |
| Histopathology | 87.83 ± 3.21 | 89.47 ± 5.57 | 82.80 ± 4.93 | 91.67 ± 2.52 | 0.9383 |

## Still open after Phase 1

| item | why it is not closed here |
|---|---|
| Histopathology dedup results | queued GPU stage; needs the kernel run to finish |
| Patient/slide-level histopathology grouping | identifier absent from the data mirror |
| Grad-CAM / explainability | not implemented (Phase 3) |
| External validation | no independent dataset available |
| SMART-OM sensitivity | 68.6% at the tuned threshold; no validation threshold reaches 90% — a modelling problem, not a reporting one |

## Reproduce

```bash
py -3 kaggle_run/rebuild_metrics.py      # per-seed rows, UNK policy applied
py -3 kaggle_run/make_tables.py          # tables + markdown
py -3 kaggle_run/analyze_preds.py        # subject-level bootstrap CIs
py -3 kaggle_run/mega_ensemble.py        # validation-frozen ensemble
```
