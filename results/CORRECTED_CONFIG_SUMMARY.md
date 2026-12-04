# Corrected Pipeline Configuration — FROZEN

## Source Code
- `kaggle_run/train_production.py`: STAGE='main'; saves yv/pv/val_paths; threshold_source: 'validation'; grouped_split() with StratifiedGroupKFold; UNK* forced into training only
- `kaggle_run/mega_ensemble.py`: 3-state threshold logic:
  1. 'val' — when all models have val predictions (yv/pv). The ensemble's mean validation probability is tuned on validation, frozen, and applied once to test.
  2. 'val_seed' — the group has no saved validation predictions (old runs), so the frozen threshold is the mean of the per-seed validation-tuned thresholds recorded in results/metrics_runs.csv.
  3. 'none' — neither available: only @0.5 and AUC are reported.
- `kaggle_run/rebuild_metrics.py`: Excludes UNK test rows, adds n_dropped_unk_test
- `kaggle_run/analyze_preds.py`: Subject-level cluster bootstrap (62 clusters SMART-OM); image-level for histopathology (acknowledged limitation)

## Data Splits
- SMART-OM grouped split: train 1526 / val 478 / test 465
- Zero subject overlap assertions (train/val, train/test, val/test)
- UNK* subjects forced into training, dropped from evaluation

## Ensembles
- Current mega_ensemble.json: threshold_source = 'val_seed' (old runs without val predictions)
- With corrected main experiment: threshold_source = 'val'
- Ensemble AUC 0.9098 is slightly below best individual seed 0.9100
- Should NOT claim ensembling improves discrimination. Its potential value may be prediction stability or threshold behavior, which needs separate evidence.

## Bootstrap
- SMART-OM: subject-level cluster bootstrap, 62 clusters, 21 metric-CI rows
- Histopathology: image-level (126 images), 21 metric-CI rows
- Limitation: histo bootstrap cannot be patient-level (no IDs in mirror — reported as limitation)

## Archived Old Results
- results/archived_old_main/: original experiment outputs
- results/archived_smartom_ablation/: seven SMART-OM ablation configurations
- results/archived_histo_ablation/: six histopathology ablation configurations

## Key Metric Corrections
- SMART-OM test-tuned: 92.72 → invalid (test leakage)
- SMART-OM corrected: 91.83 @ thr 0.563 (validation-frozen)
- Histopathology: 90.48 unchanged (already near-flat around optimal threshold)

## Pending
- Run corrected main experiment to generate fresh validation predictions
- Recalculate ensemble with threshold_source: 'val'
- Update REVISION.md AUC correction (0.8983 vs 0.9098)
## Threshold Objective — Frozen
- **Objective**: maximize validation F1
- **Candidate thresholds**: 0.05–0.95, step 0.01
- **Tie-break**: choose the threshold with the highest sensitivity; if still tied, choose the higher threshold
- **Test set**: used only once for final evaluation, never for threshold selection
- **Minimum-sensitivity constraint**: None. Explicitly declared — no constraint imposed.
- **Pre-specified**: all decisions above must be recorded in configuration before inspecting corrected test results
- **Approval provenance**: the policy above was frozen on 2026-12-04 and applied once to test. The only owner authorization on record is a general instruction to complete outstanding work; it is **not** explicit policy-level approval. See `results/certification/threshold_policy.json` (`approval.explicit_policy_approval = false`, unsigned `sign_off`). Do not describe this policy as pre-registered or prospectively approved.
