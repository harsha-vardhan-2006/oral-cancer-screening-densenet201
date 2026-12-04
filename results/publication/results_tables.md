# Verified Results — Kaggle kernel v6

All values are test-set metrics computed from the single authorized kernel run; thresholds were frozen on the validation ensemble.

## Ensemble (3 seeds, 8-view TTA)

| Dataset | n | Threshold | Acc | Sens | Spec | F1 (95% CI) | AUC (95% CI) |
|---|---|---|---|---|---|---|---|
| SMART-OM | 465 | 0.47 | 0.8753 | 0.8269 | 0.8814 | 0.5972 (0.4923–0.6853) | 0.9106 (0.8657–0.9490) |
| Histopathology | 122 | 0.48 | 0.9344 | 0.9565 | 0.8667 | 0.9565 (0.9247–0.9836) | 0.9670 (0.9327–0.9903) |

## Per-seed test metrics at validation-tuned threshold

| tag              |   seed | dataset        |   n_test |   threshold_tuned | threshold_source   |   at_tuned_accuracy |   at_tuned_sensitivity |   at_tuned_specificity |   at_tuned_f1 |      auc |
|:-----------------|-------:|:---------------|---------:|------------------:|:-------------------|--------------------:|-----------------------:|-----------------------:|--------------:|---------:|
| proposed_smartom |      3 | SMART-OM       |      465 |              0.62 | validation         |            0.922581 |               0.673077 |               0.953995 |      0.660377 | 0.892066 |
| proposed_smartom |      5 | SMART-OM       |      465 |              0.68 | validation         |            0.922581 |               0.384615 |               0.990315 |      0.526316 | 0.916372 |
| proposed_smartom |     11 | SMART-OM       |      465 |              0.6  | validation         |            0.913978 |               0.692308 |               0.941889 |      0.642857 | 0.906081 |
| proposed_histo   |      3 | Histopathology |      122 |              0.47 | validation         |            0.901639 |               0.945652 |               0.766667 |      0.935484 | 0.957246 |
| proposed_histo   |      5 | Histopathology |      122 |              0.57 | validation         |            0.885246 |               0.880435 |               0.9      |      0.920455 | 0.961232 |
| proposed_histo   |     11 | Histopathology |      122 |              0.66 | validation         |            0.92623  |               0.945652 |               0.866667 |      0.95082  | 0.96558  |

## Cohorts

- SMART-OM: 2,469 images (train 1,526 / val 478 / test 465), 62 subjects in test, zero subject overlap between splits.
- Histopathology: 1,194 base images (train 956 / val 116 / test 122), SHA-256 deduplicated, zero cross-split hashes.

## Threshold policy

- Grid 0.05–0.95 (step 0.01), selected on ensemble validation F1, tie-break higher sensitivity then higher threshold; test used once.

## Limitations

- Histopathology lacks patient/slide identifiers; separation is by content hash, not patient identity.
- `aug_*` images lack derivable provenance and are excluded.
- One kernel run (3 seeds) per dataset; no external cohort.
- Bootstrap CIs quantify test-set sampling uncertainty only.
