# Manuscript draft (auto-generated from verified artifacts)

**Status:** DRAFT — numbers generated directly from kernel v6 outputs; prose requires
author review. Generated 2026-12-04.

## Methods (summary)

DenseNet-201 (ImageNet-initialized), 384×384 input, 8-view test-time augmentation,
class-weighted focal loss (γ=1.1) with label smoothing (0.01) and dropout (0.30),
three seeds (3, 5, 11). SMART-OM uses subject-grouped stratified splits; the
histopathology cohort uses base images only with SHA-256 deduplication (test > val >
train priority). Ensemble probabilities are the mean of the three seeds. Decision
thresholds maximize validation F1 on a 0.05–0.95 grid (tie-break: higher sensitivity,
then higher threshold) and are applied once to the test set.

## Results

| Dataset | n_test | Threshold | Accuracy | Sensitivity | Specificity | F1 (95% CI) | AUC (95% CI) |
|---|---|---|---|---|---|---|---|
| SMART-OM | 465 | 0.47 | 0.8753 | 0.8269 | 0.8814 | 0.5972 (0.4923–0.6853) | 0.9106 (0.8657–0.9490) |
| Histopathology | 122 | 0.48 | 0.9344 | 0.9565 | 0.8667 | 0.9565 (0.9247–0.9836) | 0.9670 (0.9327–0.9903) |

Per-seed metrics and cohort details: `results/publication/results_tables.md`.

## Limitations

- No patient/slide identifiers are available for the histopathology cohort; grouping
  is by image content hash, which is weaker than patient-level separation.
- Untraceable augmented images are excluded from the certified cohort.
- Results come from one run of three seeds per dataset, without external validation.
- The SMART-OM test set contains images (not patients) as the unit of evaluation.
- The decision-threshold rule was fixed during remediation and applied once to the
  test set; it was not prospectively pre-registered or independently approved before
  test evaluation (`results/certification/threshold_policy.json`).

## Reproducibility

Kernel `dark240706/oral-cancer-grouped-main` version 6; thresholds, cohorts, and
per-seed metrics are recorded under `results/publication/` and
`kaggle_run/results/fresh_v6/`. Split hashes and certification gates are in
`results/certification/certification_report.json`.
