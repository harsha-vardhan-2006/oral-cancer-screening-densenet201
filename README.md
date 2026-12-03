# Oral Cancer Screening — DenseNet201 / SMART-OM (CVIP2026 Phase-II)

Repository: https://github.com/harsha-vardhan-2006/oral-cancer-screening-densenet201 (private)

Working folder for the manuscript *Computer-Aided Oral Cancer Screening with
DenseNet201 on Histopathological and SMART-OM Images* (paper ID 999).
Submission status: **3 Reject, 2 Weak accept (borderline)** — see `review.pdf`.

## Layout

| Path | Contents |
|---|---|
| `SMART_OM_Dataset_Technical_Validation-main/` | Public "technical validation" repo: README + 4 notebooks (split, tuning, training, testing), ResNet50, SMART-OM only |
| `ablation/` | `a0`–`a6` = cached frozen-DenseNet201 heads; `a7(final)` = end-to-end fine-tuning. Source of Tables 3–5 |
| `models/` | Cross-architecture comparison (ResNet18, EfficientNet-B0/B3, DenseNet201, PiT, SVM). Source of Tables 6–8 |
| `found_notebooks/` | Figure sources recovered from the local machine — see its `CATALOG.md` |
| `kaggle_run/` | Production kernel for the subject-grouped re-run (see below) |
| `papers/` | Reference PDFs |
| `review.pdf` | The five reviews |
| `*.pdf` (root) | The submitted manuscript |

## Known code ↔ manuscript discrepancies

Verify each before resubmitting; reviewers 2–5 raise versions of all of them.

1. **§2.4 "Duplicate removal and split assignment … to reduce the risk of data
   leakage"** — no such code exists. The only dedupe is
   `.drop_duplicates("image_path")` in `a7`; there is no subject-level split
   anywhere in the corpus.
2. **§2.8 "class imbalance was addressed using weighted random sampling and
   focal loss"** — `a7` sets `SMART_USE_BALANCED_SAMPLER = False`. For SMART-OM
   only capped loss weights `[0.60, 1.58]` were applied against a 1510:229
   imbalance.
3. **Table 3/4/5, final row "+ validation-selected threshold"** — that row is
   not a one-variable step. `a0`–`a6` train heads on cached frozen features;
   `a7` fine-tunes the backbone with a different optimizer schedule and focal
   loss. The jump is dominated by unfreezing, not by the threshold.
4. **Table 7** — the proposed DenseNet201 row (test = 430 non-cancer / 64 cancer,
   from `a7`) was measured on a different SMART-OM split than the baselines
   (429 / 65, from `models/`). Same function, different `stratify_key`.
5. **§2.2 histopathology "divided into training, validation, and test sets"** —
   the splits are read from a third-party Kaggle mirror
   (`ashenafifasilkebede/dataset`); they were not generated here. Its train split
   is balanced (2511/2435) while val (92/28) and test (95/31) are ~75% cancer.

## The re-run (`kaggle_run/`)

`train_production.py` is a Kaggle script kernel that fixes the two structural
problems the reviews hinge on:

- **Subject-grouped SMART-OM split.** 329 subject groups parsed from filenames,
  `StratifiedGroupKFold` with the same 13.1% positive rate in every split and
  **zero subjects shared** between train/val/test. Verified locally and in the
  smoke run.
- **Single-variable ablation**, each row scored at threshold 0.5 *and* at a
  validation-tuned threshold, plus a fixed-90%-sensitivity operating point.

Kernels (private, Tesla T4) — one per stage, so a push never cancels a run:

| stage | kernel | does |
|---|---|---|
| `main` | `dark240706/oral-cancer-grouped-main` | paper config, 3 seeds x 2 datasets |
| `ablation_smart` | `dark240706/oral-cancer-ablation-smart` | 7-row ladder, seed 3 |
| `ablation_histo` | `dark240706/oral-cancer-ablation-histo` | 7-row ladder, seed 3 |
| `dedup` | `dark240706/oral-cancer-dedup-histo` | histopathology on the leakage-free split (3 seeds) |
| `main_convnext` / `main_effnetv2` / `main_swin` | `dark240706/oral-cancer-*` | diverse-backbone comparison, SMART-OM |

**Headline result of the re-run:** SMART-OM survives the subject-grouped split
unchanged (89.25 ± 2.69 vs the published 89.07); histopathology does not
(87.83 ± 3.21 vs the published 92.06, a single-seed file-level number). See
`REVISION.md` for the full table, bootstrap CIs and response-letter wording,
and `results/audit_fixes.md` for the Phase-1 corrections.

**Leakage audit (verified twice):** SMART-OM has zero subject overlap across
splits. Histopathology's official mirror contained 7 duplicate groups spanning
more than one split (4 with conflicting labels) — fixed by `dedup_histo()`;
the leakage-free re-run is stage `dedup`, queued behind the ablations.

**Ensemble of the 3 seeds, threshold frozen on validation (no retraining):**
SMART-OM 89.25 → 91.83 (thr 0.56); Histopathology 87.83 → 90.48 (thr 0.60).
See `results/mega_ensemble.json`.

> An earlier revision of this file quoted SMART-OM 92.72 at thr 0.62. That
> threshold was chosen on the *test* labels by `mega_ensemble.py` and is **not
> a valid result**; the script has been rewritten to use validation only. The
> corrected figure is 91.83 with the threshold frozen at the mean of the
> per-seed validation thresholds.

**In flight for more accuracy (queued, ~1 day):** 8-view TTA + backbone
comparison (ConvNeXt-Tiny, EfficientNetV2-S, Swin-Tiny) on the clean split.
Overall single-seed mean = (89.25 + 87.83) / 2 = 88.54.

## Phase-1 scientific-correctness fixes (4 Dec 2026)

The audit findings were verified in code and fixed; details and before/after
numbers are in `results/audit_fixes.md`.

| # | Finding | Status |
|---|---|---|
| 1 | `mega_ensemble.py` tuned its threshold on test labels | **Fixed** — threshold now comes from validation only (`val_seeded` fallback when old runs saved no validation predictions) |
| 2 | 8 SMART-OM images had unparseable subject IDs (`UNK*`) and landed in val/test | **Fixed** — forced to train-only; val 480→478, test 467→465, 0 subject overlap |
| 3 | Bootstrap CIs resampled images, not subjects | **Fixed** — SMART-OM now uses a subject-level cluster bootstrap (64 test subjects) |
| 4 | Histopathology has no patient/slide ID in the mirror | **Open** — reported as a limitation; byte-identical dedup is the strongest available check |
| 5 | Per-seed numbers included the 2 UNK test images | **Fixed** — `rebuild_metrics.py` excludes them; tables regenerated (62 columns, adds `n_dropped_unk_test`) |

New runs save validation predictions (`yv`, `pv`, `val_paths`) and the test/val
subject ids inside `preds_*.npz`, so the next ensemble can tune on the actual
validation ensemble instead of averaging per-seed thresholds.

```bash
py -3 kaggle_run/status.py            # where is the main run?
py -3 kaggle_run/status.py --wait     # wait, then download into results/
py -3 kaggle_run/fetch_log.py         # tail the log of the last run

py -3 kaggle_run/push.py ablation_smart   # push/restart one stage
py -3 kaggle_run/make_tables.py results/metrics_runs.csv   # tables -> CSV + markdown
py -3 kaggle_run/revision_pipeline.py     # unattended: wait, download, queue, tabulate
```

Stages are chosen by the `STAGE` constant in `train_production.py`; `push.py`
rewrites it into a temporary folder, so there is one source of truth. Each
finished run appends a row to `metrics_runs.csv`, so partial progress survives a
failure.

The account may hold **two** concurrent GPU sessions. A third push is rejected
with `Maximum batch GPU session count of 2 reached` in the *response body*, not
as an exception; `push.py` and `revision_pipeline.py` both check for it and the
pipeline retries every 5 minutes.

`make_tables.py` writes `table_ablation.csv`, `table_proposed.csv` and
`table_screening.csv` (mean ± std over seeds, all scores on the 0–100 scale used
in the manuscript). The ablation ladder is one variable per row:
`A0` plain GAP → `A1` +GeM → `A2` +adapter (dropout 0) → `A3` +dropout 0.30 →
`A4` +label smoothing → `A5` +class weights → `A6` +balanced sampler.

## Values already available for the revision

Thresholds selected on validation, from `a7` notebook outputs:

| | Histopathology | SMART-OM |
|---|---|---|
| threshold | 0.49 | 0.41 |
| criterion | 0.5·balAcc + 0.3·F1 + 0.2·Acc, sweep 0.15–0.85 step 0.01 | same |
| best epoch / early stop | 11 / 20 | 20 / 29 |
| focal γ, label smoothing | 1.1, 0.01 | 1.1, 0.01 |
| class weights | [1.00, 1.00] | [0.60, 1.58] |
| seed | 42 | 42 |
