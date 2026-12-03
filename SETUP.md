# Setup & Reproduction Guide

## 1. Environment

- Python 3.10+ with `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `Pillow`.
- Kaggle account with API token; GPU quota (2 concurrent T4 sessions).
- All commands run from the project root.

```bash
pip install -r requirements.txt   # if present; else install the libs above
```

## 2. Kaggle authentication

Place the access token at `C:/SPB_Data/.kaggle/access_token` (Windows) or
`~/.kaggle/access_token`. Then:

```bash
export KAGGLE_API_TOKEN=$(cat /path/to/access_token)   # or set in shell
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; KaggleApi().authenticate(); print('ok')"
```

Account used: `dark240706`. Datasets: `dark240706/smarttom` (SMART-OM mirror).

## 3. Repository layout

| Path | Purpose |
|---|---|
| `kaggle_run/train_production.py` | Production kernel (STAGE constant selects what runs) |
| `kaggle_run/push.py` | Push one stage as its own kernel (never cancels a running run) |
| `kaggle_run/fetch_ablations.py` | Unattended pipeline: ablations → dedup → backbones → merge/tabulate/ensemble |
| `kaggle_run/mega_ensemble.py` | No-GPU ensemble over all saved `preds_*.npz` |
| `kaggle_run/make_tables.py` | Tables from `metrics_runs.csv` |
| `kaggle_run/analyze_preds.py` | Bootstrap CIs from saved predictions |
| `results/` | Splits, metrics, predictions, tables |
| `REVISION.md` | Review→change matrix, headline results, response-letter wording |
| `README.md` | Discrepancies, headline result, usage |

## 4. Running a stage

Stages: `smoke | main | ablation_smart | ablation_histo | dedup |
main_convnext | main_effnetv2 | main_swin`.

```bash
# push one stage (creates its own kernel id)
python kaggle_run/push.py main
python kaggle_run/push.py ablation_smart

# poll + download
python kaggle_run/status.py
python kaggle_run/status.py --wait

# full unattended pipeline
python kaggle_run/fetch_ablations.py          # foreground (hours)
# or run in BACKGROUND and tail kaggle_run/fetch_ablations.log
```

The account allows **2 concurrent GPU sessions**; a third push is rejected with
`Maximum batch GPU session count of 2 reached` (surfaced by `push.py`).

## 5. Reproducing the headline numbers

- SMART-OM grouped split: 329 subjects, zero overlap, 13.1% positives per split.
  8 images with unparseable subject ids (`UNK*`) are train-only and never
  evaluated, so an unresolved grouping cannot leak.
- Histopathology: official mirror split, then `dedup_histo()` removes cross-split
  leakage and conflicting-label noise (dedup stage queued).
- 3 seeds (3, 5, 11); tuned threshold on validation; 8-view TTA at test time.
- Ensemble (probability averaging) of the 3 seeds with the threshold frozen on
  validation only: SMART-OM 91.83, Histopathology 90.48.

```bash
python kaggle_run/mega_ensemble.py   # no GPU; uses results/preds_*.npz
```

## 6. Key results (current)

| Method | SMART-OM | Histopathology |
|---|---|---|
| Single-seed mean | 89.25 ± 2.69 | 87.83 ± 3.21 |
| 3-seed ensemble (val-frozen threshold) | 91.83 | 90.48 |
| + diverse backbones + 8-view TTA | pending (queued) | pending (queued) |

SMART-OM test counts are 465 after the unresolved-subject policy. See
`REVISION.md` for the full table, bootstrap CIs and response-letter wording, and
`results/audit_fixes.md` for the Phase-1 corrections.
