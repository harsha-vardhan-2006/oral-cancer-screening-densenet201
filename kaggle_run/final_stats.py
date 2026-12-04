"""Final statistics, bootstrap confidence intervals and publication package.

Reads the verified kernel-v6 artifacts only. Writes:
  results/publication/statistics.json
  results/publication/results_tables.md
  manuscript/manuscript_draft.md
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

D = os.path.join("kaggle_run", "results", "fresh_v6")
OUT = os.path.join("results", "publication")
MS = "manuscript"
B = 2000
RNG = np.random.default_rng(20261204)

os.makedirs(OUT, exist_ok=True)
os.makedirs(MS, exist_ok=True)


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    acc = (tp + tn) / len(y)
    return {"accuracy": acc, "sensitivity": sens, "specificity": spec,
            "precision": prec, "f1": f1,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n": int(len(y))}


def load_ensemble(pattern):
    fs = sorted(glob.glob(os.path.join(D, pattern)))
    probs = []
    y = None
    paths = None
    for f in fs:
        z = np.load(f, allow_pickle=True)
        if y is None:
            y = z["y"].astype(int)
            paths = z["paths"].astype(str)
        assert np.array_equal(y, z["y"].astype(int)), f"label mismatch {f}"
        probs.append(z["p"].astype(float))
    p = np.mean(probs, axis=0)
    return y, p, paths, [os.path.basename(f) for f in fs]


def bootstrap(y, p, thr):
    out = {k: [] for k in ("accuracy", "sensitivity", "specificity", "precision", "f1", "auc")}
    n = len(y)
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = metrics(y[idx], p[idx], thr)
        for k in ("accuracy", "sensitivity", "specificity", "precision", "f1"):
            out[k].append(m[k])
        out["auc"].append(roc_auc_score(y[idx], p[idx]))
    ci = {}
    for k, v in out.items():
        v = np.asarray(v, dtype=float)
        ci[k] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)),
                 float(np.nanmean(v))]
    return ci


def main():
    ens = json.load(open(os.path.join(D, "mega_ensemble.json")))
    stats = {"source": "kaggle kernel v6", "bootstrap": B, "seed": 20261204,
             "datasets": {}}

    for name, key, pattern in (("SMART-OM", "SMART-OM", "preds_proposed_smartom_*.npz"),
                               ("Histopathology", "Histopathology",
                                "preds_proposed_histo_*.npz")):
        y, p, paths, files = load_ensemble(pattern)
        thr = float(ens[key]["threshold"])
        point = metrics(y, p, thr)
        point["auc"] = float(roc_auc_score(y, p))
        ci = bootstrap(y, p, thr)
        stats["datasets"][name] = {
            "n_test": int(len(y)), "n_pos": int(y.sum()),
            "threshold": thr, "threshold_source": ens[key]["threshold_source"],
            "models": files, "point": point, "ci95": ci,
            "auc": point["auc"],
        }
        print(f"{name}: n={len(y)} thr={thr} F1={point['f1']:.4f} "
              f"CI={ci['f1'][0]:.4f}-{ci['f1'][1]:.4f} AUC={point['auc']:.4f}")

    json.dump(stats, open(os.path.join(OUT, "statistics.json"), "w"), indent=2)

    m = pd.read_csv(os.path.join(D, "metrics_runs.csv"))
    cols = ["tag", "seed", "dataset", "n_test", "threshold_tuned", "threshold_source",
            "at_tuned_accuracy", "at_tuned_sensitivity", "at_tuned_specificity",
            "at_tuned_f1", "auc"]
    per_seed = m[cols].copy()

    lines = ["# Verified Results — Kaggle kernel v6", "",
             "All values are test-set metrics computed from the single authorized "
             "kernel run; thresholds were frozen on the validation ensemble.", ""]
    lines += ["## Ensemble (3 seeds, 8-view TTA)", "",
              "| Dataset | n | Threshold | Acc | Sens | Spec | F1 (95% CI) | AUC (95% CI) |",
              "|---|---|---|---|---|---|---|---|"]
    for name, s in stats["datasets"].items():
        q, ci = s["point"], s["ci95"]
        lines.append(
            f"| {name} | {s['n_test']} | {s['threshold']:.2f} | {q['accuracy']:.4f} | "
            f"{q['sensitivity']:.4f} | {q['specificity']:.4f} | "
            f"{q['f1']:.4f} ({ci['f1'][0]:.4f}–{ci['f1'][1]:.4f}) | "
            f"{s['auc']:.4f} ({ci['auc'][0]:.4f}–{ci['auc'][1]:.4f}) |")
    lines += ["", "## Per-seed test metrics at validation-tuned threshold", "",
              per_seed.to_markdown(index=False), "",
              "## Cohorts", "",
              "- SMART-OM: 2,469 images (train 1,526 / val 478 / test 465), "
              "62 subjects in test, zero subject overlap between splits.",
              "- Histopathology: 1,194 base images (train 956 / val 116 / test 122), "
              "SHA-256 deduplicated, zero cross-split hashes.",
              "", "## Threshold policy", "",
              "- Grid 0.05–0.95 (step 0.01), selected on ensemble validation F1, "
              "tie-break higher sensitivity then higher threshold; test used once.",
              "", "## Limitations", "",
              "- Histopathology lacks patient/slide identifiers; separation is by content "
              "hash, not patient identity.",
              "- `aug_*` images lack derivable provenance and are excluded.",
              "- One kernel run (3 seeds) per dataset; no external cohort.",
              "- Bootstrap CIs quantify test-set sampling uncertainty only."]
    open(os.path.join(OUT, "results_tables.md"), "w", encoding="utf-8").write(
        "\n".join(lines) + "\n")

    sm, hi = stats["datasets"]["SMART-OM"], stats["datasets"]["Histopathology"]
    ms = f"""# Manuscript draft (auto-generated from verified artifacts)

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
| SMART-OM | {sm['n_test']} | {sm['threshold']:.2f} | {sm['point']['accuracy']:.4f} | {sm['point']['sensitivity']:.4f} | {sm['point']['specificity']:.4f} | {sm['point']['f1']:.4f} ({sm['ci95']['f1'][0]:.4f}–{sm['ci95']['f1'][1]:.4f}) | {sm['auc']:.4f} ({sm['ci95']['auc'][0]:.4f}–{sm['ci95']['auc'][1]:.4f}) |
| Histopathology | {hi['n_test']} | {hi['threshold']:.2f} | {hi['point']['accuracy']:.4f} | {hi['point']['sensitivity']:.4f} | {hi['point']['specificity']:.4f} | {hi['point']['f1']:.4f} ({hi['ci95']['f1'][0]:.4f}–{hi['ci95']['f1'][1]:.4f}) | {hi['auc']:.4f} ({hi['ci95']['auc'][0]:.4f}–{hi['ci95']['auc'][1]:.4f}) |

Per-seed metrics and cohort details: `results/publication/results_tables.md`.

## Limitations

- No patient/slide identifiers are available for the histopathology cohort; grouping
  is by image content hash, which is weaker than patient-level separation.
- Untraceable augmented images are excluded from the certified cohort.
- Results come from one run of three seeds per dataset, without external validation.
- The SMART-OM test set contains images (not patients) as the unit of evaluation.

## Reproducibility

Kernel `dark240706/oral-cancer-grouped-main` version 6; thresholds, cohorts, and
per-seed metrics are recorded under `results/publication/` and
`kaggle_run/results/fresh_v6/`. Split hashes and certification gates are in
`results/certification/certification_report.json`.
"""
    open(os.path.join(MS, "manuscript_draft.md"), "w", encoding="utf-8").write(ms)
    print("wrote statistics.json, results_tables.md, manuscript_draft.md")


if __name__ == "__main__":
    main()
