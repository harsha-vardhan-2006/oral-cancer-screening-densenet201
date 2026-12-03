"""Bootstrap confidence intervals from the saved test predictions.

    py -3 kaggle_run/analyze_preds.py [results]

Reads every preds_*.npz written by the kernel plus metrics_runs.csv (for the
validation-tuned threshold of that run) and writes results/bootstrap_ci.csv:

  run, dataset, seed, threshold, metric, point, lo95, hi95

Point estimates are recomputed from the raw predictions, so they are
independent of anything the kernel printed. Resampling is stratified by class
so sensitivity/specificity stay defined in small test sets (SMART-OM has only
~61 positives).
"""
import sys, pathlib, glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score

B = 2000
RNG = np.random.default_rng(20261203)


def point_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": np.nanmean([sens, spec]),
        "sensitivity": sens,
        "specificity": spec,
        "f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
    }


def stratified_idx(y):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    ip = RNG.choice(pos, size=len(pos), replace=True)
    ineg = RNG.choice(neg, size=len(neg), replace=True)
    return np.concatenate([ip, ineg])


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    files = sorted(glob.glob(str(root / "preds_*.npz")))
    if not files:
        sys.exit(f"no preds_*.npz in {root} - download the run first")

    thr_of = {}
    mr = root / "metrics_runs.csv"
    if mr.exists():
        df = pd.read_csv(mr)
        thr_of = {(r.tag, int(r.seed)): float(r.threshold_tuned)
                  for r in df.itertuples()}

    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        y, p = d["y"].astype(int), d["p"].astype(float)
        stem = pathlib.Path(f).stem                      # preds_<tag>_s<seed>
        tag, seed = stem[len("preds_"):].rsplit("_s", 1)
        thr = thr_of.get((tag, int(seed)), 0.5)
        dataset = "SMART-OM" if "smart" in tag else "Histopathology"

        pt = point_metrics(y, p, thr)
        boot = {k: [] for k in pt}
        for _ in range(B):
            idx = stratified_idx(y)
            m = point_metrics(y[idx], p[idx], thr)
            for k in boot:
                boot[k].append(m[k])
        for k, v in pt.items():
            arr = np.array([x for x in boot[k] if not np.isnan(x)])
            lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan))
            rows.append({"run": tag, "dataset": dataset, "seed": int(seed),
                         "threshold": round(thr, 3), "n_test": len(y),
                         "n_test_pos": int(y.sum()), "metric": k,
                         "point": round(float(v), 4),
                         "lo95": round(float(lo), 4), "hi95": round(float(hi), 4)})

    out = pd.DataFrame(rows).sort_values(["dataset", "run", "seed", "metric"])
    out.to_csv(root / "bootstrap_ci.csv", index=False)

    # compact view: accuracy / sensitivity / specificity at the tuned threshold
    show = out[out.metric.isin(["accuracy", "sensitivity", "specificity", "macro_f1"])]
    print(show.pivot_table(index=["dataset", "run", "seed"],
                           columns="metric",
                           values="point").round(2).to_string())
    print(f"\n{len(files)} runs x {B} bootstrap resamples -> {root/'bootstrap_ci.csv'}")


if __name__ == "__main__":
    main()
