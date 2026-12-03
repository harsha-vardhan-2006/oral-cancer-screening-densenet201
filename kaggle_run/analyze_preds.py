"""Bootstrap confidence intervals from the saved test predictions.

    py -3 kaggle_run/analyze_preds.py [results]

Reads every preds_*.npz written by the kernel plus metrics_runs.csv (for the
validation-tuned threshold of that run) and writes results/bootstrap_ci.csv:

  run, dataset, seed, threshold, resample, n_clusters, metric, point, lo95, hi95

Point estimates are recomputed from the raw predictions, so they are
independent of anything the kernel printed.

Resampling unit
  SMART-OM has several images per subject, so resampling images independently
  understates the uncertainty (it treats correlated images as independent).
  When results/smartom_grouped_split.csv is available the bootstrap therefore
  resamples *subjects* with replacement, stratified by subject class
  (cluster bootstrap). Histopathology exposes no patient/slide identifier in the
  available mirror, so it falls back to the image-level stratified bootstrap --
  this is the residual limitation documented in README.md.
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
    """Image-level stratified bootstrap (independent images)."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    ip = RNG.choice(pos, size=len(pos), replace=True)
    ineg = RNG.choice(neg, size=len(neg), replace=True)
    return np.concatenate([ip, ineg])


def cluster_idx(y, groups):
    """Subject-level cluster bootstrap, stratified by subject class."""
    clusters = {}
    for i, g in enumerate(groups):
        clusters.setdefault(g, []).append(i)
    pos = [k for k, ix in clusters.items() if y[ix].max() == 1]
    neg = [k for k, ix in clusters.items() if y[ix].max() == 0]
    pick = list(RNG.choice(pos, size=len(pos), replace=True)) + \
           list(RNG.choice(neg, size=len(neg), replace=True))
    idx = []
    for k in pick:
        idx.extend(clusters[k])
    return np.asarray(idx)


def subject_map(root):
    f = root / "smartom_grouped_split.csv"
    if not f.exists():
        return {}
    sdf = pd.read_csv(f)
    return dict(zip(sdf["image_path"].astype(str), sdf["subject"].astype(str)))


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
    subj = subject_map(root)

    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        y, p = d["y"].astype(int), d["p"].astype(float)
        paths = d["paths"].astype(str) if "paths" in d.files else None
        stem = pathlib.Path(f).stem                      # preds_<tag>_s<seed>
        tag, seed = stem[len("preds_"):].rsplit("_s", 1)
        thr = thr_of.get((tag, int(seed)), 0.5)
        dataset = "SMART-OM" if "smart" in tag else "Histopathology"

        # same subject policy as rebuild_metrics / mega_ensemble: UNK* is
        # train-only, so it is excluded from the evaluated set
        if dataset == "SMART-OM" and paths is not None:
            keep = np.array([not subj.get(x, "").upper().startswith("UNK")
                             for x in paths])
            y, p, paths = y[keep], p[keep], paths[keep]

        # resampling unit: subject clusters when every row maps to a subject
        groups = np.array([subj.get(x, "") for x in paths]) if paths is not None else None
        use_clusters = groups is not None and all(groups) and len(set(groups)) < len(y)
        resample = "subject" if use_clusters else "image"
        n_clusters = int(len(set(groups))) if use_clusters else int(len(y))

        pt = point_metrics(y, p, thr)
        boot = {k: [] for k in pt}
        for _ in range(B):
            idx = cluster_idx(y, groups) if use_clusters else stratified_idx(y)
            m = point_metrics(y[idx], p[idx], thr)
            for k in boot:
                boot[k].append(m[k])
        for k, v in pt.items():
            arr = np.array([x for x in boot[k] if not np.isnan(x)])
            lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan))
            rows.append({"run": tag, "dataset": dataset, "seed": int(seed),
                         "threshold": round(thr, 3), "n_test": len(y),
                         "n_test_pos": int(y.sum()), "resample": resample,
                         "n_clusters": n_clusters, "metric": k,
                         "point": round(float(v), 4),
                         "lo95": round(float(lo), 4), "hi95": round(float(hi), 4)})

    out = pd.DataFrame(rows).sort_values(["dataset", "run", "seed", "metric"])
    out.to_csv(root / "bootstrap_ci.csv", index=False)

    show = out[out.metric.isin(["accuracy", "sensitivity", "specificity", "macro_f1"])]
    print(show.pivot_table(index=["dataset", "run", "seed", "resample"],
                           columns="metric",
                           values="point").round(2).to_string())
    print(f"\n{len(files)} runs x {B} bootstrap resamples -> {root/'bootstrap_ci.csv'}")


if __name__ == "__main__":
    main()
