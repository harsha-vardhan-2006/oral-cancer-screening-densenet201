"""Rebuild results/metrics_runs.csv from the saved predictions.

The first run's CSV was corrupted for the histopathology rows: at_90sens was
None for SMART-OM (so its flattened columns never existed) but a dict for
histopathology, so the appended histo rows shifted by one column. This script
recomputes every metric from preds_*.npz using the recovered thresholds and
writes a CSV with a fixed, complete column set.

    py -3 kaggle_run/rebuild_metrics.py
"""
import json, pathlib, csv
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score, confusion_matrix

ROOT = pathlib.Path("results")
RAW = ROOT / "metrics_runs.csv"
OUT = ROOT / "metrics_runs.csv"          # overwrite in place (backup first)
BACKUP = ROOT / "metrics_runs_raw_corrupt.csv"


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {"threshold": float(thr),
            "accuracy": float((tp + tn) / len(y)),
            "sensitivity": float(sens), "specificity": float(spec),
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "f1": float(f1_score(y, pred, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "n": int(len(y)), "n_pos": int(y.sum())}


def parse_raw():
    """Return per-run metadata + thresholds recovered from the corrupt CSV."""
    src = BACKUP if BACKUP.exists() else RAW
    lines = src.read_text().splitlines()
    out = {}
    for ln in lines[1:]:
        f = ln.split(",")
        tag, seed = f[0], int(f[1])
        meta = dict(best_epoch=int(f[3]), epochs_ran=int(f[4]),
                    n_train=int(f[5]), n_val=int(f[6]), n_test=int(f[7]),
                    n_train_pos=int(f[8]), n_val_pos=int(f[9]),
                    n_test_pos=int(f[10]), n_subjects_train=int(f[11]),
                    n_subjects_val=int(f[12]), n_subjects_test=int(f[13]),
                    threshold_tuned=float(f[14]))
        if tag.startswith("proposed_smartom"):
            meta["auc"] = float(f[16])
            meta["at_90sens"] = None          # no 90%-sens operating point on val
        else:
            meta["auc"] = float(f[15])
            tail = f[-15:]
            meta["at_90sens"] = {
                "threshold": float(tail[0]),
                "target_sensitivity": float(tail[13]),
                "val_specificity": float(tail[14]),
            }
        out[(tag, seed)] = meta
    return out


def unk_subject_paths():
    """SMART-OM test images whose subject could not be parsed (train-only policy)."""
    f = ROOT / "smartom_grouped_split.csv"
    if not f.exists():
        return set()
    sdf = pd.read_csv(f)
    unk = sdf["subject"].astype(str).str.upper().str.startswith("UNK")
    return set(sdf.loc[unk, "image_path"].astype(str))


def main():
    if not BACKUP.exists():
        RAW.rename(BACKUP)
    meta = parse_raw()
    unk_paths = unk_subject_paths()

    rows = []
    for (tag, seed), m in meta.items():
        d = np.load(ROOT / f"preds_{tag}_s{seed}.npz", allow_pickle=True)
        y, p = d["y"].astype(int), d["p"].astype(float)
        smart = "smart" in tag
        dataset = "SMART-OM" if smart else "Histopathology"

        n_dropped = 0
        if smart and unk_paths and "paths" in d.files:
            keep = np.array([str(x) not in unk_paths for x in d["paths"].astype(str)])
            n_dropped = int((~keep).sum())
            y, p = y[keep], p[keep]

        thr = m["threshold_tuned"]
        m05 = metrics_at(y, p, 0.5)
        mtu = metrics_at(y, p, thr)
        op = m["at_90sens"]
        if op is not None:
            m90 = dict(metrics_at(y, p, op["threshold"]), **op)
        else:
            m90 = None

        auc = float(roc_auc_score(y, p)) if len(set(y)) > 1 else None

        row = {"tag": tag, "seed": seed, "dataset": dataset,
               "best_epoch": m["best_epoch"], "epochs_ran": m["epochs_ran"],
               "n_train": m["n_train"], "n_val": m["n_val"], "n_test": int(len(y)),
               "n_train_pos": m["n_train_pos"], "n_val_pos": m["n_val_pos"],
               "n_test_pos": int(y.sum()),
               "n_subjects_train": m["n_subjects_train"],
               "n_subjects_val": m["n_subjects_val"],
               "n_subjects_test": m["n_subjects_test"],
               "n_dropped_unk_test": n_dropped,
               "threshold_tuned": thr, "auc": auc}
        for key, md in (("at_0.5", m05), ("at_tuned", mtu), ("at_90sens", m90)):
            if isinstance(md, dict):
                for k, v in md.items():
                    row[f"{key}_{k}"] = v
            else:
                # keep the column set complete
                for k in ("threshold", "accuracy", "sensitivity", "specificity",
                          "precision", "f1", "balanced_accuracy", "tn", "fp",
                          "fn", "tp", "n", "n_pos", "target_sensitivity",
                          "val_specificity"):
                    row[f"{key}_{k}"] = None
        rows.append(row)

    df = pd.DataFrame(rows)
    # fixed, complete column order
    base = ["tag", "seed", "dataset", "best_epoch", "epochs_ran", "n_train",
            "n_val", "n_test", "n_train_pos", "n_val_pos", "n_test_pos",
            "n_subjects_train", "n_subjects_val", "n_subjects_test",
            "n_dropped_unk_test", "threshold_tuned", "auc"]
    sub = ["threshold", "accuracy", "sensitivity", "specificity", "precision",
           "f1", "balanced_accuracy", "tn", "fp", "fn", "tp", "n", "n_pos",
           "target_sensitivity", "val_specificity"]
    cols = base + [f"{k}_{s}" for k in ("at_0.5", "at_tuned", "at_90sens") for s in sub]
    df = df.reindex(columns=cols)
    df.to_csv(OUT, index=False)
    print(f"wrote {len(df)} rows, {len(df.columns)} columns -> {OUT}")
    print(df[["tag", "seed", "dataset", "threshold_tuned",
              "at_tuned_accuracy", "at_tuned_sensitivity",
              "at_tuned_specificity", "at_tuned_f1",
              "at_90sens_threshold", "at_90sens_sensitivity"]].to_string(index=False))


if __name__ == "__main__":
    main()
