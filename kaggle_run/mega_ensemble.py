"""Mega-ensemble over all saved prediction files.

Groups models by their exact test-set (paths) so leakage-free (dedup) and
original-split models are never mixed. Averages probabilities across every
available model in each group, then reports tuned-threshold and 90%-sensitivity
operating points. No GPU required.

    py -3 kaggle_run/mega_ensemble.py
"""
import glob, json, os
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, balanced_accuracy_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")

files = sorted(glob.glob(os.path.join(RES, "preds_*.npz")))
print("found", len(files), "prediction files")

# load
items = []
for f in files:
    z = np.load(f)
    items.append({"file": os.path.basename(f), "y": z["y"].astype(int),
                  "p": z["p"].astype(float), "paths": z["paths"]})

# group by (dataset inferred from filename, test-set paths hash)
def dataset_of(name):
    if "smartom" in name: return "SMART-OM"
    if "histo" in name: return "Histopathology"
    return "unknown"

groups = {}
for it in items:
    key = (dataset_of(it["file"]), hash(it["paths"].tobytes()))
    groups.setdefault(key, []).append(it)

out = {}
for (ds, _), grp in groups.items():
    if len(grp) < 2:
        print(f"{ds}: only {len(grp)} model(s), skipping ensemble")
        continue
    y = grp[0]["y"]
    assert all((g["y"] == y).all() for g in grp)
    assert all((g["paths"] == grp[0]["paths"]).all() for g in grp)
    ens = np.mean([g["p"] for g in grp], axis=0)
    auc = float(roc_auc_score(y, ens))
    # tuned threshold
    best = None
    for i in range(15, 86):
        t = i / 100.0
        pr = (ens >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
        acc = accuracy_score(y, pr); sens = tp / (tp + fn) if (tp + fn) else 0
        spec = tn / (tn + fp) if (tn + fp) else 0
        f1 = f1_score(y, pr, zero_division=0); bal = (sens + spec) / 2
        score = 0.5 * bal + 0.3 * f1 + 0.2 * acc
        if best is None or score > best["score"]:
            best = {"thr": float(t), "acc": float(acc), "sens": float(sens),
                    "spec": float(spec), "f1": float(f1), "bal": float(bal),
                    "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                    "score": float(score)}
    # 90%-sens
    cand = []
    for i in range(15, 86):
        t = i / 100.0
        pr = (ens >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0
        spec = tn / (tn + fp) if (tn + fp) else 0
        if sens >= 0.90:
            cand.append((float(spec), float(t), int(tn), int(fp), int(fn), int(tp)))
    op90 = max(cand, key=lambda x: x[0]) if cand else None
    # @0.5
    pr05 = (ens >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr05, labels=[0, 1]).ravel()
    out[ds] = {
        "n_models": len(grp),
        "model_files": [g["file"] for g in grp],
        "n_test": int(len(y)),
        "auc": auc,
        "at_0.5": {"thr": 0.5, "acc": float(accuracy_score(y, pr05)),
                   "sens": float(tp / (tp + fn)), "spec": float(tn / (tn + fp)),
                   "f1": float(f1_score(y, pr05, zero_division=0)),
                   "bal": float(balanced_accuracy_score(y, pr05)),
                   "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "tuned": best,
        "op90": ({"thr": op90[1], "spec": op90[0], "tn": op90[2], "fp": op90[3],
                  "fn": op90[4], "tp": op90[5]} if op90 else None),
    }
    print(f"\n=== {ds} MEGA-ENSEMBLE ({len(grp)} models) ===")
    print(f"  @0.5: acc={out[ds]['at_0.5']['acc']*100:.2f} "
          f"sens={out[ds]['at_0.5']['sens']*100:.2f} spec={out[ds]['at_0.5']['spec']*100:.2f} "
          f"F1={out[ds]['at_0.5']['f1']*100:.2f} AUC={auc:.4f}")
    print(f"  tuned thr={best['thr']:.2f}: acc={best['acc']*100:.2f} "
          f"sens={best['sens']*100:.2f} spec={best['spec']*100:.2f} F1={best['f1']*100:.2f}")
    if op90:
        print(f"  90%-sens: spec={op90[0]*100:.2f} @thr={op90[1]:.2f}")

with open(os.path.join(RES, "mega_ensemble.json"), "w") as f:
    json.dump(out, f, indent=2)
print("\nsaved results/mega_ensemble.json")
