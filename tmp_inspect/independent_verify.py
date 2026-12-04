"""Independent verification of the reported ensemble metrics.

Read-only: loads the kernel-v6 prediction archives, re-derives the ensemble
from individual model probabilities, re-tunes the threshold on validation only
using the approved policy, and compares the result with the reported numbers.
No project artifact is written.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(HERE, "..", "kaggle_run", "results", "fresh_v6")
REPORTED = os.path.join(PRED, "mega_ensemble.json")


def f1_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    sens = rec
    spec = tn / (tn + fp) if tn + fp else 0.0
    acc = (tp + tn) / len(y)
    return dict(thr=thr, f1=f1, sens=sens, spec=spec, acc=acc,
                bal=(sens + spec) / 2, tn=tn, fp=fp, fn=fn, tp=tp)


def auc(y, p):
    """Rank-based AUC (Mann-Whitney), ties handled by average ranks."""
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    npos = int((y == 1).sum())
    nneg = int((y == 0).sum())
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def tune(yv, pv):
    best = None
    for k in range(91):
        thr = round(0.05 + 0.01 * k, 10)
        m = f1_at(yv, pv, thr)
        key = (m["f1"], m["sens"], thr)
        if best is None or key > best[0]:
            best = (key, m)
    return best[1]


def cohort(prefix):
    files = sorted(glob.glob(os.path.join(PRED, f"preds_{prefix}_s*.npz")))
    assert len(files) == 3, files
    ps, pvs, ys, yvs = [], [], [], []
    ref = None
    for f in files:
        d = np.load(f, allow_pickle=True)
        ps.append(d["p"].astype(float))
        pvs.append(d["pv"].astype(float))
        ys.append(d["y"])
        yvs.append(d["yv"])
        sig = (tuple(d["paths"]), tuple(d["val_paths"]),
               tuple(d["test_subjects"]), tuple(d["val_subjects"]))
        if ref is None:
            ref = sig
        else:
            assert sig == ref, f"alignment mismatch in {f}"
    for arr in ys[1:]:
        assert np.array_equal(arr, ys[0]), "test labels differ across seeds"
    for arr in yvs[1:]:
        assert np.array_equal(arr, yvs[0]), "val labels differ across seeds"
    p = np.mean(np.vstack(ps), axis=0)
    pv = np.mean(np.vstack(pvs), axis=0)
    return ys[0], p, yvs[0], pv, files, ref


def main():
    reported = json.load(open(REPORTED, encoding="utf-8"))
    ok = True
    out = {}
    for name, prefix, rkey in (("Histopathology", "proposed_histo", "Histopathology"),
                               ("SMART-OM", "proposed_smartom", "SMART-OM")):
        y, p, yv, pv, files, ref = cohort(prefix)
        thr = tune(yv, pv)
        test = f1_at(y, p, thr["thr"])
        a = auc(y, p)
        rep = reported[rkey]
        checks = {
            "n_test": (len(y), rep["n_test"]),
            "n_test_pos": (int((y == 1).sum()), rep["n_test_pos"]),
            "threshold": (thr["thr"], rep["threshold"]),
            "test_f1": (test["f1"], rep["frozen"]["f1"]),
            "test_auc": (a, rep["auc"]),
            "test_sens": (test["sens"], rep["frozen"]["sens"]),
            "test_spec": (test["spec"], rep["frozen"]["spec"]),
        }
        print(f"\n=== {name} ===")
        for k, (mine, theirs) in checks.items():
            same = (abs(float(mine) - float(theirs)) < 1e-9
                    if k != "n_test" and k != "n_test_pos" else mine == theirs)
            ok &= same
            print(f"{k:12s} mine={mine!r:22s} reported={theirs!r:22s} {'OK' if same else 'MISMATCH'}")
        print(f"val n={len(yv)} val_pos={int((yv==1).sum())} "
              f"test_subjects∩val_subjects={len(set(ref[2]) & set(ref[3]))}")
        out[name] = dict(test=test, auc=a, tuned=thr,
                         n_val=len(yv), n_val_pos=int((yv == 1).sum()),
                         subject_overlap=len(set(ref[2]) & set(ref[3])),
                         n_models=len(files)),

    print("\nOVERALL:", "ALL RECOMPUTED VALUES MATCH" if ok else "DISCREPANCY FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
