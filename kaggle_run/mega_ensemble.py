"""Mega-ensemble over all saved prediction files -- leakage-free thresholds.

Grouping
    Models are grouped by (dataset, exact test-set paths) so leakage-free
    (dedup) and original-split models are never mixed.

Threshold discipline (this is the fix for the audit finding)
    The test labels are NEVER used to pick a threshold. Precedence:
      1. "val"      -- every model in the group saved validation predictions
                       (yv/pv). The ensemble's mean validation probability is
                       tuned on the validation split, frozen, then applied once
                       to the test split.
      2. "val_seed" -- the group has no saved validation predictions (old runs),
                       so the frozen threshold is the mean of the per-model
                       validation-tuned thresholds recorded in
                       results/metrics_runs.csv.
      3. "none"     -- neither is available: only @0.5 and AUC are reported.
    The same rule is used for the 90%-sensitivity operating point.

Subject policy
    SMART-OM images whose subject identifier could not be parsed (UNK*) are
    kept in training only (see train_production.grouped_split). Any of them
    that appear in a saved test set are therefore dropped from the evaluated
    set here, so the reported numbers match the stated policy.

No GPU required.

    py -3 kaggle_run/mega_ensemble.py [results]
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, balanced_accuracy_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
THR_GRID = [i / 100.0 for i in range(15, 86)]


def dataset_of(name):
    if "smart" in name:
        return "SMART-OM"
    if "histo" in name:
        return "Histopathology"
    return "unknown"


def metrics_at(y, p, thr):
    pr = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    acc = (tp + tn) / len(y)
    f1 = f1_score(y, pr, zero_division=0)
    return {"thr": float(thr), "acc": float(acc), "sens": float(sens),
            "spec": float(spec), "f1": float(f1),
            "bal": float((sens + spec) / 2),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def tune_on(labels, probs):
    """Pick the operating threshold on a set whose labels are allowed to be used."""
    best = None
    for t in THR_GRID:
        m = metrics_at(labels, probs, t)
        score = 0.5 * m["bal"] + 0.3 * m["f1"] + 0.2 * m["acc"]
        if best is None or score > best["score"]:
            best = dict(m, score=float(score))
    return best


def op90_on(labels, probs):
    """Highest specificity threshold that still reaches 90% sensitivity."""
    cand = []
    for t in THR_GRID:
        m = metrics_at(labels, probs, t)
        if m["sens"] >= 0.90:
            cand.append(m)
    if not cand:
        return None
    return max(cand, key=lambda m: m["spec"])


def unk_mask(paths, split_csv):
    """True for rows whose SMART-OM subject could not be parsed (UNK*)."""
    if split_csv is None or not os.path.exists(split_csv):
        return np.zeros(len(paths), dtype=bool)
    sdf = pd.read_csv(split_csv)
    subj = dict(zip(sdf["image_path"].astype(str), sdf["subject"].astype(str)))
    return np.array([str(subj.get(str(p), "")).upper().startswith("UNK")
                     for p in paths], dtype=bool)


def main():
    files = sorted(glob.glob(os.path.join(RES, "preds_*.npz")))
    print("found", len(files), "prediction files")

    # per-run validation thresholds recorded by the kernel (leakage-free source)
    thr_of, op90_of = {}, {}
    mr = os.path.join(RES, "metrics_runs.csv")
    if os.path.exists(mr):
        df = pd.read_csv(mr)
        for r in df.itertuples():
            thr_of[(str(r.tag), int(r.seed))] = float(r.threshold_tuned)
            if pd.notna(getattr(r, "at_90sens_threshold", np.nan)):
                op90_of[(str(r.tag), int(r.seed))] = float(r.at_90sens_threshold)

    items = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        name = os.path.basename(f)
        stem = name[len("preds_"):-len(".npz")]
        tag, seed = stem.rsplit("_s", 1)
        it = {"file": name, "y": z["y"].astype(int), "p": z["p"].astype(float),
              "paths": z["paths"].astype(str), "tag": tag, "seed": int(seed)}
        if "yv" in z.files:                       # saved validation predictions
            it["yv"] = z["yv"].astype(int)
            it["pv"] = z["pv"].astype(float)
            it["val_paths"] = z["val_paths"].astype(str)
        items.append(it)

    groups = {}
    for it in items:
        groups.setdefault((dataset_of(it["file"]), hash(it["paths"].tobytes())),
                          []).append(it)

    out, legacy = {}, {}
    for (ds, _), grp in groups.items():
        if len(grp) < 2:
            print(f"{ds}: only {len(grp)} model(s), skipping ensemble")
            continue

        # ---- optional UNK-subject exclusion (SMART-OM subject policy) ----
        keep = np.ones(len(grp[0]["y"]), dtype=bool)
        n_dropped = 0
        if ds == "SMART-OM":
            keep = ~unk_mask(grp[0]["paths"], os.path.join(RES, "smartom_grouped_split.csv"))
            n_dropped = int((~keep).sum())

        y = grp[0]["y"][keep]
        assert all(np.array_equal(g["y"][keep], y) for g in grp), "test sets disagree"
        ens = np.mean([g["p"][keep] for g in grp], axis=0)
        print(f"\n=== {ds} ENSEMBLE ({len(grp)} models, n_test={len(y)}"
              f"{', dropped %d UNK-subject' % n_dropped if n_dropped else ''}) ===")
        auc = float(roc_auc_score(y, ens)) if len(set(y)) > 1 else None

        # ---- frozen threshold: validation only -------------------------
        has_val = all("yv" in g for g in grp) and all(
            np.array_equal(g["val_paths"], grp[0]["val_paths"]) for g in grp)
        if has_val:
            yv = grp[0]["yv"]
            pv = np.mean([g["pv"] for g in grp], axis=0)
            thr_src, thr = "val", tune_on(yv, pv)["thr"]
            op90 = op90_on(yv, pv)
            print(f"  threshold tuned on VALIDATION ensemble (n_val={len(yv)})")
        else:
            avail = [thr_of.get((g["tag"], g["seed"])) for g in grp]
            if all(a is not None for a in avail):
                thr_src = "val_seed"
                thr = float(np.mean(avail))
                o90 = [op90_of.get((g["tag"], g["seed"])) for g in grp]
                op90 = None
                if all(o is not None for o in o90):
                    # per-seed val 90%-sens thresholds averaged; metrics at that thr
                    op90 = {"thr": float(np.mean(o90))}
                print(f"  threshold = mean of per-seed VALIDATION thresholds "
                      f"{[round(a, 2) for a in avail]} -> {thr:.3f}")
            else:
                thr_src, thr, op90 = "none", None, None
                print("  no validation predictions or validation thresholds available; "
                      "reporting @0.5 only")

        rec = {"n_models": len(grp), "model_files": [g["file"] for g in grp],
               "n_test": int(len(y)), "n_test_pos": int(y.sum()),
               "n_dropped_unk": n_dropped, "auc": auc,
               "threshold_source": thr_src, "threshold": thr,
               "at_0.5": metrics_at(y, ens, 0.5)}
        if thr is not None:
            rec["frozen"] = metrics_at(y, ens, thr)
            rec["op90"] = (dict(metrics_at(y, ens, op90["thr"]),
                                thr=op90["thr"]) if op90 else None)

        # keep the legacy shape for the tables produced before this fix
        legacy[("smartom" if ds == "SMART-OM" else "histo")] = {
            "n": int(len(y)), "auc": auc,
            "threshold_source": thr_src,
            "at_0.5": rec["at_0.5"],
            "tuned": (dict(rec["frozen"], score=None) if thr is not None else None),
            "op90": rec.get("op90"),
        }

        for k in ("at_0.5", "frozen"):
            if k in rec and rec[k]:
                m = rec[k]
                print(f"  {'@0.5 ' if k == 'at_0.5' else '@%.2f' % m['thr']:>6} "
                      f"acc={m['acc']*100:.2f} sens={m['sens']*100:.2f} "
                      f"spec={m['spec']*100:.2f} F1={m['f1']*100:.2f}")
        out[ds] = rec

    with open(os.path.join(RES, "mega_ensemble.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(RES, "ensemble_metrics.json"), "w") as f:
        json.dump(legacy, f, indent=2)
    print("\nsaved results/mega_ensemble.json and results/ensemble_metrics.json")


if __name__ == "__main__":
    main()
