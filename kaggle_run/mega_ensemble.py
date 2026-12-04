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
THR_GRID = [i / 100.0 for i in range(5, 96)]


class IntegrityError(RuntimeError):
    """Raised when a cohort/prediction integrity check fails.

    Raised (not sys.exit) so the checks are testable when main() is called
    directly; the __main__ guard converts it to a non-zero process exit.
    """


def dataset_of(name):
    if "smart" in name:
        return "SMART-OM"
    if "histo" in name:
        return "Histopathology"
    return "unknown"


def valid_binary_predictions(y, p):
    """Validate that probability predictions are proper binary values.

    Returns True if:
    - y is 1-D integer array with values in [0, 1]
    - p is 1-D float array with values in [0, 1]
    - y and p have the same shape
    """
    y = np.asarray(y)
    p = np.asarray(p)
    return (
        y.ndim == 1
        and p.ndim == 1
        and y.shape == p.shape
        and np.isfinite(p).all()
        and np.all((p >= 0.0) & (p <= 1.0))
        and np.isin(y, [0, 1]).all()
    )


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
    """Pick the operating threshold on a set whose labels are allowed to be used.

    Pre-registered policy (results/CORRECTED_CONFIG_SUMMARY.md):
      - objective: maximize F1
      - tie-break: highest sensitivity, then highest threshold
    """
    best = None
    for t in THR_GRID:
        m = metrics_at(labels, probs, t)
        if best is None or (m["f1"], m["sens"], m["thr"]) > \
                (best["f1"], best["sens"], best["thr"]):
            best = dict(m, score=float(m["f1"]))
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


def validate_provenance(paths, labels, subjects, split_csv, split_name,
                        allow_missing_subject=False):
    """Validate that paths/labels/subjects match the authoritative split CSV.

    Fail-closed: ANY of the following returns False (never a warning-then-pass):
      - split CSV missing, unreadable, or lacking a required column
      - duplicate image paths in the CSV
      - duplicate paths in the prediction cohort
      - a path absent from the CSV
      - a path whose split column is not ``split_name``
      - a label mismatch
      - a subject mismatch (or a subjects array of the wrong length)
    """
    if split_csv is None or not os.path.exists(split_csv):
        print(f"  {split_name}: PROVENANCE FAIL - no {split_csv} available for validation")
        return False
    try:
        sdf = pd.read_csv(split_csv)
    except Exception as e:  # malformed / unreadable CSV
        print(f"  {split_name}: PROVENANCE FAIL - cannot read {split_csv}: {e}")
        return False

    needed = ["image_path", "label"] + ([] if allow_missing_subject else ["subject"])
    for col in needed:
        if col not in sdf.columns:
            print(f"  {split_name}: PROVENANCE FAIL - {split_csv} missing column '{col}'")
            return False
    if "subject" not in sdf.columns:
        # Histopathology has no patient/slide id; train_production writes no
        # subject column there. The honest cohort subject is NOSUBJ.
        sdf["subject"] = "NOSUBJ"

    csv_paths = sdf["image_path"].astype(str)
    n_dup_csv = int(csv_paths.duplicated().sum())
    if n_dup_csv:
        print(f"  {split_name}: PROVENANCE FAIL - {n_dup_csv} duplicate paths in {split_csv}")
        return False

    path_set = set(csv_paths)
    label_map = dict(zip(csv_paths, sdf["label"].astype(int)))
    subj_map = dict(zip(csv_paths, sdf["subject"].astype(str)))
    split_map = (dict(zip(csv_paths, sdf["split"].astype(str)))
                 if "split" in sdf.columns else None)

    paths = [str(p) for p in paths]
    if len(set(paths)) != len(paths):
        print(f"  {split_name}: PROVENANCE FAIL - duplicate paths in prediction cohort")
        return False

    # Every path must occur in the authoritative CSV
    missing = [p for p in paths if p not in path_set]
    if missing:
        print(f"  {split_name}: PROVENANCE FAIL - {len(missing)} paths not in {split_csv}; "
              f"first 3: {missing[:3]}")
        return False

    # Every path must belong to the requested split
    if split_map is not None:
        wrong = [(p, split_map[p]) for p in paths if split_map.get(p) != split_name]
        if wrong:
            print(f"  {split_name}: PROVENANCE FAIL - {len(wrong)} records are not in split "
                  f"'{split_name}'; first 3: {wrong[:3]}")
            return False

    # Labels must match exactly (row order need not match the CSV)
    label_mismatches = [(p, int(labels[i]), label_map[p])
                        for i, p in enumerate(paths)
                        if int(labels[i]) != label_map[p]]
    if label_mismatches:
        print(f"  {split_name}: PROVENANCE FAIL - {len(label_mismatches)} label mismatches; "
              f"first 5: {label_mismatches[:5]}")
        return False

    # Subjects must match exactly
    if isinstance(subjects, str):
        subjects = [subjects] * len(paths)
    subjects = [str(s) for s in subjects]
    if len(subjects) != len(paths):
        print(f"  {split_name}: PROVENANCE FAIL - {len(subjects)} subject ids for "
              f"{len(paths)} paths")
        return False
    subj_mismatches = [(p, subjects[i], subj_map[p])
                       for i, p in enumerate(paths)
                       if subjects[i] != subj_map[p]]
    if subj_mismatches:
        print(f"  {split_name}: PROVENANCE FAIL - {len(subj_mismatches)} subject mismatches; "
              f"first 5: {subj_mismatches[:5]}")
        return False

    print(f"  {split_name}: provenance OK ({len(paths)} records, "
          f"{len(set(subjects))} subjects)")
    return True


def prepare_group(ds, grp):
    """Validate one ensemble group; return (keep_mask, n_dropped_unk).

    Raises IntegrityError on any length, cohort-equality, or provenance
    failure. Called for every group before any metrics are computed, so a
    failure anywhere emits no partial metrics.
    """
    keep = np.ones(len(grp[0]["y"]), dtype=bool)
    n_dropped = 0
    if ds == "SMART-OM":
        keep = ~unk_mask(grp[0]["paths"], os.path.join(RES, "smartom_grouped_split.csv"))
        n_dropped = int((~keep).sum())

    n_all = len(grp[0]["y"])
    for g in grp:
        for key in ("y", "p", "paths"):
            if len(g[key]) != n_all:
                raise IntegrityError(
                    f"{ds}: {key} length {len(g[key])} != {n_all} ({g['file']})")
        if "subject" in g and len(g["subject"]) != n_all:
            raise IntegrityError(
                f"{ds}: subject length {len(g['subject'])} != {n_all} ({g['file']})")

    y = grp[0]["y"][keep]
    default_subs = np.array(["NOSUBJ"] * n_all)
    paths_ref = grp[0]["paths"][keep]
    subs_ref = grp[0].get("subject", default_subs)[keep]
    for g in grp[1:]:
        if not np.array_equal(g["y"][keep], y):
            raise IntegrityError(f"{ds}: test labels disagree across models ({g['file']})")
        if not np.array_equal(g["paths"][keep], paths_ref):
            raise IntegrityError(f"{ds}: test paths disagree across models ({g['file']})")
        g_subs = g.get("subject", default_subs)[keep]
        if not np.array_equal(g_subs, subs_ref):
            raise IntegrityError(f"{ds}: test subjects disagree across models ({g['file']})")

    split_csv_test = os.path.join(
        RES, "smartom_grouped_split.csv" if ds == "SMART-OM" else "histo_split.csv")
    subs_for_check = grp[0].get("subject", default_subs)[keep]
    if not validate_provenance(grp[0]["paths"][keep], y, subs_for_check,
                               split_csv_test, "test",
                               allow_missing_subject=(ds != "SMART-OM")):
        raise IntegrityError(
            f"{ds}: provenance validation failed; test cohort integrity compromised")
    return keep, n_dropped


def main():
    files = sorted(glob.glob(os.path.join(RES, "preds_*.npz")))
    print("found", len(files), "prediction files")

    # per-run validation thresholds recorded by the kernel (leakage-free source)
    thr_of, op90_of = {}, {}
    mr = os.path.join(RES, "metrics_runs.csv")
    if os.path.exists(mr):
        try:
            df = pd.read_csv(mr)
            for r in df.itertuples():
                thr_of[(str(r.tag), int(r.seed))] = float(r.threshold_tuned)
                if pd.notna(getattr(r, "at_90sens_threshold", np.nan)):
                    op90_of[(str(r.tag), int(r.seed))] = float(r.at_90sens_threshold)
        except Exception as e:
            # Per-seed thresholds are only a FALLBACK source. A malformed file
            # must not fabricate thresholds or crash a valid run; it disables
            # the fallback, and the affected group then reports @0.5 only.
            print(f"WARNING: cannot read {mr}: {e}; per-seed threshold fallback disabled")
            thr_of, op90_of = {}, {}

    items = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        name = os.path.basename(f)
        stem = name[len("preds_"):-len(".npz")]
        tag, seed = stem.rsplit("_s", 1)
        it = {"file": name, "y": z["y"].astype(int), "p": z["p"].astype(float),
              "paths": z["paths"].astype(str), "tag": tag, "seed": int(seed)}
        if "test_subjects" in z.files:
            it["subject"] = z["test_subjects"].astype(str)
        if "yv" in z.files:                       # saved validation predictions
            it["yv"] = z["yv"].astype(int)
            it["pv"] = z["pv"].astype(float)
            it["val_paths"] = z["val_paths"].astype(str)
        if "val_subjects" in z.files:
            it["val_subjects"] = z["val_subjects"].astype(str)
        items.append(it)

    groups = {}
    for it in items:
        groups.setdefault((dataset_of(it["file"]), hash(it["paths"].tobytes())),
                          []).append(it)

    # ---- Phase 1: validate EVERY cohort before computing or printing metrics ----
    prepared = []
    for (ds, _), grp in groups.items():
        if len(grp) < 2:
            print(f"{ds}: only {len(grp)} model(s), skipping ensemble")
            continue
        keep, n_dropped = prepare_group(ds, grp)
        prepared.append((ds, grp, keep, n_dropped))

    # ---- Phase 2: compute metrics only after all cohorts passed ----
    out, legacy = {}, {}
    for ds, grp, keep, n_dropped in prepared:
        y = grp[0]["y"][keep]
        ens = np.mean([g["p"][keep] for g in grp], axis=0)
        print(f"\n=== {ds} ENSEMBLE ({len(grp)} models, n_test={len(y)}"
              f"{', dropped %d UNK-subject' % n_dropped if n_dropped else ''}) ===")
        auc = float(roc_auc_score(y, ens)) if len(set(y)) > 1 else None

        # ---- frozen threshold: validation only -------------------------
        # Verify all models have identical validation cohorts before using val threshold
        # Short-circuit: if any model is missing required fields, has_val = False
        required = ("yv", "pv", "val_paths", "val_subjects")
        has_all_fields = all(all(key in g for key in required) for g in grp)
        
        if not has_all_fields:
            has_val = False
        else:
            ref = grp[0]
            # Check every model passes validity + cohort integrity
            has_val = all(
                valid_binary_predictions(g["yv"], g["pv"])
                and np.array_equal(g["val_paths"], ref["val_paths"])
                and np.array_equal(g["yv"], ref["yv"])
                and np.array_equal(g["val_subjects"], ref["val_subjects"])
                and np.asarray(g["pv"]).shape == np.asarray(g["yv"]).shape
                for g in grp
            )

        if has_val:
            yv = grp[0]["yv"]
            pv = np.mean([g["pv"] for g in grp], axis=0)
            # Validate the mean probability too
            has_val = valid_binary_predictions(yv, pv)
        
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
    try:
        main()
    except IntegrityError as e:
        print(f"INTEGRITY FAILURE: {e}", file=sys.stderr, flush=True)
        sys.exit(1)