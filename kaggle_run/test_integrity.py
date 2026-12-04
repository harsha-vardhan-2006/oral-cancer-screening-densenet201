"""Adversarial integrity tests for kaggle_run/mega_ensemble.py.

Every test calls the real functions (or the real main() via a synthetic results
directory). No mocks of the code under test.

Run:  py -3 kaggle_run/test_integrity.py
Exit: 0 only if every case passes.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mega_ensemble as me  # noqa: E402

MEGA_PATH = os.path.join(HERE, "mega_ensemble.py")
RESULTS = []


def check(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - report any failure
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"FAIL  {name}  -> {type(e).__name__}: {e}")
    else:
        RESULTS.append((name, True, ""))
        print(f"PASS  {name}")


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


def expect_integrity_error(fn):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except me.IntegrityError:
        return
    except AssertionError:
        raise AssertionError("raised AssertionError, expected IntegrityError")
    raise AssertionError("no IntegrityError raised")


# --------------------------------------------------------------------------
# synthetic data builders
# --------------------------------------------------------------------------
N = 8


def cohort(ds="smart", reorder=False):
    paths = [f"/data/{ds}/img_{i}.jpg" for i in range(N)]
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    base = np.array([0.15, 0.82, 0.22, 0.75, 0.18, 0.88, 0.25, 0.70])
    subs = [f"S{i // 2}" for i in range(N)] if ds == "smart" else ["NOSUBJ"] * N
    if reorder:
        order = np.array([1, 0, 3, 2, 5, 4, 7, 6])
        paths = [paths[i] for i in order]
        y = y[order]
        base = base[order]
        subs = [subs[i] for i in order]
    return paths, y, base, subs


def write_csv(tmp, name, paths, y, subs, split="test", include_subject=True):
    df = pd.DataFrame({
        "image_path": paths, "label": y.astype(int),
        "split": [split] * len(paths),
    })
    if include_subject:
        df["subject"] = subs
    p = os.path.join(tmp, name)
    df.to_csv(p, index=False)
    return p


def write_npz(tmp, fname, paths, y, p, subs=None, with_val=False, val_paths=None,
              yv=None, pv=None, val_subs=None):
    kwargs = dict(y=np.asarray(y), p=np.asarray(p), paths=np.asarray(paths))
    if subs is not None:
        kwargs["test_subjects"] = np.asarray(subs)
    if with_val:
        kwargs.update(yv=np.asarray(yv), pv=np.asarray(pv),
                      val_paths=np.asarray(val_paths),
                      val_subjects=np.asarray(val_subs))
    np.savez(os.path.join(tmp, fname), **kwargs)


def val_cohort(ds="smart"):
    paths = [f"/data/{ds}/val_{i}.jpg" for i in range(4)]
    yv = np.array([0, 1, 0, 1])
    pv = np.array([0.2, 0.8, 0.3, 0.7])
    subs = [f"V{i // 2}" for i in range(4)]
    return paths, yv, pv, subs


def run_main(tmp):
    me.RES = tmp
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        me.main()
    return buf.getvalue()


def json_written(tmp):
    return os.path.exists(os.path.join(tmp, "mega_ensemble.json"))


# --------------------------------------------------------------------------
# 1. probability validation
# --------------------------------------------------------------------------
def t_pv_valid():
    expect(me.valid_binary_predictions(np.array([0, 1, 1]), np.array([0.1, 0.9, 0.5])),
           "valid vector rejected")


def t_pv_p_above_one():
    expect(not me.valid_binary_predictions(np.array([0, 1]), np.array([0.1, 1.2])),
           "p>1 accepted")


def t_pv_p_below_zero():
    expect(not me.valid_binary_predictions(np.array([0, 1]), np.array([-0.1, 0.9])),
           "p<0 accepted")


def t_pv_label_not_binary():
    expect(not me.valid_binary_predictions(np.array([0, 2]), np.array([0.1, 0.9])),
           "y=2 accepted")


def t_pv_shape_mismatch():
    expect(not me.valid_binary_predictions(np.array([0, 1]), np.array([0.5])),
           "shape mismatch accepted")


def t_pv_nan():
    expect(not me.valid_binary_predictions(np.array([0, 1]), np.array([0.5, np.nan])),
           "NaN accepted")


def t_pv_2d():
    expect(not me.valid_binary_predictions(np.array([[0], [1]]), np.array([[0.1], [0.9]])),
           "2-D accepted")


# --------------------------------------------------------------------------
# 2. provenance (direct, against real CSV files)
# --------------------------------------------------------------------------
def t_prov_valid():
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    expect(me.validate_provenance(paths, y, subs, csv, "test"),
           "valid cohort rejected")


def t_prov_missing_csv():
    expect(not me.validate_provenance(["/a.jpg"], [0], ["S0"],
                                      "/no/such/file.csv", "test"),
           "missing CSV passed")


def t_prov_malformed_csv():
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "bad.csv")
    pd.DataFrame({"image_path": ["/a.jpg"]}).to_csv(p, index=False)
    expect(not me.validate_provenance(["/a.jpg"], [0], ["S0"], p, "test"),
           "CSV missing columns passed")


def t_prov_duplicate_csv_paths():
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, "dup.csv")
    pd.DataFrame({
        "image_path": ["/a.jpg", "/a.jpg"], "label": [0, 1],
        "subject": ["S0", "S0"], "split": ["test", "test"],
    }).to_csv(p, index=False)
    expect(not me.validate_provenance(["/a.jpg"], [0], ["S0"], p, "test"),
           "duplicate CSV paths passed")


def t_prov_duplicate_cohort_paths():
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    dup_paths = paths + [paths[0]]
    dup_y = np.append(y, y[0])
    dup_subs = subs + [subs[0]]
    expect(not me.validate_provenance(dup_paths, dup_y, dup_subs, csv, "test"),
           "duplicate cohort paths passed")


def t_prov_label_mismatch():
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    bad = y.copy()
    bad[0] = 1 - bad[0]
    expect(not me.validate_provenance(paths, bad, subs, csv, "test"),
           "label mismatch passed")


def t_prov_unknown_path():
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    expect(not me.validate_provenance(paths + ["/not/in/csv.jpg"],
                                      np.append(y, 0), subs + ["S9"], csv, "test"),
           "unknown path passed")


def t_prov_wrong_split():
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs, split="train")
    expect(not me.validate_provenance(paths, y, subs, csv, "test"),
           "records from split 'train' passed as 'test'")


def t_prov_subject_mismatch():
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    bad = list(subs)
    bad[0] = "WRONG"
    expect(not me.validate_provenance(paths, y, bad, csv, "test"),
           "subject mismatch passed")


def t_prov_histo_no_subject_column():
    # production histo_split.csv has no subject column; NOSUBJ is the cohort subject
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort(ds="histo")
    csv = write_csv(tmp, "histo_split.csv", paths, y, subs, include_subject=False)
    expect(me.validate_provenance(paths, y, ["NOSUBJ"] * len(paths), csv, "test",
                                  allow_missing_subject=True),
           "histo CSV without subject column rejected")


def t_prov_smartom_requires_subject_column():
    # SMART-OM must carry real subject ids; a missing column is a failure
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs,
                    include_subject=False)
    expect(not me.validate_provenance(paths, y, subs, csv, "test"),
           "SMART-OM CSV without subject column accepted")


def t_prov_subject_length_mismatch():
    tmp = tempfile.mkdtemp()
    paths, y, _, subs = cohort()
    csv = write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    expect(not me.validate_provenance(paths, y, subs[:-1], csv, "test"),
           "short subjects array passed")


# --------------------------------------------------------------------------
# 3. threshold policy: range, objective, validation-only
# --------------------------------------------------------------------------
def t_thr_grid_range():
    expect(me.THR_GRID[0] == 0.05 and me.THR_GRID[-1] == 0.95,
           f"grid is {me.THR_GRID[0]}..{me.THR_GRID[-1]}, expected 0.05..0.95")
    expect(len(me.THR_GRID) == 91, f"grid has {len(me.THR_GRID)} points, expected 91")
    expect(all(me.THR_GRID[i] < me.THR_GRID[i + 1] for i in range(len(me.THR_GRID) - 1)),
           "grid not strictly increasing")


def t_thr_objective_is_f1():
    rng = np.random.default_rng(0)
    yv = rng.integers(0, 2, 80)
    pv = np.clip(rng.normal(0.5, 0.2, 80), 0, 1)
    best = me.tune_on(yv, pv)
    # frozen objective is validation F1, not a composite score
    expect(abs(best["score"] - best["f1"]) < 1e-12,
           f"score {best['score']} != f1 {best['f1']}")
    # and no threshold in the grid has a higher F1
    max_f1 = max(me.metrics_at(yv, pv, t)["f1"] for t in me.THR_GRID)
    expect(abs(best["f1"] - max_f1) < 1e-12,
           f"picked F1 {best['f1']} but grid max is {max_f1}")


def t_thr_tie_break_higher():
    # constant probabilities: all t <= 0.5 tie on F1 and sensitivity,
    # so the pre-registered tie-break must pick the HIGHEST such threshold.
    yv = np.array([0, 1, 0, 1])
    pv = np.array([0.5, 0.5, 0.5, 0.5])
    best = me.tune_on(yv, pv)
    expect(best["thr"] == 0.5,
           f"tie-break picked {best['thr']}, expected highest tying 0.5")


def t_thr_validation_only():
    # The tuned threshold depends only on (labels, probs); test labels are not inputs.
    import inspect
    params = list(inspect.signature(me.tune_on).parameters)
    expect(params == ["labels", "probs"], f"tune_on takes {params}")
    # Same val data -> same threshold regardless of any test cohort.
    yv = np.array([0, 1, 0, 1, 0, 1])
    pv = np.array([0.1, 0.6, 0.2, 0.9, 0.3, 0.8])
    expect(me.tune_on(yv, pv)["thr"] == me.tune_on(yv.copy(), pv.copy())["thr"],
           "threshold not deterministic on validation data")


# --------------------------------------------------------------------------
# 4. ensemble main(): cohort equality and provenance enforcement
# --------------------------------------------------------------------------
def t_ens_ideal_smart():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    vpaths, yv, pv, vsubs = val_cohort()
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs,
              True, vpaths, yv, pv, vsubs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, np.clip(p + 0.02, 0, 1),
              subs, True, vpaths, yv, pv, vsubs)
    run_main(tmp)
    with open(os.path.join(tmp, "mega_ensemble.json")) as f:
        rec = json.load(f)
    expect("SMART-OM" in rec, f"no SMART-OM result: {list(rec)}")
    expect(rec["SMART-OM"]["n_test"] == N, "wrong n_test")
    expect(rec["SMART-OM"]["threshold_source"] == "val",
           f"threshold_source {rec['SMART-OM']['threshold_source']}")


def t_ens_label_mismatch():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    bad = y.copy()
    bad[0] = 1 - bad[0]
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, bad, p, subs)
    expect_integrity_error(lambda: run_main(tmp))
    expect(not json_written(tmp), "metrics written despite label mismatch")


def t_ens_subject_mismatch():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p)
    bad_subs = list(subs)
    bad_subs[0] = "OTHER"
    # same paths, different subjects -> cohort equality must fail
    np.savez(os.path.join(tmp, "preds_proposed_smart_s5.npz"),
             y=np.asarray(y), p=np.asarray(p), paths=np.asarray(paths),
             test_subjects=np.asarray(bad_subs))
    np.savez(os.path.join(tmp, "preds_proposed_smart_s3.npz"),
             y=np.asarray(y), p=np.asarray(p), paths=np.asarray(paths),
             test_subjects=np.asarray(subs))
    expect_integrity_error(lambda: run_main(tmp))
    expect(not json_written(tmp), "metrics written despite subject mismatch")


def t_ens_reordered_paths_skipped():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    rpaths, ry, rp, rsubs = cohort(reorder=True)
    write_npz(tmp, "preds_proposed_smart_s5.npz", rpaths, ry, rp, rsubs)
    out = run_main(tmp)
    expect("skipping ensemble" in out, "reordered cohorts were not skipped")
    with open(os.path.join(tmp, "mega_ensemble.json")) as f:
        rec = json.load(f)
    expect("SMART-OM" not in rec, "ensemble computed across different cohorts")


def t_ens_missing_csv():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, p, subs)
    expect_integrity_error(lambda: run_main(tmp))
    expect(not json_written(tmp), "metrics written despite missing split CSV")


def t_ens_duplicate_cohort_paths():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    dup_paths = paths + [paths[0]]
    dup_y = np.append(y, y[0])
    dup_p = np.append(p, p[0])
    dup_subs = subs + [subs[0]]
    write_csv(tmp, "smartom_grouped_split.csv", dup_paths, dup_y, dup_subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", dup_paths, dup_y, dup_p, dup_subs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", dup_paths, dup_y, dup_p, dup_subs)
    expect_integrity_error(lambda: run_main(tmp))
    expect(not json_written(tmp), "metrics written despite duplicate paths")


def t_ens_missing_val_fields():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, p, subs)
    run_main(tmp)
    with open(os.path.join(tmp, "mega_ensemble.json")) as f:
        rec = json.load(f)
    expect(rec["SMART-OM"]["threshold_source"] == "none",
           f"threshold_source {rec['SMART-OM']['threshold_source']}, expected 'none'")
    expect(rec["SMART-OM"]["at_0.5"]["acc"] is not None, "@0.5 metrics missing")


def t_ens_invalid_val_probs():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    vpaths, yv, pv, vsubs = val_cohort()
    bad_pv = np.array([0.2, 1.7, 0.3, 0.7])  # out of range
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs,
              True, vpaths, yv, bad_pv, vsubs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, p, subs,
              True, vpaths, yv, bad_pv, vsubs)
    run_main(tmp)
    with open(os.path.join(tmp, "mega_ensemble.json")) as f:
        rec = json.load(f)
    expect(rec["SMART-OM"]["threshold_source"] == "none",
           f"invalid val probs used as threshold source "
           f"{rec['SMART-OM']['threshold_source']}")


def t_ens_unk_subject_dropped():
    # UNK-subject test rows must be dropped before provenance, not crash.
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    subs = list(subs)
    subs[0] = "UNK000"
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, p, subs)
    run_main(tmp)
    with open(os.path.join(tmp, "mega_ensemble.json")) as f:
        rec = json.load(f)
    expect(rec["SMART-OM"]["n_dropped_unk"] == 1,
           f"dropped {rec['SMART-OM']['n_dropped_unk']} UNK rows, expected 1")
    expect(rec["SMART-OM"]["n_test"] == N - 1, "wrong n_test after UNK drop")


def t_ens_corrupt_metrics_fallback():
    # A malformed per-seed threshold file must not crash or fabricate thresholds.
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, p, subs)
    with open(os.path.join(tmp, "metrics_runs.csv"), "w") as f:
        f.write("a,b\n1,2,3\n")
    run_main(tmp)
    with open(os.path.join(tmp, "mega_ensemble.json")) as f:
        rec = json.load(f)
    expect(rec["SMART-OM"]["threshold_source"] == "none",
           f"corrupt threshold file produced source "
           f"{rec['SMART-OM']['threshold_source']}")


def t_no_partial_metrics_across_groups():
    # One valid dataset + one invalid dataset: nothing may be printed/written.
    tmp = tempfile.mkdtemp()
    hpaths, hy, hp, hsubs = cohort(ds="histo")
    write_csv(tmp, "histo_split.csv", hpaths, hy, hsubs, include_subject=False)
    write_npz(tmp, "preds_proposed_histo_s3.npz", hpaths, hy, hp, hsubs)
    write_npz(tmp, "preds_proposed_histo_s5.npz", hpaths, hy, hp, hsubs)
    spaths, sy, sp, ssubs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", spaths, sy, ssubs)
    # SMART-OM NPZ without test_subjects -> subjects default NOSUBJ -> must fail
    write_npz(tmp, "preds_proposed_smart_s3.npz", spaths, sy, sp)
    write_npz(tmp, "preds_proposed_smart_s5.npz", spaths, sy, sp)

    me.RES = tmp
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            me.main()
    except me.IntegrityError:
        pass
    else:
        raise AssertionError("expected IntegrityError")
    expect("ENSEMBLE" not in buf.getvalue(),
           "partial ensemble metrics printed before failure")
    expect(not json_written(tmp), "metrics written despite failure")


def t_ens_histo_ideal():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort(ds="histo")
    write_csv(tmp, "histo_split.csv", paths, y, subs, include_subject=False)
    write_npz(tmp, "preds_proposed_histo_s3.npz", paths, y, p, subs)
    write_npz(tmp, "preds_proposed_histo_s5.npz", paths, y, p, subs)
    run_main(tmp)
    with open(os.path.join(tmp, "mega_ensemble.json")) as f:
        rec = json.load(f)
    expect("Histopathology" in rec, f"no Histopathology result: {list(rec)}")


# --------------------------------------------------------------------------
# 5. subprocess behaviour (real process, real exit code)
# --------------------------------------------------------------------------
def _run_cli(tmp):
    return subprocess.run([sys.executable, MEGA_PATH, tmp],
                          capture_output=True, text=True)


def t_cli_corrupt_nonzero():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, p, subs)
    res = _run_cli(tmp)
    expect(res.returncode != 0,
           f"CLI exited {res.returncode} on missing split CSV")
    expect("INTEGRITY FAILURE" in res.stderr, "no integrity message on stderr")


def t_deploy_source_contract():
    # train_production.py cannot be imported here (no torch/GPU), so assert the
    # exact launcher invariants that the Kaggle block depends on.
    src = open(os.path.join(HERE, "train_production.py"), encoding="utf-8").read()
    expect("ROOT = str(Path(__file__).resolve().parent)" in src,
           "ROOT is not defined for the ensemble launcher")
    expect("pred_dir = str(OUT)" in src,
           "pred_dir does not point at OUT (where NPZ files are written)")
    expect("if result.returncode != 0:" in src, "returncode is not checked")
    expect('sys.exit(f"Ensemble validation failed' in src,
           "non-zero ensemble exit is not propagated")
    expect('sys.exit(f"Ensemble execution failed' in src,
           "launcher exception is not propagated")


def t_entrypoint_is_module_level():
    # A kernel whose __main__ block sits inside main() is dead code and would
    # silently produce no predictions. Guard against that regression.
    src = open(os.path.join(HERE, "train_production.py"), encoding="utf-8").read()
    lines = src.splitlines()
    top = [l for l in lines if l == 'if __name__ == "__main__":']
    nested = [l for l in lines if l.strip() == 'if __name__ == "__main__":'
              and l != 'if __name__ == "__main__":']
    expect(len(top) == 1, "module-level __main__ block missing")
    expect(not nested, "__main__ block is indented (dead code)")
    expect("\n    main()\n" in src, "main() is not invoked from the entry point")


def t_cert_report_never_self_certifies():
    # With an empty prediction directory the report must not certify.
    with tempfile.TemporaryDirectory() as td:
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, "cert_report.py"),
             "--pred-dir", td, "--out", os.path.join(td, "cert")],
            capture_output=True, text=True)
        expect(res.returncode == 0, f"cert_report failed: {res.stderr[-300:]}")
        expect("NOT CERTIFIED" in res.stdout,
               "report claimed certification without fresh artifacts")
        expect(os.path.exists(os.path.join(td, "cert",
                                          "certification_report.json")),
               "certification report JSON not written")


def t_histo_sha256_source_contract():
    # The Kaggle kernel must hash image bytes with SHA-256 and fail closed.
    src = open(os.path.join(HERE, "train_production.py"), encoding="utf-8").read()
    expect("hashlib.sha256()" in src, "SHA-256 hashing not used in histogram build")
    expect("UNREADABLE IMAGES" in src, "unreadable-image failure is not explicit")
    expect('df["content_hash"] = [h[1] for h in hashes]' in src,
           "content_hash is not set from the SHA-256 digests")


def t_pkg_dry_run_all_stages():
    # Build + validate the exact Kaggle kernel package for each stage, no upload.
    push = os.path.join(HERE, "push.py")
    for stage in ("main", "ablation_smart", "ablation_histo", "dedup"):
        res = subprocess.run([sys.executable, push, stage, "--dry-run"],
                             capture_output=True, text=True)
        expect(res.returncode == 0,
               f"{stage} dry-run exited {res.returncode}: "
               f"{res.stdout[-300:]}{res.stderr[-300:]}")
        expect("PACKAGE OK" in res.stdout, f"{stage} did not report PACKAGE OK")


def t_cli_valid_zero():
    tmp = tempfile.mkdtemp()
    paths, y, p, subs = cohort()
    write_csv(tmp, "smartom_grouped_split.csv", paths, y, subs)
    write_npz(tmp, "preds_proposed_smart_s3.npz", paths, y, p, subs)
    write_npz(tmp, "preds_proposed_smart_s5.npz", paths, y, p, subs)
    res = _run_cli(tmp)
    expect(res.returncode == 0, f"valid CLI exited {res.returncode}: {res.stderr[-400:]}")
    expect(json_written(tmp), "valid CLI did not write metrics")


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
CASES = [
    ("prob: valid probabilities accepted", t_pv_valid),
    ("prob: p>1 rejected", t_pv_p_above_one),
    ("prob: p<0 rejected", t_pv_p_below_zero),
    ("prob: non-binary label rejected", t_pv_label_not_binary),
    ("prob: shape mismatch rejected", t_pv_shape_mismatch),
    ("prob: NaN rejected", t_pv_nan),
    ("prob: 2-D rejected", t_pv_2d),
    ("prov: valid cohort accepted", t_prov_valid),
    ("prov: missing CSV fails closed", t_prov_missing_csv),
    ("prov: malformed CSV fails closed", t_prov_malformed_csv),
    ("prov: duplicate CSV paths fail", t_prov_duplicate_csv_paths),
    ("prov: duplicate cohort paths fail", t_prov_duplicate_cohort_paths),
    ("prov: label mismatch fails", t_prov_label_mismatch),
    ("prov: unknown path fails", t_prov_unknown_path),
    ("prov: wrong split membership fails", t_prov_wrong_split),
    ("prov: subject mismatch fails", t_prov_subject_mismatch),
    ("prov: subject length mismatch fails", t_prov_subject_length_mismatch),
    ("prov: histo CSV without subject ok", t_prov_histo_no_subject_column),
    ("prov: SMART-OM without subject fails", t_prov_smartom_requires_subject_column),
    ("thr: grid is 0.05..0.95 (91 points)", t_thr_grid_range),
    ("thr: objective is validation F1", t_thr_objective_is_f1),
    ("thr: tie-break picks highest threshold", t_thr_tie_break_higher),
    ("thr: selection is validation-only", t_thr_validation_only),
    ("ens: ideal 2-model SMART cohort", t_ens_ideal_smart),
    ("ens: label mismatch aborts, no metrics", t_ens_label_mismatch),
    ("ens: subject mismatch aborts, no metrics", t_ens_subject_mismatch),
    ("ens: reordered paths never merged", t_ens_reordered_paths_skipped),
    ("ens: missing split CSV aborts, no metrics", t_ens_missing_csv),
    ("ens: duplicate cohort paths abort", t_ens_duplicate_cohort_paths),
    ("ens: missing val fields -> @0.5 only", t_ens_missing_val_fields),
    ("ens: invalid val probs -> @0.5 only", t_ens_invalid_val_probs),
    ("ens: no partial metrics before failure", t_no_partial_metrics_across_groups),
    ("ens: UNK-subject rows dropped safely", t_ens_unk_subject_dropped),
    ("ens: corrupt metrics file falls back safely", t_ens_corrupt_metrics_fallback),
    ("ens: ideal histopathology cohort", t_ens_histo_ideal),
    ("cli: corrupt input exits non-zero", t_cli_corrupt_nonzero),
    ("cli: valid input exits zero", t_cli_valid_zero),
    ("deploy: launcher source contract", t_deploy_source_contract),
    ("entry: __main__ block is module level", t_entrypoint_is_module_level),
    ("cert: report cannot self-certify", t_cert_report_never_self_certifies),
    ("histo: kernel SHA-256 source contract", t_histo_sha256_source_contract),
    ("pkg: dry-run build validates all stages", t_pkg_dry_run_all_stages),
]


def main():
    print(f"running {len(CASES)} adversarial cases\n")
    for name, fn in CASES:
        check(name, fn)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n{passed}/{len(RESULTS)} passed")
    if passed != len(RESULTS):
        print("\nfailures:")
        for name, ok, err in RESULTS:
            if not ok:
                print(f"  - {name}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
