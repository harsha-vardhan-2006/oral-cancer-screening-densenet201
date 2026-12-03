"""Turn results/metrics_runs.csv into the tables the revision needs.

    py -3 kaggle_run/make_tables.py [results/metrics_runs.csv]

Writes markdown to stdout and CSVs next to the input:
  table_ablation.csv      one variable at a time, scored at 0.5 and at the
                          validation-tuned threshold (replaces Tables 3-5)
  table_proposed.csv      proposed configuration, mean +- std over seeds
  table_screening.csv     performance at the fixed 90%-sensitivity operating point
"""
import sys, pathlib
import numpy as np
import pandas as pd

try:                                    # "±" must not die on a cp1252 console
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

METRICS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]


def _fmt(v, scale, prec):
    if not len(v):
        return "-"
    s = f"{v.mean()*scale:.{prec}f}"
    return s + (f" ± {v.std(ddof=1)*scale:.{prec}f}" if len(v) > 1 else "")


def ms(df, col):
    """mean ± std on the 0-100 scale used throughout the manuscript."""
    return _fmt(df[col].dropna().astype(float), 100, 2)


def ms_raw(df, col):
    """mean ± std without rescaling (AUC, thresholds)."""
    return _fmt(df[col].dropna().astype(float), 1, 4)


def main():
    path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/metrics_runs.csv")
    if not path.exists():
        sys.exit(f"{path} not found - run `py -3 kaggle_run/status.py --wait` first")
    df = pd.read_csv(path)
    df = df[df["tag"].astype(str) != "smoke_smart"]
    if not len(df):
        sys.exit("only smoke rows present; nothing to tabulate yet")
    out = path.parent

    # --- ablation ladder ---------------------------------------------------
    abl = df[~df["tag"].str.contains("proposed", na=False)]
    if len(abl):
        rows = []
        for (ds, tag), g in abl.groupby(["dataset", "tag"], sort=False):
            r = {"dataset": ds, "configuration": tag,
                 "seeds": len(g), "thr_0.5_acc": ms(g, "at_0.5_accuracy"),
                 "tuned_thr": f"{g['threshold_tuned'].mean():.3f}",
                 "tuned_acc": ms(g, "at_tuned_accuracy"),
                 "tuned_balacc": ms(g, "at_tuned_balanced_accuracy"),
                 "tuned_sens": ms(g, "at_tuned_sensitivity"),
                 "tuned_spec": ms(g, "at_tuned_specificity")}
            rows.append(r)
        t = pd.DataFrame(rows)
        t.to_csv(out / "table_ablation.csv", index=False)
        print("\n## Ablation (one variable per row, grouped split)\n")
        print(t.drop(columns=["dataset"]).to_markdown(index=False))

    # --- proposed ----------------------------------------------------------
    prop = df[df["tag"].str.contains("proposed", na=False)]
    if len(prop):
        rows = []
        for ds, g in prop.groupby("dataset"):
            r = {"dataset": ds, "seeds": len(g),
                 "n_test": int(g["n_test"].iloc[0]),
                 "n_test_pos": int(g["n_test_pos"].iloc[0]),
                 "tuned_thr": f"{g['threshold_tuned'].mean():.3f}"}
            for m in METRICS:
                r[f"tuned_{m}"] = ms(g, f"at_tuned_{m}")
                r[f"0.5_{m}"] = ms(g, f"at_0.5_{m}")
            r["auc"] = ms_raw(g, "auc")
            rows.append(r)
        t = pd.DataFrame(rows)
        t.to_csv(out / "table_proposed.csv", index=False)
        print("\n## Proposed configuration, mean ± std over seeds\n")
        print(t.drop(columns=["n_test", "n_test_pos"]).to_markdown(index=False))

    # --- screening operating point ----------------------------------------
    scr = df[df["at_90sens_sensitivity"].notna()]
    if len(scr):
        rows = []
        for ds, g in scr.groupby("dataset"):
            rows.append({"dataset": ds,
                         "val_thr_for_90sens": f"{g['at_90sens_threshold'].mean():.3f}",
                         "test_sens": ms(g, "at_90sens_sensitivity"),
                         "test_spec": ms(g, "at_90sens_specificity"),
                         "test_f1": ms(g, "at_90sens_f1")})
        t = pd.DataFrame(rows)
        t.to_csv(out / "table_screening.csv", index=False)
        print("\n## Operating point targeting 90% sensitivity (screening use)\n")
        print(t.to_markdown(index=False))

    print("\nwritten to", out.resolve())


if __name__ == "__main__":
    main()
