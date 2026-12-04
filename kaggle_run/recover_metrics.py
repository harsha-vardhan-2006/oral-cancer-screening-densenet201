"""Recover mixed-schema metrics_runs.csv files into verifiable artifacts.

Task B. Originals are opened read-only and hashed before and after to prove
they were not modified. Each data row is mapped to the canonical schema of its
field count; a data row is never treated as a header, and no header is assumed
to be a prefix of another.

Usage:
    py -3 kaggle_run/recover_metrics.py
"""
import csv
import hashlib
import json
import os
import sys

import pandas as pd

OUT = os.path.join("results", "recovered")

# Canonical arity->header for the two historical layouts. 43 comes from the
# original header; 57 from a clean histopathology-ablation file that carries it.
SCHEMA_SOURCES = {
    43: "kaggle_run/results/metrics_runs.csv",
    57: "results/archived_histo_ablation/ablation_histo/metrics_runs.csv",
    62: "results/archived_old_main/metrics_runs.csv",
}

SOURCES = [
    "kaggle_run/results/metrics_runs.csv",
    "results/archived_smartom_ablation/ablation_smart/metrics_runs.csv",
    "results/archived_histo_ablation/ablation_histo/metrics_runs.csv",
    "results/archived_old_main/metrics_runs.csv",
    "results/metrics_runs_raw_corrupt.csv",
]

CONFIG = {
    "A0_plain_gap": "GAP + linear head; no GeM/adapter/dropout/weights/sampler",
    "A1_plus_gem": "GeM pooling",
    "A2_plus_adapter": "GeM + deep adapter",
    "A3_plus_dropout": "GeM + adapter + dropout 0.30",
    "A4_plus_label_smoothing": "… + label smoothing 0.01",
    "A5_plus_class_weights": "… + class weights",
    "A6_plus_balanced_sampler": "… + balanced sampler",
}
CONFIG_HISTO = {k.replace("A", "H_A", 1) if k.startswith("A") else k: v for k, v in CONFIG.items()}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def header_of(path, arity):
    with open(path, encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) == arity:
                return row
    return None


def load_schemas():
    schemas = {}
    for arity, src in SCHEMA_SOURCES.items():
        h = header_of(src, arity)
        if h is not None:
            schemas[arity] = h
    if 43 not in schemas or 57 not in schemas:
        raise SystemExit("cannot locate canonical 43- and 57-column headers")
    return schemas


def recover(path, schemas):
    rows, unresolved = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i == 0:
                continue  # the file's own header line
            schema = schemas.get(len(row))
            if schema is None:
                unresolved.append({"line": i + 1, "fields": len(row)})
                continue
            rec = dict(zip(schema, row))
            rec["_line"] = i + 1
            rec["_fields"] = len(row)
            rows.append(rec)
    return pd.DataFrame(rows), unresolved


def main():
    os.makedirs(OUT, exist_ok=True)
    schemas = load_schemas()
    manifest, ambiguities, recovered = [], [], {}

    for src in SOURCES:
        if not os.path.exists(src):
            manifest.append({"source": src, "status": "missing"})
            continue
        before = sha256(src)
        df, unresolved = recover(src, schemas)
        after = sha256(src)

        stem = os.path.basename(os.path.dirname(src)) or "root"
        name = f"{stem}__{os.path.basename(src)}"
        out_path = os.path.join(OUT, name)
        df.to_csv(out_path, index=False)
        recovered[src] = df

        manifest.append({
            "source": src,
            "source_sha256_before": before,
            "source_sha256_after": after,
            "unchanged": before == after,
            "rows_recovered": int(len(df)),
            "rows_unresolved": len(unresolved),
            "arities": sorted({int(a) for a in df["_fields"].unique()}) if len(df) else [],
            "schema_arities_available": sorted(schemas),
            "output": out_path,
        })
        for u in unresolved:
            ambiguities.append({"source": src, **u})

    with open(os.path.join(OUT, "recovery_manifest.json"), "w") as f:
        json.dump({"schemas": {k: v for k, v in schemas.items()}, "files": manifest},
                  f, indent=2)
    pd.DataFrame(ambiguities, columns=["source", "line", "fields"]).to_csv(
        os.path.join(OUT, "recovery_ambiguities.csv"), index=False)

    # --- reconcile recovered main rows against the clean archive
    reconciliation = []
    main_src = "kaggle_run/results/metrics_runs.csv"
    clean_src = "results/archived_old_main/metrics_runs.csv"
    if main_src in recovered and clean_src in recovered:
        rec = recovered[main_src].copy()
        clean = recovered[clean_src].copy()
        for c in ("seed", "n_test"):
            rec[c] = rec[c].astype(int)
            clean[c] = clean[c].astype(int)
        keys = ["threshold_tuned", "at_0.5_accuracy", "at_tuned_accuracy", "auc"]
        for c in keys:
            rec[c] = rec[c].astype(float)
            clean[c] = clean[c].astype(float)
        merged = rec.merge(clean, on=["tag", "seed"], suffixes=("_rec", "_clean"))
        for _, r in merged.iterrows():
            reconciliation.append({
                "tag": r["tag"], "seed": int(r["seed"]),
                "n_test_recovered": int(r["n_test_rec"]),
                "n_test_clean": int(r["n_test_clean"]),
                "n_test_explained_by_unk_exclusion": int(r["n_test_rec"] - r["n_test_clean"]),
                "threshold_recovered": float(r["threshold_tuned_rec"]),
                "threshold_clean": float(r["threshold_tuned_clean"]),
                "threshold_match": abs(float(r["threshold_tuned_rec"]) -
                                       float(r["threshold_tuned_clean"])) < 1e-9,
                "auc_recovered": float(r["auc_rec"]),
                "auc_clean": float(r["auc_clean"]),
            })
    with open(os.path.join(OUT, "reconciliation.json"), "w") as f:
        json.dump(reconciliation, f, indent=2)

    # --- ablation table (historical, single seed) from recovered files
    rows = []
    for src, dataset, cfg_map in [
        ("results/archived_smartom_ablation/ablation_smart/metrics_runs.csv",
         "SMART-OM", CONFIG),
        ("results/archived_histo_ablation/ablation_histo/metrics_runs.csv",
         "Histopathology", CONFIG_HISTO),
    ]:
        df = recovered.get(src)
        if df is None or df.empty:
            continue
        for _, r in df.iterrows():
            tag = str(r["tag"])
            rows.append({
                "dataset": dataset,
                "ablation_id": tag,
                "configuration": cfg_map.get(tag, "see source ladder"),
                "seed": int(r["seed"]),
                "seed_count": 1,
                "n_train": int(r["n_train"]),
                "n_val": int(r["n_val"]),
                "n_test": int(r["n_test"]),
                "threshold": float(r["threshold_tuned"]),
                "accuracy": float(r["at_tuned_accuracy"]),
                "precision": float(r["at_tuned_precision"]),
                "recall": float(r["at_tuned_sensitivity"]),
                "f1": float(r["at_tuned_f1"]),
                "roc_auc": float(r["auc"]),
                "source": "historical",
            })
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ablation_table_recovered.csv"), index=False)

    print(f"schemas used: {sorted(schemas)}")
    for m in manifest:
        print(f"  {m['source']}: recovered={m.get('rows_recovered')} "
              f"unresolved={m.get('rows_unresolved')} unchanged={m.get('unchanged')}")
    print(f"ablation rows: {len(rows)}")
    print(f"wrote artifacts to {OUT}")


if __name__ == "__main__":
    sys.exit(main())
