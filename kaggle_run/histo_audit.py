"""Build a leakage-free, base-image-only histopathology split manifest.

Task A. Reads a split manifest (path/label/split), classifies each record as a
base image or an untraceable augmentation, applies the approved policy, and
writes auditable artifacts. Never modifies the input manifest.

Policy (approved): base images only for the certified experiment. `aug_*`
images are excluded unless their source provenance can be established; the
manifest contains no such provenance.

Usage:
    py -3 kaggle_run/histo_audit.py kaggle_run/results/histo_split.csv
    py -3 kaggle_run/histo_audit.py manifest.csv --root /path/to/dataset
"""
import argparse
import hashlib
import json
import os
import sys

import pandas as pd

PRIORITY = {"test": 0, "val": 1, "train": 2}
POLICY = "base_images_only_v1"
REQUIRED = ("image_path", "label", "split")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kind_of(path):
    return "aug" if os.path.basename(str(path)).startswith("aug_") else "base"


def build(manifest_path, out_dir, root=None):
    src = pd.read_csv(manifest_path)
    missing = [c for c in REQUIRED if c not in src.columns]
    if missing:
        raise SystemExit(f"manifest missing required columns: {missing}")
    if "class_name" not in src.columns:
        src["class_name"] = ""
    if "content_hash" not in src.columns:
        raise SystemExit("manifest missing content_hash; cannot deduplicate")

    os.makedirs(out_dir, exist_ok=True)
    df = src.copy()
    df["kind"] = df["image_path"].map(kind_of)

    provided = (df["sha256"].astype("string") if "sha256" in src.columns
                else pd.Series([pd.NA] * len(df), index=df.index))
    sha, hash_source = [], []
    for i, p in enumerate(df["image_path"]):
        if root:
            fp = os.path.join(root, str(p))
            val = file_sha256(fp) if os.path.exists(fp) else None
            sha.append(val)
            hash_source.append("sha256" if val else "manifest_md5")
        else:
            val = provided.iloc[i]
            if pd.notna(val) and str(val).strip():
                sha.append(str(val))
                hash_source.append("manifest_sha256")
            else:
                sha.append(None)
                hash_source.append("manifest_md5")
    df["sha256"] = sha
    df["hash_used"] = [s if s else str(c) for s, c in zip(df["sha256"], df["content_hash"])]
    df["hash_source"] = hash_source

    exclusions = []

    def exclude(rows, reason):
        for _, r in rows.iterrows():
            exclusions.append({
                "image_path": r["image_path"], "kind": r["kind"],
                "split": r["split"], "label": int(r["label"]),
                "hash_used": r["hash_used"], "reason": reason,
            })

    # --- policy: untraceable augmentations are not part of the certified cohort
    aug = df[df["kind"] == "aug"]
    exclude(aug, "untraceable_augmentation")
    work = df[df["kind"] == "base"].copy()

    # --- conflicting labels for identical content: exclude, never relabel
    conflict_counts = work.groupby("hash_used")["label"].nunique()
    conflicting = set(conflict_counts[conflict_counts > 1].index)
    exclude(work[work["hash_used"].isin(conflicting)], "conflicting_label_duplicate")
    work = work[~work["hash_used"].isin(conflicting)].copy()

    # --- cross-split duplicates: keep the highest-priority partition
    work["_prio"] = work["split"].map(PRIORITY).fillna(3).astype(int)
    keep_prio = work.groupby("hash_used")["_prio"].transform("min")
    exclude(work[work["_prio"] > keep_prio], "cross_split_duplicate_kept_in_higher_priority_split")
    work = work[work["_prio"] == keep_prio].copy()

    # --- within-split duplicates: keep one deterministic record
    work = work.sort_values("image_path")
    dup_mask = work["hash_used"].duplicated(keep="first")
    exclude(work[dup_mask], "within_split_duplicate")
    work = work[~dup_mask].drop(columns=["_prio"])

    # --- artifacts
    dedup_cols = ["image_path", "sha256", "content_hash", "hash_used", "hash_source",
                  "label", "class_name", "kind", "split"]
    work[dedup_cols].to_csv(os.path.join(out_dir, "histo_dedup_manifest.csv"), index=False)
    work[["image_path", "split", "label", "class_name", "hash_used"]].to_csv(
        os.path.join(out_dir, "histo_grouped_split.csv"), index=False)
    pd.DataFrame(exclusions, columns=["image_path", "kind", "split", "label",
                                      "hash_used", "reason"]).to_csv(
        os.path.join(out_dir, "histo_exclusions.csv"), index=False)

    # --- acceptance checks (fail closed)
    grouped = work.groupby("hash_used")["split"].nunique()
    cross = int((grouped > 1).sum())
    if cross:
        raise SystemExit(f"ACCEPTANCE FAIL: {cross} hashes span partitions after dedup")
    final_conflicts = work.groupby("hash_used")["label"].nunique()
    if int((final_conflicts > 1).sum()):
        raise SystemExit("ACCEPTANCE FAIL: conflicting labels remain in evaluated cohort")

    splits = work["split"].value_counts().to_dict()
    leakage = {
        "policy": POLICY,
        "input_manifest": manifest_path,
        "input_sha256": file_sha256(manifest_path),
        "hash_source_counts": pd.Series(hash_source).value_counts().to_dict(),
        "input_rows": int(len(df)),
        "input_by_split": df["split"].value_counts().to_dict(),
        "input_kind_counts": df["kind"].value_counts().to_dict(),
        "augmented_rows_excluded": int(len(aug)),
        "conflicting_label_hashes": len(conflicting),
        "cross_split_hashes_before": int(
            (df.groupby("hash_used")["split"].nunique() > 1).sum()),
        "cross_split_hashes_after": cross,
        "excluded_rows": int(len(exclusions)),
        "exclusion_reasons": pd.Series([e["reason"] for e in exclusions]).value_counts().to_dict(),
        "final_rows": int(len(work)),
        "final_by_split": splits,
        "byte_level_sha256_performed": bool(all(s for s in sha)),
        "hash_verification_limitation": (
            "Byte-level SHA-256 verification was NOT performed: image files are "
            "unavailable in this environment, so deduplication used the MD5 "
            "recorded in the source manifest. Resolve by re-running with "
            "--root <dataset_root>; otherwise retain this as a stated limitation."),
        "patient_identifiers_available": False,
        "patient_level_limitation": (
            "The histopathology manifest carries no patient or slide identifiers. "
            "Partitioning is image/content based only; patient-level independence "
            "is not established and must not be claimed."),
    }
    with open(os.path.join(out_dir, "histo_leakage_report.json"), "w") as f:
        json.dump(leakage, f, indent=2)

    dataset = {
        "dataset": "Histopathology",
        "source_manifest": manifest_path,
        "source_manifest_sha256": leakage["input_sha256"],
        "policy": POLICY,
        "certified_cohort": "base images only",
        "records_used": int(len(work)),
        "splits": splits,
        "hash_algorithm": ("sha256" if all(s for s in sha) else
                           "md5 recorded in source manifest (image bytes unavailable)"),
        "hash_verification": {
            "byte_level_sha256_performed": bool(all(s for s in sha)),
            "resolve_with": "py -3 kaggle_run/histo_audit.py <manifest> --root <dataset_root>",
        },
        "limitations": [
            "No patient/slide identifiers are available.",
            "Augmented images (aug_*) are excluded from the certified cohort.",
            "Byte-level SHA-256 was not verified because image files are unavailable; "
            "deduplication used manifest MD5 hashes and this limitation must be "
            "resolved with --root or retained in the certification report.",
        ],
    }
    with open(os.path.join(out_dir, "dataset_manifest.json"), "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"policy: {POLICY}")
    print(f"input rows: {len(df)} -> certified: {len(work)}")
    print(f"certified splits: {splits}")
    print(f"exclusions: {leakage['exclusion_reasons']}")
    print(f"cross-split hashes: {leakage['cross_split_hashes_before']} -> 0")
    print(f"wrote artifacts to {out_dir}")
    return work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", default=os.path.join("results", "histo_correction"))
    ap.add_argument("--root", default=None,
                    help="dataset root; if given, SHA-256 is computed from image bytes")
    args = ap.parse_args()
    build(args.manifest, args.out, args.root)


if __name__ == "__main__":
    sys.exit(main())
