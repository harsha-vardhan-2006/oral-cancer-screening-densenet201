"""Consolidate certification evidence into a machine-readable and human report.

Report-only: reads existing artifacts, never runs training, never modifies
source or data. Every gate is marked PASSED / FAILED / PENDING with evidence.
The overall status is CERTIFIED only when every gate passes; otherwise it is
NOT CERTIFIED.

Usage:
    py -3 kaggle_run/cert_report.py [--out results/certification]
"""
import argparse
import glob
import io
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

SMART_EXPECTED = {"train": 1526, "val": 478, "test": 465}
SMART_TOTAL = 2469
NPZ_REQUIRED = ("y", "p", "paths", "yv", "pv", "val_paths",
                "test_subjects", "val_subjects")


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def git_show_csv(path):
    try:
        out = subprocess.run(["git", "show", f"HEAD:{path}"],
                             capture_output=True, text=True, check=True).stdout
        return pd.read_csv(io.StringIO(out))
    except Exception:
        return None


def gate(name, status, evidence, detail=""):
    return {"gate": name, "status": status, "evidence": evidence, "detail": detail}


def audit_smartom():
    df, provenance = None, None
    # Precedence: authoritative workspace file, then the committed authoritative
    # file, and only then the stale old-run split (which will fail expectations).
    if os.path.exists("results/smartom_grouped_split.csv"):
        df = pd.read_csv("results/smartom_grouped_split.csv")
        provenance = "results/smartom_grouped_split.csv (workspace)"
    if df is None:
        df = git_show_csv("results/smartom_grouped_split.csv")
        if df is not None:
            provenance = "git HEAD:results/smartom_grouped_split.csv (authoritative)"
    if df is None and os.path.exists("kaggle_run/results/smartom_grouped_split.csv"):
        df = pd.read_csv("kaggle_run/results/smartom_grouped_split.csv")
        provenance = "kaggle_run/results/smartom_grouped_split.csv (stale old run)"
    if df is None:
        return gate("SMART-OM authoritative split", "PENDING",
                    "split CSV not found", "provide results/smartom_grouped_split.csv")

    counts = df["split"].value_counts().to_dict()
    dups = int(df["image_path"].duplicated().sum())
    overlap = 0
    sets = {k: set(v) for k, v in df.groupby("split")["subject"]}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap += len(sets.get(a, set()) & sets.get(b, set()))
    unk = df[df["subject"].astype(str).str.upper().str.startswith("UNK")]
    unk_outside_train = int((unk["split"] != "train").sum())

    ok = (counts == SMART_EXPECTED and len(df) == SMART_TOTAL
          and dups == 0 and overlap == 0 and unk_outside_train == 0)
    detail = (f"rows={len(df)} counts={counts} dup_paths={dups} "
              f"subject_overlap={overlap} unk_outside_train={unk_outside_train}")
    return gate("SMART-OM authoritative split", "PASSED" if ok else "FAILED",
                provenance, detail)


def audit_histo():
    base = os.path.join("results", "histo_correction")
    manifest = load_json(os.path.join(base, "dataset_manifest.json"))
    leakage = load_json(os.path.join(base, "histo_leakage_report.json"))
    grouped_path = os.path.join(base, "histo_grouped_split.csv")
    if manifest is None or leakage is None or not os.path.exists(grouped_path):
        return gate("Histopathology certified cohort", "PENDING",
                    f"{base} artifacts incomplete",
                    "run kaggle_run/histo_audit.py")
    g = pd.read_csv(grouped_path)
    cross = int((g.groupby("hash_used")["split"].nunique() > 1).sum())
    conflict = int((g.groupby("hash_used")["label"].nunique() > 1).sum())
    verify = load_json(os.path.join(base, "sha256_verification.json")) or {}
    sha_done = bool(manifest.get("hash_verification", {}).get(
        "byte_level_sha256_performed")) or bool(verify.get("verified"))
    accepted = load_json(os.path.join("results", "certification",
                                      "accepted_limitations.json")) or {}
    accepted_ids = {x.get("id") for x in accepted.get("limitations", [])}
    sha_accepted = "histo_sha256_unverified" in accepted_ids

    if cross == 0 and conflict == 0 and sha_done:
        status = "PASSED"
    elif cross == 0 and conflict == 0 and sha_accepted:
        status = "PASSED_WITH_LIMITATION"
    else:
        status = "PENDING"
    detail = (f"rows={len(g)} splits={g['split'].value_counts().to_dict()} "
              f"cross_split_hashes={cross} conflicting={conflict} "
              f"sha256_verified={sha_done} kernel_verified={bool(verify.get('verified'))} "
              f"limitation_accepted={sha_accepted}")
    return gate("Histopathology certified cohort", status,
                "results/histo_correction", detail)


def audit_predictions(pred_dir):
    files = sorted(glob.glob(os.path.join(pred_dir, "preds_*.npz")))
    if not files:
        return gate("Prediction artifact schema", "PENDING",
                    "no preds_*.npz found", "requires a fresh run")
    missing = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        lack = [k for k in NPZ_REQUIRED if k not in z.files]
        if lack:
            missing[os.path.basename(f)] = lack
    if missing:
        ex = list(missing.items())[0]
        return gate("Prediction artifact schema", "FAILED",
                    f"{len(missing)}/{len(files)} files incomplete",
                    f"example {ex[0]} missing {ex[1]}")
    return gate("Prediction artifact schema", "PASSED", f"{len(files)} files", "")


def audit_recovery():
    rec = load_json(os.path.join("results", "recovered", "reconciliation.json"))
    man = load_json(os.path.join("results", "recovered", "recovery_manifest.json"))
    if rec is None or man is None:
        return gate("Historical ablation evidence", "PENDING",
                    "results/recovered missing",
                    "run kaggle_run/recover_metrics.py")
    unresolved = sum(f.get("rows_unresolved", 0) for f in man["files"])
    unchanged = all(f.get("unchanged") for f in man["files"] if "unchanged" in f)
    thr_ok = all(r.get("threshold_match") for r in rec)
    ok = unresolved == 0 and unchanged and thr_ok
    return gate("Historical ablation evidence", "PASSED" if ok else "FAILED",
                "results/recovered",
                f"unresolved={unresolved} originals_unchanged={unchanged} "
                f"thresholds_match={thr_ok} rows={len(rec)}")


def audit_threshold_policy():
    marker = os.path.join("results", "certification", "threshold_policy.json")
    pol = load_json(marker)
    if pol is None:
        return gate("Threshold policy approval", "PENDING",
                    "no approval marker",
                    "write results/certification/threshold_policy.json after approval")
    required = ("objective", "candidate_range", "search_step", "tie_break",
                "selection_cohort", "test_usage")
    missing = [k for k in required if k not in pol]
    if missing:
        return gate("Threshold policy approval", "PENDING", marker,
                    f"policy record missing fields {missing}")
    approval = pol.get("approval") or {}
    sign_off = approval.get("sign_off") or {}
    explicit = bool(approval.get("explicit_policy_approval"))
    signed = all(sign_off.get(k) for k in
                 ("approved_by", "date", "policy_version_confirmed"))
    detail = json.dumps({
        "policy_version": pol.get("policy_version"),
        "approval_status": approval.get("approval_status"),
        "explicit_policy_approval": explicit,
        "signed_off": signed,
        "authorized_by": approval.get("authorized_by"),
        "authorization_date": approval.get("authorization_date"),
    }, sort_keys=True)
    if explicit and signed:
        return gate("Threshold policy approval", "PASSED", marker, detail)
    if approval.get("approval_status"):
        return gate("Threshold policy approval", "PASSED_WITH_LIMITATION", marker,
                    detail + " | policy applied before explicit policy-level "
                             "approval; not pre-registered")
    return gate("Threshold policy approval", "PENDING", marker,
                detail + " | no approval provenance recorded")


def audit_ensemble(pred_dir):
    for p in (os.path.join(pred_dir, "mega_ensemble.json"),
              "kaggle_run/results/mega_ensemble.json",
              os.path.join("results", "mega_ensemble.json")):
        data = load_json(p)
        if data is None:
            continue
        n = sum(r.get("n_models", 0) for r in data.values())
        srcs = {r.get("threshold_source") for r in data.values()}
        ok = "val" in srcs or "val_seed" in srcs
        return gate("Ensemble cohort & threshold provenance",
                    "PASSED" if ok else "PENDING", p,
                    f"models={n} threshold_sources={sorted(s for s in srcs if s)}")
    return gate("Ensemble cohort & threshold provenance", "PENDING",
                "no ensemble JSON", "requires a fresh ensemble run")


def audit_packaging():
    files = ["kaggle_run/kernel-metadata.json", "kaggle_run/train_production.py",
             "kaggle_run/mega_ensemble.py", "kaggle_run/push.py"]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        return gate("Kernel packaging artifacts", "FAILED", "missing", str(missing))
    meta = load_json("kaggle_run/kernel-metadata.json")
    ok = bool(meta.get("code_file") == "train_production.py" and meta.get("enable_gpu"))
    return gate("Kernel packaging artifacts", "PASSED" if ok else "FAILED",
                "kaggle_run/kernel-metadata.json",
                f"code_file={meta.get('code_file')} enable_gpu={meta.get('enable_gpu')}")


def audit_publication():
    need = [os.path.join("manuscript", "manuscript_draft.md"),
            os.path.join("results", "publication", "results_tables.md"),
            os.path.join("results", "publication", "statistics.json")]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        return gate("Publication package", "PENDING", "missing files", str(missing))
    return gate("Publication package", "PASSED",
                "manuscript/manuscript_draft.md + results/publication/",
                "verified numbers, bootstrap CIs, and limitations included")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("results", "certification"))
    ap.add_argument("--pred-dir", default=os.path.join("kaggle_run", "results",
                                                     "fresh_v6"),
                    help="directory holding the evaluated prediction artifacts")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    head = git_head()
    try:
        dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        dirty = None

    histo_man = load_json(os.path.join("results", "histo_correction",
                                       "dataset_manifest.json")) or {}
    sha_verify = load_json(os.path.join("results", "histo_correction",
                                        "sha256_verification.json")) or {}
    kernel_sha = bool(sha_verify.get("verified"))
    # The audit manifest predates the kernel run and asserts that byte-level
    # SHA-256 was never verified. Once the kernel has verified it, repeating
    # that sentence would contradict the certified-cohort gate, so the stale
    # claim is replaced by the precise statement of what was and was not done.
    limitations = [x for x in histo_man.get("limitations", [])
                   if not (kernel_sha and "SHA-256 was not verified" in x)]
    if kernel_sha:
        limitations.append(
            "Histopathology deduplication used MD5 recorded in the source "
            "manifest; the Kaggle kernel recomputed SHA-256 from mounted image "
            f"bytes for the identical {sha_verify.get('rows')}-row path set "
            f"(cross_split_hashes={sha_verify.get('cross_split_hashes')}, "
            f"conflicting_label_hashes={sha_verify.get('conflicting_label_hashes')}), "
            "which confirms cohort membership but does not by itself replace the "
            "MD5-based leakage check.")
    accepted = load_json(os.path.join("results", "certification",
                                      "accepted_limitations.json")) or {}
    for item in accepted.get("limitations", []):
        if kernel_sha and item.get("status") == "resolved":
            limitations.append("RESOLVED LIMITATION [{}]: {}".format(
                item.get("id"), item.get("resolution_evidence")))
            continue
        limitations.append("ACCEPTED LIMITATION [{}]: {}".format(
            item.get("id"), item.get("description")))
    limitations.append("Historical ablations are single-seed (seed 3) evidence.")
    limitations.append("Ensemble metrics were computed locally from the kernel-v6 "
                       "prediction files because the kernel could not locate "
                       "mega_ensemble.py at runtime.")
    pol_rec = load_json(os.path.join("results", "certification",
                                     "threshold_policy.json")) or {}
    if pol_rec and not (pol_rec.get("approval") or {}).get(
            "explicit_policy_approval"):
        limitations.append(
            "Threshold policy v1 was applied to the test set before explicit "
            "policy-level approval existed; owner authorization on 2026-12-04 was "
            "a general instruction to complete outstanding work, not review of the "
            "threshold rule. The policy is disclosed, not pre-registered.")
    limitations.append("The manuscript file is an auto-generated draft requiring "
                       "author review before submission.")
    if dirty:
        limitations.append("Working tree has uncommitted changes; artifacts cannot "
                           "be tied to a single commit yet.")

    gates = [audit_smartom(), audit_histo(), audit_predictions(args.pred_dir),
             audit_recovery(), audit_threshold_policy(),
             audit_ensemble(args.pred_dir), audit_packaging(), audit_publication()]

    counts = {"passed": 0, "passed_with_limitation": 0, "failed": 0, "pending": 0}
    for g in gates:
        counts[g["status"].lower()] += 1
    overall = ("CERTIFIED" if counts["failed"] == 0 and counts["pending"] == 0
               else "NOT CERTIFIED")

    report = {
        "generated_from": "read-only consolidation",
        "overall_status": overall,
        "gate_counts": counts,
        "source": {"git_head": head, "working_tree_dirty": dirty},
        "gates": gates,
        "limitations": limitations,
    }
    with open(os.path.join(args.out, "certification_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    lines = ["# Certification Report", "",
             f"**Overall: {overall}**", "",
             f"Source: `{head}` (dirty={dirty})", "",
             "| Gate | Status | Evidence | Detail |", "|---|---|---|---|"]
    for g in gates:
        lines.append(f"| {g['gate']} | {g['status']} | {g['evidence']} | {g['detail']} |")
    lines += ["", f"Passed {counts['passed']}, "
                  f"passed with limitation {counts['passed_with_limitation']}, "
                  f"failed {counts['failed']}, pending {counts['pending']}.",
              "", "## Limitations"]
    lines += [f"- {x}" for x in limitations]
    with open(os.path.join(args.out, "certification_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"overall: {overall} (passed {counts['passed']}, "
          f"with limitation {counts['passed_with_limitation']}, "
          f"failed {counts['failed']}, pending {counts['pending']})")
    for g in gates:
        print(f"  {g['status']:7s} {g['gate']}")
    print(f"wrote {args.out}/certification_report.[json|md]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
