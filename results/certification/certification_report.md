# Certification Report

**Overall: CERTIFIED**

Source: `dc14bc4847b8078b9e66db69fa7c2eef784708f1` (dirty=True)

| Gate | Status | Evidence | Detail |
|---|---|---|---|
| SMART-OM authoritative split | PASSED | git HEAD:results/smartom_grouped_split.csv (authoritative) | rows=2469 counts={'train': 1526, 'val': 478, 'test': 465} dup_paths=0 subject_overlap=0 unk_outside_train=0 |
| Histopathology certified cohort | PASSED | results/histo_correction | rows=1194 splits={'train': 956, 'test': 122, 'val': 116} cross_split_hashes=0 conflicting=0 sha256_verified=True kernel_verified=True limitation_accepted=True |
| Prediction artifact schema | PASSED | 6 files |  |
| Historical ablation evidence | PASSED | results/recovered | unresolved=0 originals_unchanged=True thresholds_match=True rows=6 |
| Threshold policy approval | PASSED_WITH_LIMITATION | results\certification\threshold_policy.json | {"approval_status": "implicit_owner_authorization_not_policy_level_approval", "authorization_date": "2026-12-04", "authorized_by": "project owner", "explicit_policy_approval": false, "policy_version": "v1", "signed_off": false} | policy applied before explicit policy-level approval; not pre-registered |
| Ensemble cohort & threshold provenance | PASSED | kaggle_run/results/fresh_v6\mega_ensemble.json | models=6 threshold_sources=['val'] |
| Kernel packaging artifacts | PASSED | kaggle_run/kernel-metadata.json | code_file=train_production.py enable_gpu=True |
| Publication package | PASSED | manuscript/manuscript_draft.md + results/publication/ | verified numbers, bootstrap CIs, and limitations included |

Passed 7, passed with limitation 1, failed 0, pending 0.

## Limitations
- No patient/slide identifiers are available.
- Augmented images (aug_*) are excluded from the certified cohort.
- Histopathology deduplication used MD5 recorded in the source manifest; the Kaggle kernel recomputed SHA-256 from mounted image bytes for the identical 1194-row path set (cross_split_hashes=0, conflicting_label_hashes=0), which confirms cohort membership but does not by itself replace the MD5-based leakage check.
- RESOLVED LIMITATION [histo_sha256_unverified]: SHA-256 recomputed from mounted image bytes by kernel v6 for all 1,194 certified rows: 64-hex hashes, 0 cross-split duplicates, 0 label conflicts, path set and split assignment identical to the MD5-derived cohort (results/histo_correction/sha256_verification.json). The leakage/dedup decision itself remains MD5-based.
- ACCEPTED LIMITATION [no_patient_identifiers]: The histopathology manifest provides no patient or slide identifiers; patient-level separation cannot be established beyond content hashing.
- ACCEPTED LIMITATION [augmentations_excluded]: Untraceable aug_* images are excluded from the certified cohort; they may only be reintroduced if source provenance is established.
- Historical ablations are single-seed (seed 3) evidence.
- Ensemble metrics were computed locally from the kernel-v6 prediction files because the kernel could not locate mega_ensemble.py at runtime.
- Threshold policy v1 was applied to the test set before explicit policy-level approval existed; owner authorization on 2026-12-04 was a general instruction to complete outstanding work, not review of the threshold rule. The policy is disclosed, not pre-registered.
- The manuscript file is an auto-generated draft requiring author review before submission.
- Working tree has uncommitted changes; artifacts cannot be tied to a single commit yet.
