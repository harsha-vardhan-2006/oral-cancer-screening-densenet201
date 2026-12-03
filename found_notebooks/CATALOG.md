# `found_notebooks/` — curated additions from the local machine

Swept `E:\Downloads` (52 `.ipynb` files) for material related to this paper.
Only 5 were worth bringing into the repository; the reasoning for every
inclusion and exclusion is recorded below so nothing is silently dropped.

Nothing in here is used by the paper's reported numbers. These are **figure
sources** and one **experimental** notebook.

---

## 1. Added

| File | What it is | Why it is here |
|---|---|---|
| `figures/01_raw_samples_both_datasets.ipynb` | Builds the raw-sample grid for Histopathology and SMART-OM | Direct source for **Fig. 2 (Dataset Samples)**, which reviewer 5 noted is never cited and reviewer 4 implied is low quality |
| `figures/01b_raw_samples_EXECUTED_with_images.ipynb` | Same notebook, executed — 6.4 MB because the rendered grids are embedded in the outputs | The **only artifact that contains the actual Fig. 2 images**. Open it and export the outputs instead of re-running |
| `figures/02_before_after_preprocessing_both_datasets.ipynb` | Letterbox-resize + gray-world/CLAHE before/after grid, per dataset and combined | Answers reviewer 4's "Figure 1 does not provide enough detail" and the undocumented preprocessing objection. Writes `combined_before_after_preprocessing.png` and per-dataset variants |
| `figures/03_legacy_before_after_preprocessing.ipynb` | Older variant of the above with more Kaggle path fallbacks | Superseded by `02`; kept only for its path-candidate list |
| `experimental/clinical_eval_error_analysis.ipynb` | Clinical decision rule, confidence handling, correct/wrong example grids, per-dataset metrics | Source material for a Grad-CAM / calibration / error-analysis appendix (reviewers 3 and 4). **See warning below** |

### ⚠️ Warning on `experimental/clinical_eval_error_analysis.ipynb`

Its cell 6 is literally `# COMBINE DATASETS` →
`train_df = pd.concat([histo_train_df, smartom_train_df])`. It trains **one model
on both datasets**, which is the opposite of the manuscript's central claim
("The same architectural design is trained and evaluated separately for each
modality"). It is stored under `experimental/` for its evaluation/plotting code
only. Do **not** cite it as the training pipeline.

---

## 2. Found but deliberately NOT copied

**Combined-training "universal / domain-adaptive" family** — all of these do
`pd.concat([histo_train_df, smartom_train_df])`:

- `Final_Universal_Domain_Adaptive_Histo_SmartOM_Model_3CM.ipynb`
- `notebookef6c2b0ab5 (3).ipynb`, `notebookef6c2b0ab5 (1).ipynb`
- `final-smart-histo_losscurve.ipynb`, `final-smart-histo (1).ipynb`
- `histo-smat.ipynb`

Putting any of these next to the manuscript would contradict §2.2–§2.3 and hand
reviewer 2 the "you claim dual-domain but share everything" argument. They stay
out.

**Trust / uncertainty / accuracy-chasing line** — `hitopath.ipynb`,
`smartomall.ipynb`, `histopathalogy1.ipynb`, `orglsmart.ipynb`, `90+.ipynb`,
`testacc60+.ipynb`, `30sto50acc.ipynb`,
`smart_om_high_accuracy_baseline_fixed.ipynb`,
`smart_om_attention_quality_trust_uncertainty_notebook.ipynb`.

Reasons: Keras/TensorFlow (rest of the repo is PyTorch), several read a
*different* dataset copy (`/kaggle/input/datasets/harsha12006/smrtomm/SMART-OM`),
and the filenames themselves (`90+`, `testacc60+`, `30sto50acc`) read as
accuracy chasing. Useful ideas (trust score, MC-dropout uncertainty, quality
gating) — not presentable as evidence.

**Other projects:** `medi-intel-xgboost*` / `notebook7106c499c3*` (11 files,
respiratory differential diagnosis), `AgriVision_AI_*` (3 files, crop disease),
`client-1-swin-vit*` / `client-2-crossvit*` (federated HETFL line).

**Exact duplicates of this repository:** `E:\Downloads\researchpaper\` mirrors
this folder. Verified byte-identical by MD5 for the two key notebooks:
`ablation/a7(final).ipynb` = `notebookef6c2b0ab5 (6) (1).ipynb`,
`models/notebook2f2da14d78 (3).ipynb` = `notebook2f2da14d78.ipynb`.
**No newer or better ablation/model code exists on the machine** — the copies
already in this repo are the latest.

**Superseded variants:** `notebook2f2da14d78 (2).ipynb` ("DenseNet201 Only
Ablation Notebook", 46 KB) is replaced by `a0`–`a7`;
`notebook2f2da14d78 (1).ipynb` (1.7 MB) is a preprocessing-figure generator
replaced by `figures/02`.

---

## 3. What the sweep did *not* find

No notebook anywhere performs a **subject-level / grouped split**. Every split
in the corpus is image-level `train_test_split`, exactly as in `a7` and the
`models/` notebook. The reviewers' main objection cannot be answered with
existing material — it needs new code and a re-run.
