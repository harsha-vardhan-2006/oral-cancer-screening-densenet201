"""
Subject-grouped re-run for the CVIP2026 submission (Paper 999).

Addresses the three things the reviewers actually require:
  1. SMART-OM split is grouped by subject, so no patient appears in two splits.
  2. Ablation rows differ by exactly one variable, and every row is scored at
     BOTH threshold 0.5 and a validation-tuned threshold.
  3. Per-seed results plus a fixed-90%-sensitivity operating point, so the
     screening trade-off is visible instead of hidden behind one accuracy.

STAGE (below) selects what runs: smoke | main | ablation_smart | ablation_histo.
Every finished run appends one row to /kaggle/working/metrics_runs.csv, so a
re-push continues rather than restarting.
"""
import os, re, json, time, glob, random, hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, confusion_matrix,
                             balanced_accuracy_score, f1_score)

# ---------------------------------------------------------------------------
STAGE = "ablation_smart"            # smoke | main | ablation_smart | ablation_histo
SEEDS = [3, 5, 11]
EPOCHS_SMART = 45
EPOCHS_HISTO = 22
PATIENCE = 9
IMG_SIZE = 384
BATCH = 10
LR_BACKBONE = 1.2e-5
LR_HEAD = 1.2e-4
WD = 1e-4
FOCAL_GAMMA = 1.1
LABEL_SMOOTH = 0.01
DROPOUT = 0.30
FREEZE_EPOCHS = 3
THR_LO, THR_HI, THR_ST = 0.15, 0.85, 0.01
NUM_WORKERS = 4
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
# ---------------------------------------------------------------------------

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
SMART_NATURE = ["01. Normal", "02. Variation from normal", "03. OPMD", "04. Oral Cancer"]


def seed_everything(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    os.environ["PYTHONHASHSEED"] = str(s)


def find_inputs():
    smart_root = histo_root = meta_xlsx = None
    for p in glob.glob("/kaggle/input/**/SMART-OM", recursive=True):
        if os.path.isdir(p):
            smart_root = p
            break
    for p in glob.glob("/kaggle/input/**/Patient_s*Metadata.xlsx", recursive=True):
        meta_xlsx = p
        break
    for p in glob.glob("/kaggle/input/**/train/Normal", recursive=True):
        histo_root = os.path.dirname(os.path.dirname(p))
        break
    return smart_root, histo_root, meta_xlsx


def subject_id(path):
    """SMITA00001_* -> SMITA00001 ; 'Ca 2.jpg' -> CA2 ; '5 - DT.jpg' -> NUM5.

    The NUM* rule groups the numeric-only filenames by leading number, which is
    the most conservative reading available (over-grouping never leaks).
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"(SMITA\d+)", stem, re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r"Ca\s*(\d+)", stem, re.I)
    if m:
        return f"CA{m.group(1)}"
    m = re.match(r"^(\d+)\s*[-_ ]", stem)
    if m:
        return f"NUM{m.group(1)}"
    return None


def build_smartom_df(smart_root):
    rows = []
    for nature in SMART_NATURE:
        base = os.path.join(smart_root, nature, "01. Unannotated")
        if not os.path.isdir(base):
            continue
        for dirpath, _, files in os.walk(base):
            for f in files:
                if f.lower().endswith(IMG_EXT):
                    rows.append({"image_path": os.path.join(dirpath, f),
                                 "nature": nature,
                                 "site": os.path.basename(dirpath)})
    df = pd.DataFrame(rows)
    df["label"] = df["nature"].map(lambda x: 0 if x.startswith("01.") else 1)
    df["subject"] = df["image_path"].map(subject_id)
    n_unk = int(df["subject"].isna().sum())
    df.loc[df["subject"].isna(), "subject"] = [f"UNK{i:03d}" for i in range(n_unk)]
    return df, n_unk


def grouped_split(df, seed=42):
    """Stratified group split: matched class balance, disjoint subjects."""
    y, g = df["label"].values, df["subject"].values
    X = np.arange(len(df))
    tr, te = list(StratifiedGroupKFold(n_splits=5, shuffle=True,
                                       random_state=seed).split(X, y, g))[0]
    i_tr, i_va = list(StratifiedGroupKFold(n_splits=4, shuffle=True,
                                           random_state=seed).split(tr, y[tr], g[tr]))[0]
    out = df.copy()
    out["split"] = "train"
    out.loc[tr[i_va], "split"] = "val"
    out.loc[te, "split"] = "test"
    return out


def build_histo_df(histo_root):
    rows = []
    for folder in ("train", "val", "test"):
        base = os.path.join(histo_root, folder)
        if not os.path.isdir(base):
            continue
        for cls in sorted(os.listdir(base)):
            cdir = os.path.join(base, cls)
            if not os.path.isdir(cdir):
                continue
            for f in os.listdir(cdir):
                if f.lower().endswith(IMG_EXT):
                    rows.append({"image_path": os.path.join(cdir, f),
                                 "split": folder, "class_name": cls,
                                 "label": 0 if cls.lower().startswith("normal") else 1})
    df = pd.DataFrame(rows)

    def md5(p):
        try:
            return hashlib.md5(open(p, "rb").read()).hexdigest()
        except Exception:
            return "ERR"

    df["subject"] = "NOSUBJ"       # mirror exposes no patient/slide id
    df["content_hash"] = df["image_path"].map(md5)
    return df


class Letterbox:
    def __init__(self, size):
        self.size = size

    def __call__(self, im):
        w, h = im.size
        s = self.size / max(w, h)
        im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))),
                       Image.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        canvas.paste(im, ((self.size - im.size[0]) // 2,
                          (self.size - im.size[1]) // 2))
        return canvas


def clahe_white_balance(im):
    try:
        import cv2
        a = np.asarray(im).astype(np.float32)
        m = a.reshape(-1, 3).mean(0)
        gain = m.mean() / np.maximum(m, 1e-6)
        a = np.clip(a * gain, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)
        l, aa, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return Image.fromarray(cv2.cvtColor(cv2.merge([l, aa, b]), cv2.COLOR_LAB2RGB))
    except Exception:
        return im


class OralDS(Dataset):
    def __init__(self, df, train=False, smart=False, augment=True):
        self.df = df.reset_index(drop=True)
        self.smart = smart
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ops = [Letterbox(IMG_SIZE)]
        if train and augment:
            ops.append(transforms.RandomHorizontalFlip())
        ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
        self.tf = transforms.Compose(ops)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        im = Image.open(r["image_path"]).convert("RGB")
        if self.smart:
            im = clahe_white_balance(im)
        return self.tf(im), int(r["label"]), i


class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p),
                                     (1, 1)).pow(1.0 / self.p).flatten(1)


class Net(nn.Module):
    """DenseNet201 + (GeM | GAP) + (deep adapter | linear) head."""

    def __init__(self, use_gem=True, use_adapter=True, dropout=DROPOUT, pretrained=True):
        super().__init__()
        w = models.DenseNet201_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = models.densenet201(weights=w).features
        self.pool = GeM() if use_gem else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if use_adapter:
            self.head = nn.Sequential(
                nn.Linear(1920, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(256, 2))
        else:
            self.head = nn.Linear(1920, 2)

    def forward(self, x):
        return self.head(self.pool(F.relu(self.features(x), inplace=True)))

    def set_backbone_trainable(self, flag):
        for p in self.features.parameters():
            p.requires_grad = flag


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=FOCAL_GAMMA, ls=LABEL_SMOOTH):
        super().__init__()
        # registered as a buffer so .cuda() moves the class weights with the module
        self.register_buffer("weight",
                             weight if weight is not None else torch.zeros(0),
                             persistent=False)
        self.gamma, self.ls = gamma, ls

    def forward(self, logits, target):
        n = logits.size(-1)
        onehot = torch.full_like(logits, self.ls / n)
        onehot.scatter_(1, target.unsqueeze(1), 1.0 - self.ls + self.ls / n)
        logp = F.log_softmax(logits, dim=-1)
        loss = -(onehot * logp * (1 - logp.exp()).pow(self.gamma))
        if self.weight.numel():
            loss = loss * self.weight.detach().unsqueeze(0)
        return loss.sum(1).mean()


def effective_weights(y, beta=0.999, cap=(0.6, 3.0)):
    counts = np.bincount(y, minlength=2).astype(np.float64)
    eff = 1.0 - np.power(beta, np.maximum(counts, 1))
    w = (1.0 - beta) / np.maximum(eff, 1e-12)
    w = w / w.sum() * 2
    return torch.tensor(np.clip(w, *cap), dtype=torch.float32)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, ys = [], []
    for x, y, _ in loader:
        x = x.cuda(non_blocking=True)
        probs.append(torch.softmax(model(x), 1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {"threshold": float(thr),
            "accuracy": float((tp + tn) / len(y)),
            "sensitivity": float(sens), "specificity": float(spec),
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "f1": float(f1_score(y, pred, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "n": int(len(y)), "n_pos": int(y.sum())}


def tuned_threshold(y, p):
    best, best_score = 0.5, -1.0
    for thr in np.arange(THR_LO, THR_HI + 1e-9, THR_ST):
        m = metrics_at(y, p, thr)
        score = 0.5 * m["balanced_accuracy"] + 0.3 * m["f1"] + 0.2 * m["accuracy"]
        if score > best_score:
            best, best_score = float(thr), score
    return best, best_score


def sensitivity_operating_point(y, p, target=0.90):
    cand = []
    for thr in np.arange(THR_LO, THR_HI + 1e-9, THR_ST):
        m = metrics_at(y, p, thr)
        if m["sensitivity"] >= target:
            cand.append((m["specificity"], float(thr)))
    if not cand:
        return None
    spec, thr = max(cand)
    return {"target_sensitivity": target, "threshold": thr, "val_specificity": round(spec, 4)}


def make_loader(df, train, smart, use_sampler, augment=True):
    ds = OralDS(df, train=train, smart=smart, augment=augment)
    sampler = None
    if train and use_sampler:
        counts = df["label"].value_counts()
        w = df["label"].map(lambda c: 1.0 / counts[c]).values.astype(np.float64)
        sampler = WeightedRandomSampler(torch.DoubleTensor(w), num_samples=len(df),
                                        replacement=True)
    return DataLoader(ds, batch_size=BATCH, shuffle=(train and sampler is None),
                      sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True)


def train_run(tag, df, epochs, seed, smart, use_gem=True, use_adapter=True,
              use_sampler=True, use_weights=True, dropout=DROPOUT, tl=LABEL_SMOOTH,
              augment=True):
    seed_everything(seed)
    tr, va, te = df[df.split == "train"], df[df.split == "val"], df[df.split == "test"]
    if STAGE == "smoke":
        tr = tr.groupby("label", group_keys=False).head(100)
        va = va.groupby("label", group_keys=False).head(30)
        te = te.groupby("label", group_keys=False).head(30)

    dl_tr = make_loader(tr, True, smart, use_sampler, augment)
    dl_va = make_loader(va, False, smart, False)
    dl_te = make_loader(te, False, smart, False)

    model = Net(use_gem=use_gem, use_adapter=use_adapter, dropout=dropout).cuda()
    wts = effective_weights(tr.label.values) if use_weights else None
    crit = FocalLoss(weight=wts, ls=tl).cuda()
    head_params = [p for n_, p in model.named_parameters() if not n_.startswith("features.")]
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": LR_BACKBONE},
        {"params": head_params, "lr": LR_HEAD}], weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if FREEZE_EPOCHS > 0:
        model.set_backbone_trainable(False)

    print(f"[{tag}] n_train={len(tr)} ({int(tr.label.sum())} pos) "
          f"n_val={len(va)} ({int(va.label.sum())} pos) n_test={len(te)} "
          f"({int(te.label.sum())} pos) params={sum(p.numel() for p in model.parameters()):,}",
          flush=True)

    best = {"score": -1.0, "state": None, "epoch": -1}
    hist, bad = [], 0
    for ep in range(1, epochs + 1):
        if FREEZE_EPOCHS > 0 and ep == FREEZE_EPOCHS + 1:
            model.set_backbone_trainable(True)
        model.train()
        tot, n = 0.0, 0
        for x, y, _ in dl_tr:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        yv, pv = predict(model, dl_va)
        thr_v, score = tuned_threshold(yv, pv)
        m05 = metrics_at(yv, pv, 0.5)
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1),
                     "val_acc_at_0.5": m05["accuracy"],
                     "val_balacc_at_0.5": m05["balanced_accuracy"],
                     "val_thr": thr_v, "val_score": score,
                     "val_sens_at_thr": metrics_at(yv, pv, thr_v)["sensitivity"]})
        print(f"[{tag}] ep{ep:02d} loss={tot/max(n,1):.4f} "
              f"val_acc@0.5={m05['accuracy']:.4f} thr={thr_v:.2f} score={score:.4f}", flush=True)
        if score > best["score"]:
            best = {"score": score, "epoch": ep, "thr": thr_v,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[{tag}] early stop at epoch {ep}", flush=True)
                break

    model.load_state_dict(best["state"])
    yv, pv = predict(model, dl_va)
    thr, _ = tuned_threshold(yv, pv)
    op = sensitivity_operating_point(yv, pv, 0.90)
    yt, pt = predict(model, dl_te)
    res = {"tag": tag, "seed": seed, "dataset": "SMART-OM" if smart else "Histopathology",
           "best_epoch": best["epoch"], "epochs_ran": len(hist),
           "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
           "n_train_pos": int(tr.label.sum()), "n_val_pos": int(va.label.sum()),
           "n_test_pos": int(te.label.sum()),
           "n_subjects_train": int(tr.subject.nunique()),
           "n_subjects_val": int(va.subject.nunique()),
           "n_subjects_test": int(te.subject.nunique()),
           "threshold_tuned": thr,
           "at_0.5": metrics_at(yt, pt, 0.5),
           "at_tuned": metrics_at(yt, pt, thr),
           "at_90sens": (dict(metrics_at(yt, pt, op["threshold"]), **op)) if op else None,
           "auc": float(roc_auc_score(yt, pt)) if len(set(yt)) > 1 else None}

    pd.DataFrame(hist).to_csv(OUT / f"history_{tag}_s{seed}.csv", index=False)
    np.savez(OUT / f"preds_{tag}_s{seed}.npz", y=yt, p=pt,
             paths=te.image_path.values.astype(str))
    return res


def log_result(res):
    f = OUT / "metrics_runs.csv"
    row = {k: v for k, v in res.items() if not isinstance(v, dict)}
    for key in ("at_0.5", "at_tuned", "at_90sens"):
        if isinstance(res.get(key), dict):
            for k, v in res[key].items():
                row[f"{key}_{k}"] = v
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
    print("RESULT: " + json.dumps(res, default=str), flush=True)


def main():
    t0 = time.time()
    print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
          flush=True)
    smart_root, histo_root, meta = find_inputs()
    print("smart_root:", smart_root, "\nhisto_root:", histo_root,
          "\nmetadata:", meta, "\nSTAGE:", STAGE, flush=True)

    sdf = hdf = None
    if STAGE in ("smoke", "main", "ablation_smart"):
        assert smart_root, "SMART-OM dataset not mounted"
        sdf, n_unk = build_smartom_df(smart_root)
        sdf = grouped_split(sdf)
        sdf[["image_path", "nature", "site", "label", "subject", "split"]].to_csv(
            OUT / "smartom_grouped_split.csv", index=False)
        print("SMART-OM:", len(sdf), "images |", sdf.subject.nunique(), "subject groups |",
              sdf.split.value_counts().to_dict(), "| unfiled subjects:", n_unk, flush=True)
        print("subject overlap train/test:",
              len(set(sdf[sdf.split == 'train'].subject) & set(sdf[sdf.split == 'test'].subject)),
              "| train/val:",
              len(set(sdf[sdf.split == 'train'].subject) & set(sdf[sdf.split == 'val'].subject)),
              flush=True)
    if STAGE in ("smoke", "main", "ablation_histo"):
        assert histo_root, "histopathology dataset not mounted"
        hdf = build_histo_df(histo_root)
        dup = hdf[hdf.content_hash.duplicated(keep=False)]
        crossing = dup.groupby("content_hash").split.nunique()
        n_cross = int((crossing > 1).sum())
        print("Histo:", len(hdf), "images |", hdf.split.value_counts().to_dict(),
              "| exact duplicate files:", int(hdf.content_hash.duplicated().sum()),
              f"| duplicate groups spanning >1 split: {n_cross}", flush=True)
        if n_cross:
            bad = set(crossing[crossing > 1].index)
            dup[dup.content_hash.isin(bad)].sort_values("content_hash").to_csv(
                OUT / "histo_cross_split_duplicates.csv", index=False)
        hdf[["image_path", "split", "class_name", "label", "content_hash"]].to_csv(
            OUT / "histo_split.csv", index=False)

    if STAGE == "smoke":
        log_result(train_run("smoke_smart", sdf, epochs=2, seed=3, smart=True))
        print("SMOKE OK in %.1f min" % ((time.time() - t0) / 60), flush=True)
        return

    if STAGE == "main":
        # Paper configuration as actually run: class-weighted focal loss, NO
        # balanced sampler (the manuscript's "weighted random sampling" claim is
        # false for SMART-OM; the sampler is tested as an ablation instead).
        for seed in SEEDS:
            log_result(train_run("proposed_smartom", sdf, EPOCHS_SMART, seed, smart=True,
                                 use_sampler=False, use_weights=True))
        for seed in SEEDS:
            log_result(train_run("proposed_histo", hdf, EPOCHS_HISTO, seed, smart=False,
                                 use_sampler=True, use_weights=True))
        print("MAIN done in %.1f h" % ((time.time() - t0) / 3600), flush=True)
        return

    if STAGE == "ablation_smart":
        ladder = [
            ("A0_plain_gap", dict(use_gem=False, use_adapter=False, use_sampler=False, use_weights=False, tl=0.0)),
            ("A1_plus_gem", dict(use_gem=True, use_adapter=False, use_sampler=False, use_weights=False, tl=0.0)),
            ("A2_plus_adapter", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=False, tl=0.0, dropout=0.0)),
            ("A3_plus_dropout", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=False, tl=0.0, dropout=0.30)),
            ("A4_plus_label_smoothing", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=False, tl=0.01, dropout=0.30)),
            ("A5_plus_class_weights", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=True, tl=0.01, dropout=0.30)),
            ("A6_plus_balanced_sampler", dict(use_gem=True, use_adapter=True, use_sampler=True, use_weights=True, tl=0.01, dropout=0.30)),
        ]
        for name, kw in ladder:
            log_result(train_run(name, sdf, EPOCHS_SMART, 3, smart=True, **kw))
        return

    if STAGE == "ablation_histo":
        ladder = [
            ("H_A0_plain_gap", dict(use_gem=False, use_adapter=False, use_sampler=False, use_weights=False, tl=0.0)),
            ("H_A1_plus_gem", dict(use_gem=True, use_adapter=False, use_sampler=False, use_weights=False, tl=0.0)),
            ("H_A2_plus_adapter", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=False, tl=0.0, dropout=0.0)),
            ("H_A3_plus_dropout", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=False, tl=0.0, dropout=0.30)),
            ("H_A4_plus_label_smoothing", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=False, tl=0.01, dropout=0.30)),
            ("H_A5_plus_class_weights", dict(use_gem=True, use_adapter=True, use_sampler=False, use_weights=True, tl=0.01, dropout=0.30)),
            ("H_A6_plus_balanced_sampler", dict(use_gem=True, use_adapter=True, use_sampler=True, use_weights=True, tl=0.01, dropout=0.30)),
        ]
        for name, kw in ladder:
            log_result(train_run(name, hdf, EPOCHS_HISTO, 3, smart=False, **kw))
        return


if __name__ == "__main__":
    main()
