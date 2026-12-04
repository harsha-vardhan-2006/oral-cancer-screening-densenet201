"""Push one STAGE of train_production.py as its own Kaggle kernel.

    py -3 kaggle_run/push.py main
    py -3 kaggle_run/push.py ablation_smart
    py -3 kaggle_run/push.py ablation_histo

Each stage gets its own kernel id so a later push does not cancel a running
one. The single script source is copied with only the STAGE line rewritten.
"""
import os, re, sys, json, pathlib, shutil

HERE = pathlib.Path(__file__).parent
BUILD = HERE / ".push"

STAGES = {
    "main":           ("dark240706/oral-cancer-grouped-main",   ""),
    "ablation_smart": ("dark240706/oral-cancer-ablation-smart", "oral-cancer-ablation-smart"),
    "ablation_histo": ("dark240706/oral-cancer-ablation-histo", "oral-cancer-ablation-histo"),
    "dedup":          ("dark240706/oral-cancer-dedup-histo",   "oral-cancer-dedup-histo"),
    "main_convnext":  ("dark240706/oral-cancer-convnext",     "oral-cancer-convnext"),
    "main_effnetv2":  ("dark240706/oral-cancer-effnetv2",     "oral-cancer-effnetv2"),
    "main_swin":      ("dark240706/oral-cancer-swin",         "oral-cancer-swin"),
}


REQUIRED_FILES = ("train_production.py", "mega_ensemble.py", "kernel-metadata.json")


def validate_package(d, stage, kid):
    """Validate a built kernel directory without contacting Kaggle."""
    errors = []
    for fname in REQUIRED_FILES:
        if not (d / fname).is_file():
            errors.append(f"missing {fname}")
    if errors:
        return errors
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    if meta.get("id") != kid:
        errors.append(f"id {meta.get('id')!r} != {kid!r}")
    if meta.get("title") != kid.split("/", 1)[1]:
        errors.append(f"title {meta.get('title')!r} does not slugify to the id")
    if meta.get("code_file") != "train_production.py":
        errors.append(f"code_file {meta.get('code_file')!r}")
    if meta.get("kernel_type") != "script":
        errors.append(f"kernel_type {meta.get('kernel_type')!r}")
    if not meta.get("dataset_sources"):
        errors.append("no dataset_sources")
    if not meta.get("enable_gpu"):
        errors.append("enable_gpu is not true")
    src = (d / "train_production.py").read_text(encoding="utf-8")
    if f'STAGE = "{stage}"' not in src:
        errors.append("STAGE not rewritten in packaged source")
    return errors


def main():
    dry = "--dry-run" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stage = args[0] if args else "main"
    if stage not in STAGES:
        sys.exit(f"stage must be one of {list(STAGES)}")
    kid, title = STAGES[stage]

    src = (HERE / "train_production.py").read_text(encoding="utf-8")
    src, n = re.subn(r'^STAGE = "\w+"', f'STAGE = "{stage}"', src, count=1, flags=re.M)
    assert n == 1, "could not rewrite the STAGE line"

    d = BUILD / stage
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "train_production.py").write_text(src, encoding="utf-8")
    # Also copy the corrected mega_ensemble.py so ensemble validation goes out with the kernel
    me_src = (HERE / "mega_ensemble.py").read_text(encoding="utf-8")
    (d / "mega_ensemble.py").write_text(me_src, encoding="utf-8")
    meta = json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = kid
    meta["title"] = kid.split("/", 1)[1]   # title must slugify to the id
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if dry:
        errors = validate_package(d, stage, kid)
        listing = sorted(p.name for p in d.iterdir())
        if errors:
            shutil.rmtree(d, ignore_errors=True)
            sys.exit(f"{stage}: PACKAGE INVALID - {'; '.join(errors)}")
        print(f"{stage:16s} -> PACKAGE OK  {listing}")
        shutil.rmtree(d)
        return

    os.environ["KAGGLE_API_TOKEN"] = pathlib.Path(
        "C:/SPB_Data/.kaggle/access_token").read_text().strip()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    res = api.kernels_push(str(d))
    err = getattr(res, "error", "") or ""
    if err or not getattr(res, "ref", ""):
        shutil.rmtree(d, ignore_errors=True)
        sys.exit(f"{stage}: PUSH REJECTED - {err or 'no ref returned'}")
    print(f"{stage:16s} -> {res.ref}  v{res.version_number}")
    shutil.rmtree(d)


if __name__ == "__main__":
    main()
