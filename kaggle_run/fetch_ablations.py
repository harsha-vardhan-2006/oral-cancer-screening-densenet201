"""Unattended pipeline (hours): ablations -> dedup -> backbone comparison.

    py -3 kaggle_run/fetch_ablations.py          # foreground
    or run in BACKGROUND and tail kaggle_run/fetch_ablations.log

Never cancels a running kernel: pushes new kernels only when a GPU slot is free.
"""
import os, sys, time, json, pathlib, shutil, subprocess

os.environ["KAGGLE_API_TOKEN"] = pathlib.Path("C:/SPB_Data/.kaggle/access_token").read_text().strip()
from kaggle.api.kaggle_api_extended import KaggleApi

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
LOG = HERE / "fetch_ablations.log"
PY = sys.executable

ABLATIONS = [
    ("ablation_smart", "dark240706/oral-cancer-ablation-smart", RESULTS / "ablation_smart"),
    ("ablation_histo", "dark240706/oral-cancer-ablation-histo", RESULTS / "ablation_histo"),
]
DEDUP = ("dedup", "dark240706/oral-cancer-dedup-histo", RESULTS / "dedup")
BACKBONES = [
    ("main_convnext", "dark240706/oral-cancer-convnext", RESULTS / "convnext"),
    ("main_effnetv2", "dark240706/oral-cancer-effnetv2", RESULTS / "effnetv2"),
]
DONE = ("COMPLETE", "ERROR", "CANCELACKNOWLEDGED")


def say(m):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {m}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(api, ref):
    try:
        return str(api.kernels_status(ref).status).split(".")[-1]
    except Exception:
        return "PENDING"


def wait_and_download(api, tag, ref, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "metrics_runs.csv").exists():
        say(f"{tag}: already downloaded, skipping")
        return True
    say(f"{tag}: waiting")
    while True:
        st = status(api, ref)
        if st in DONE:
            say(f"{tag}: {st}")
            break
        say(f"{tag}: {st}")
        time.sleep(180)
    if st == "COMPLETE":
        api.kernels_output(ref, path=str(dest))
        for p in dest.glob("*.log"):
            p.rename(dest / f"{tag}.log")
        say(f"{tag}: downloaded {len(list(dest.iterdir()))} files")
        return True
    say(f"{tag}: NOT complete ({st}); skipping download")
    return False


def main():
    api = KaggleApi()
    api.authenticate()

    # Phase 1: ablations
    for tag, ref, dest in ABLATIONS:
        wait_and_download(api, tag, ref, dest)

    # Phase 2: dedup (GPU slot now free)
    tag, ref, dest = DEDUP
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / "metrics_runs.csv").exists():
        say("pushing dedup kernel")
        r = subprocess.run([PY, str(HERE / "push.py"), "dedup"],
                           capture_output=True, text=True, encoding="utf-8")
        say("push dedup: " + ("ok" if r.returncode == 0 else f"FAILED {r.returncode} {r.stderr[-300:]}"))
        if r.returncode == 0:
            wait_and_download(api, tag, ref, dest)

    # Phase 3: backbone comparison (both in parallel)
    for st, _, _ in BACKBONES:
        say(f"pushing {st}")
        r = subprocess.run([PY, str(HERE / "push.py"), st],
                           capture_output=True, text=True, encoding="utf-8")
        say(f"push {st}: " + ("ok" if r.returncode == 0 else f"FAILED {r.returncode} {r.stderr[-300:]}"))
    for tag, ref, dest in BACKBONES:
        wait_and_download(api, tag, ref, dest)

    # Phase 3b: swin (after a slot frees)
    say("pushing main_swin")
    r = subprocess.run([PY, str(HERE / "push.py"), "main_swin"],
                       capture_output=True, text=True, encoding="utf-8")
    say("push main_swin: " + ("ok" if r.returncode == 0 else f"FAILED {r.returncode} {r.stderr[-300:]}"))
    if r.returncode == 0:
        wait_and_download(api, "main_swin", "dark240706/oral-cancer-swin", RESULTS / "swin")

    # Phase 4: merge everything
    pd = __import__("pandas")
    frames = []
    csvs = [RESULTS / "metrics_runs.csv"] + [d / "metrics_runs.csv" for _, _, d in ABLATIONS] \
           + [DEDUP[2] / "metrics_runs.csv"] + [d / "metrics_runs.csv" for _, _, d in BACKBONES] \
           + [RESULTS / "swin" / "metrics_runs.csv"]
    for p in csvs:
        if p.exists():
            frames.append(pd.read_csv(p))
    if frames:
        df = pd.concat(frames, ignore_index=True).drop_duplicates(
            subset=["tag", "seed"], keep="last")
        df.to_csv(RESULTS / "metrics_runs_all.csv", index=False)
        say(f"merged: {len(df)} rows, {df.tag.nunique()} configurations")

    csv = RESULTS / "metrics_runs_all.csv"
    if csv.exists():
        r = subprocess.run([PY, str(HERE / "make_tables.py"), str(csv)],
                           capture_output=True, text=True, encoding="utf-8")
        say("tables: " + ("ok" if r.returncode == 0 else f"FAILED {r.returncode}"))
        if r.returncode == 0:
            (RESULTS / "tables_all.md").write_text(r.stdout, encoding="utf-8")
        else:
            say(r.stderr[-1500:])

    b = subprocess.run([PY, str(HERE / "analyze_preds.py"), str(RESULTS)],
                       capture_output=True, text=True, encoding="utf-8")
    say("bootstrap: " + ("ok" if b.returncode == 0 else f"FAILED {b.returncode}"))
    if b.returncode:
        say(b.stderr[-1000:])

    m = subprocess.run([PY, str(HERE / "mega_ensemble.py")],
                       capture_output=True, text=True, encoding="utf-8")
    say("mega_ensemble: " + ("ok" if m.returncode == 0 else f"FAILED {m.returncode}"))
    if m.returncode:
        say(m.stderr[-1000:])
    else:
        say(m.stdout[-2000:])

    say("fetch_ablations finished")


if __name__ == "__main__":
    main()
