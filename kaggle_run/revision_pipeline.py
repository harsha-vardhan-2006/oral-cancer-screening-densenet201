"""Run the whole CVIP revision chain unattended, resumably.

    py -3 kaggle_run/revision_pipeline.py            # BACKGROUND, logs to file

Stages, each skipped if its output is already present:

  1. wait for the grouped-split main run -> results/
  2. push + wait ablation_smart        -> results/ablation_smart/
  3. push + wait ablation_histo        -> results/ablation_histo/
  4. merge every metrics_runs.csv -> results/metrics_runs_all.csv, build tables

Pushes are retried until Kaggle accepts them: the account allows two
concurrent GPU sessions, so a third push is rejected with
"Maximum batch GPU session count of 2 reached" and must be retried.
Nothing here cancels a running kernel.
"""
import os, sys, time, json, pathlib, shutil, subprocess

import pandas as pd

os.environ["KAGGLE_API_TOKEN"] = pathlib.Path("C:/SPB_Data/.kaggle/access_token").read_text().strip()
from kaggle.api.kaggle_api_extended import KaggleApi

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
LOG = HERE / "pipeline.log"
PY = sys.executable

STAGES = [
    ("main", "dark240706/oral-cancer-grouped-main", RESULTS),
    ("ablation_smart", "dark240706/oral-cancer-ablation-smart", RESULTS / "ablation_smart"),
    ("ablation_histo", "dark240706/oral-cancer-ablation-histo", RESULTS / "ablation_histo"),
]
WAIT_STATUSES = ("RUNNING", "QUEUED", "PENDING")
DONE_STATUSES = ("COMPLETE", "ERROR", "CANCELACKNOWLEDGED")


def say(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(api, ref):
    try:
        return str(api.kernels_status(ref).status).split(".")[-1]
    except Exception:
        return "PENDING"          # no session yet: queued or not yet started


def push(api, stage, ref_id, every=300):
    """Push one stage, retrying while the GPU session limit is saturated."""
    d = HERE / ".push" / stage
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    src = (HERE / "train_production.py").read_text(encoding="utf-8")
    import re
    src, n = re.subn(r'^STAGE = "\w+"', f'STAGE = "{stage}"', src, count=1, flags=re.M)
    assert n == 1
    (d / "train_production.py").write_text(src, encoding="utf-8")
    meta = json.loads((HERE / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta["id"] = ref_id
    meta["title"] = ref_id.split("/", 1)[1]
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for attempt in range(1, 200):
        res = api.kernels_push(str(d))
        err = getattr(res, "error", "") or ""
        if not err and getattr(res, "ref", ""):
            say(f"{stage}: pushed {res.ref} v{res.version_number}")
            shutil.rmtree(d, ignore_errors=True)
            return
        if "Maximum batch GPU session" in err:
            say(f"{stage}: GPU slots busy (attempt {attempt}), retry in {every//60} min")
        else:
            say(f"{stage}: push refused ({err or 'no ref'}), retry in {every//60} min")
        time.sleep(every)


def wait(api, ref, tag, every=180):
    while True:
        st = status(api, ref)
        if st in DONE_STATUSES:
            say(f"{tag}: {st}")
            return st
        say(f"{tag}: {st}")
        time.sleep(every)


def fetch(api, ref, dest, tag):
    dest.mkdir(parents=True, exist_ok=True)
    api.kernels_output(ref, path=str(dest))
    for p in dest.glob("*.log"):
        p.rename(dest / f"{tag}.log")
    files = sorted(dest.iterdir())
    say(f"{tag}: downloaded {len(files)} files -> {dest}")
    return files


def merge():
    out = RESULTS / "metrics_runs_all.csv"
    frames = []
    for p in [RESULTS / "metrics_runs.csv"] + [d / "metrics_runs.csv" for _, _, d in STAGES[1:]]:
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        say("merge: no metrics_runs.csv found")
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["tag", "seed"], keep="last")
    df.to_csv(out, index=False)
    say(f"merge: {len(df)} rows, {df.tag.nunique()} configurations -> {out}")
    return out


def tables(csv):
    if csv is None:
        return
    r = subprocess.run([PY, str(HERE / "make_tables.py"), str(csv)],
                       capture_output=True, text=True, encoding="utf-8")
    say("tables: " + ("ok" if r.returncode == 0 else f"FAILED {r.returncode}"))
    if r.returncode:
        say(r.stderr[-2000:])
    else:
        (RESULTS / "tables.md").write_text(r.stdout, encoding="utf-8")
        say(f"tables: written to {RESULTS / 'tables.md'}")

    b = subprocess.run([PY, str(HERE / "analyze_preds.py"), str(RESULTS)],
                       capture_output=True, text=True, encoding="utf-8")
    say("bootstrap: " + ("ok" if b.returncode == 0 else f"FAILED {b.returncode}"))
    if b.returncode:
        say(b.stderr[-1500:])


def main():
    api = KaggleApi()
    api.authenticate()
    have = "--force" not in sys.argv

    stage, ref, dest = STAGES[0]
    if have and (RESULTS / "metrics_runs.csv").exists():
        say("main: results already present, skipping")
    else:
        st = wait(api, ref, stage)
        if st == "COMPLETE":
            fetch(api, ref, RESULTS, stage)
        else:
            say(f"{stage}: ended {st}, nothing to download")

    for stage, ref, dest in STAGES[1:]:
        if have and (dest / "metrics_runs.csv").exists():
            say(f"{stage}: results already present, skipping")
            continue
        push(api, stage, ref)
        st = wait(api, ref, stage)
        if st == "COMPLETE":
            fetch(api, ref, dest, stage)
        else:
            say(f"{stage}: ended {st}, nothing to download")

    tables(merge())
    say("pipeline finished")


if __name__ == "__main__":
    main()
