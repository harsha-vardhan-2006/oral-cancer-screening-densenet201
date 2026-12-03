"""Download the Kaggle kernel output and print its log as plain text."""
import os, sys, json, pathlib, shutil

os.environ["KAGGLE_API_TOKEN"] = pathlib.Path("C:/SPB_Data/.kaggle/access_token").read_text().strip()
from kaggle.api.kaggle_api_extended import KaggleApi

REF = "dark240706/oral-cancer-grouped-main"
dest = pathlib.Path(".kaggle_work/out")
if dest.exists():
    shutil.rmtree(dest)
api = KaggleApi()
api.authenticate()
print("status:", api.kernels_status(REF).status)
api.kernels_output(REF, path=str(dest))
logs = list(dest.glob("*.log"))
if not logs:
    print("no log; files:", [p.name for p in dest.iterdir()])
    sys.exit(1)
raw = logs[0].read_text(encoding="utf-8", errors="replace")
try:
    events = json.loads(raw)
    for e in events:
        print(e.get("data", ""), end="")
except Exception:
    print(raw[-6000:])
