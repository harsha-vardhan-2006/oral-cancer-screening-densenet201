"""Poll the rerun and, when it ends, download everything into ./results/.

    py -3 kaggle_run/status.py            # one status line
    py -3 kaggle_run/status.py --wait     # block until finished, then download
"""
import os, sys, time, pathlib, shutil

os.environ["KAGGLE_API_TOKEN"] = pathlib.Path("C:/SPB_Data/.kaggle/access_token").read_text().strip()
from kaggle.api.kaggle_api_extended import KaggleApi

REF = "dark240706/oral-cancer-grouped-main"
DEST = pathlib.Path("results")


def main():
    api = KaggleApi()
    api.authenticate()
    wait = "--wait" in sys.argv
    while True:
        st = str(api.kernels_status(REF).status).split(".")[-1]
        print(time.strftime("%H:%M:%S"), st, flush=True)
        if st in ("COMPLETE", "ERROR", "CANCELACKNOWLEDGED"):
            break
        if not wait:
            return
        time.sleep(60)

    DEST.mkdir(exist_ok=True)
    api.kernels_output(REF, path=str(DEST))
    for p in DEST.glob("*.log"):
        p.rename(DEST / "run.log")
    print("\nfiles in results/:")
    for p in sorted(DEST.iterdir()):
        print(f"  {p.name:44s} {p.stat().st_size:>10,}")


if __name__ == "__main__":
    main()
