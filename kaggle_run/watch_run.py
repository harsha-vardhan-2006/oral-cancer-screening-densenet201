"""Watch the single authorized Kaggle run and download its outputs.

Writes kaggle_run/results/fresh_v6/status.json on every poll and, when the
kernel reaches a terminal state, downloads all output files into the same
directory. Exits after one terminal observation.
"""
import json
import os
import pathlib
import time

REF = "dark240706/oral-cancer-grouped-main"
OUT = pathlib.Path("kaggle_run/results/fresh_v6")
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "watcher.log"


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    os.environ["KAGGLE_API_TOKEN"] = pathlib.Path(
        "C:/SPB_Data/.kaggle/access_token").read_text().strip()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    log(f"watching {REF}")
    while True:
        try:
            s = api.kernels_status(REF)
            status = str(s.status).split(".")[-1]
            fail = getattr(s, "failureMessage", "") or ""
            rec = {"status": status, "failure": fail,
                   "total_seconds": getattr(s, "totalSeconds", None),
                   "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
            (OUT / "status.json").write_text(json.dumps(rec, indent=2))
        except Exception as e:
            log(f"status error: {e}")
            time.sleep(60)
            continue
        log(f"{status} total={rec['total_seconds']}s {fail}".strip())
        if status in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED"):
            if status == "COMPLETE":
                try:
                    api.kernels_output(REF, path=str(OUT), force=True, quiet=True)
                    log("outputs downloaded")
                except Exception as e:
                    log(f"download failed: {e}")
            else:
                try:
                    api.kernels_output(REF, path=str(OUT / "failed"), force=True,
                                       quiet=True)
                except Exception as e:
                    log(f"failed-output download unavailable: {e}")
            (OUT / "done.json").write_text(json.dumps(rec, indent=2))
            log("watcher finished")
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
