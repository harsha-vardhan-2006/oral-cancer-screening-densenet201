"""Pull the main kernel source using the Kaggle Python API."""
from kaggle.api.kaggle_api_extended import KaggleApi
import os
import pathlib

# Authenticate using the existing token
os.environ["KAGGLE_API_TOKEN"] = pathlib.Path("C:/SPB_Data/.kaggle/access_token").read_text().strip()

api = KaggleApi()
print("[1] Authenticating with Kaggle...")
api.authenticate()
print("[SUCCESS] Authentication completed.")

print("[2] Pulling main kernel source...")
api.kernels_pull(
    "dark240706/oral-cancer-grouped-main",
    path="kaggle_run/remote_main",
    metadata=True
)
print("[SUCCESS] Kernel source pull completed.")