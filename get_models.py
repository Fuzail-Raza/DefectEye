r"""Download the DefectEye demo models from the GitHub Release and put them where the demo expects them.

    python get_models.py            (or double-click get_models.bat)

The trained models are too big for a git repository (about 2.1 GB), so they are attached to the
GitHub Release as zip files. This script:
  1. downloads the zips into  submission_demo_models/_download/   (skips files already downloaded),
  2. unzips them into          submission_demo_models/
  3. copies them into           ui/models/  and  ui/data/type/   (via ui.tools.fetch_models)
Only the Python standard library is used, so it works before anything is installed.
"""
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "Fuzail-Raza/DefectEye"
TAG = "v1.0"
ASSETS = ["DefectEye_models_accurate.zip", "DefectEye_models_balanced_fast.zip", "DefectEye_type_weights.zip"]

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "submission_demo_models"
DL = TARGET / "_download"


def download(name):
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
    out = DL / name
    if out.is_file() and zipfile.is_zipfile(out):
        print(f"  already downloaded: {name}")
        return out
    tmp = out.with_suffix(".part")
    print(f"  downloading {name} ...", flush=True)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 2**20:7.0f} / {total / 2**20:.0f} MB", end="", flush=True)
    print()
    tmp.replace(out)
    return out


def main():
    DL.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the models from https://github.com/{REPO}/releases/tag/{TAG}")
    for name in ASSETS:
        z = download(name)
        print(f"  unzipping {name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(TARGET)
    print("Copying the models into ui/ ...")
    subprocess.run([sys.executable, "-m", "ui.tools.fetch_models", str(TARGET)], cwd=ROOT, check=True)
    if "--keep-zips" not in sys.argv:
        shutil.rmtree(DL, ignore_errors=True)
    print("\nDone. Start the demo with ui\\run_demo.bat (Windows) or: python -m ui.app")


if __name__ == "__main__":
    main()
