r"""Download the DefectEye demo models from GitHub and put them where the demo expects them.

    python get_models.py            (or double-click get_models.bat)

The trained models (about 1.5 GB as zips, 2.1 GB unpacked) are too big for the main branch, so they are
stored on the separate branch "models" of this repository, split into parts under 100 MB. This script:
  1. downloads the parts listed in that branch's manifest.json into  submission_demo_models/_download/
     (parts already downloaded are skipped, so an interrupted download can simply be restarted),
  2. joins the parts into zip files and checks their SHA-256,
  3. unzips them into submission_demo_models/ and copies the models into ui/models/ and ui/data/type/
     (via ui.tools.fetch_models).
Only the Python standard library is used, so it works before anything else is installed.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = "Fuzail-Raza/DefectEye"
BRANCH = "models"
RAW = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/"

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "submission_demo_models"
DL = TARGET / "_download"


def fetch(url, out, label):
    tmp = out.with_name(out.name + ".tmp")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {label}: {done / 2**20:5.0f} / {total / 2**20:.0f} MB", end="", flush=True)
    print()
    tmp.replace(out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main():
    DL.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the models from https://github.com/{REPO}/tree/{BRANCH}")
    with urllib.request.urlopen(RAW + "manifest.json", timeout=60) as r:
        manifest = json.load(r)
    for z in manifest["zips"]:
        zpath = DL / z["name"]
        if not (zpath.is_file() and sha256(zpath) == z["sha256"]):
            for i, part in enumerate(z["parts"], 1):
                p = DL / part
                if not p.is_file():
                    fetch(RAW + part, p, f"{z['name']} part {i}/{len(z['parts'])}")
            with open(zpath, "wb") as out:
                for part in z["parts"]:
                    with open(DL / part, "rb") as f:
                        shutil.copyfileobj(f, out)
            if sha256(zpath) != z["sha256"]:
                for part in z["parts"]:
                    (DL / part).unlink(missing_ok=True)
                zpath.unlink(missing_ok=True)
                sys.exit(f"Checksum of {z['name']} is wrong (broken download). Run this script again.")
        print(f"  ok: {z['name']}, unzipping")
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(TARGET)
    print("Copying the models into ui/ ...")
    subprocess.run([sys.executable, "-m", "ui.tools.fetch_models", str(TARGET)], cwd=ROOT, check=True)
    if "--keep-download" not in sys.argv:
        shutil.rmtree(DL, ignore_errors=True)
    print("\nDone. Start the demo with ui\\run_demo.bat (Windows) or: python -m ui.app")


if __name__ == "__main__":
    main()
