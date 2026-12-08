"""All paths and settings of the demo in one place. Nothing here is an absolute path.

Override without editing code: put a file ui/config.json next to this one, e.g.
    {"dataset_root": "D:/data/mvtec_anomaly_detection", "port": 8001}
or set the environment variables DEFECTEYE_DATA_ROOT / DEFECTEYE_PORT.
"""
import json
import os
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
PROJECT = UI_DIR.parent
DATA_DIR = UI_DIR / "data"              # everything the app reads at runtime except the ONNX files
STATIC_DIR = UI_DIR / "static"
EXPORT_DIR = UI_DIR / "exports"
OWN_DIR = UI_DIR / "own"                # own-material models: ui/own/<material>/model.onnx + meta.json

_cfg = json.loads((UI_DIR / "config.json").read_text(encoding="utf-8")) if (UI_DIR / "config.json").exists() else {}

# MVTec AD folder (only read). Default: next to the project folder, as on the student's laptop.
DATASET_ROOT = Path(os.environ.get("DEFECTEYE_DATA_ROOT") or _cfg.get("dataset_root")
                    or PROJECT.parent / "mvtec_anomaly_detection.tar" / "mvtec_anomaly_detection")
if not DATASET_ROOT.is_absolute():
    DATASET_ROOT = (UI_DIR / DATASET_ROOT).resolve()

HOST = _cfg.get("host", "127.0.0.1")
PORT = int(os.environ.get("DEFECTEYE_PORT") or _cfg.get("port", 8000))
CPU_THREADS = int(_cfg.get("cpu_threads", 2))          # the benchmark setting of the notebook
MAX_UPLOAD_MB = int(_cfg.get("max_upload_mb", 25))
MAX_PIXELS = 60_000_000                                 # refuse absurdly large images before decoding them fully

# operating point -> ONNX folder name, and where each one lives inside the project cache
OPS = {"accurate": "Accurate", "balanced": "Balanced", "fast-256": "Fast"}
CACHE_ONNX = {"accurate": PROJECT / "cache" / "onnx" / "v2", "fast-256": PROJECT / "cache" / "onnx" / "v2",
              "balanced": PROJECT / "cache" / "onnx" / "v3"}
MODES = {"Strict": "strict", "Sensitive": "sensitive"}


def model_dir(category, op):
    """ui/models/<category>/<op> first (self-contained copy), then the project cache. None if neither exists."""
    for d in (UI_DIR / "models" / category / op, CACHE_ONNX[op] / category / op):
        if (d / "model.onnx").exists():
            return d
    return None
