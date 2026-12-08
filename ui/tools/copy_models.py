r"""Copy (never move) the ONNX models of the three operating points into a self-contained models/ folder.

    .venv\Scripts\python -m ui.tools.copy_models                      # -> ui/models/
    .venv\Scripts\python -m ui.tools.copy_models submission\ui\models  # -> any target folder
    .venv\Scripts\python -m ui.tools.copy_models --list               # only show what would be copied and how big it is

Copied per category:  cache/onnx/v2/<category>/accurate, cache/onnx/v3/<category>/balanced, cache/onnx/v2/<category>/fast-256
(each folder holds model.onnx and meta.json). The app looks in ui/models/ first and in cache/onnx/ second.
"""
import json
import shutil
import sys
from pathlib import Path

from .. import config as C

cats = json.loads((C.DATA_DIR / "meta.json").read_text(encoding="utf-8"))["categories"]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
target = Path(args[0]).resolve() if args else C.UI_DIR / "models"
total = 0
for c in cats:
    for op, root in C.CACHE_ONNX.items():
        src = root / c / op
        if not (src / "model.onnx").exists():
            print(f"MISSING {src}")
            continue
        size = sum(f.stat().st_size for f in src.iterdir())
        total += size
        print(f"{size / 2**20:7.1f} MB  {src.relative_to(C.PROJECT).as_posix()}")
        if "--list" not in sys.argv:
            (target / c / op).mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                if not (target / c / op / f.name).exists() or (target / c / op / f.name).stat().st_size != f.stat().st_size:
                    shutil.copy2(f, target / c / op / f.name)
print(f"TOTAL {total / 2**20:.0f} MB in {len(cats) * len(C.CACHE_ONNX)} folders" + ("" if "--list" in sys.argv else f" -> {target}"))
