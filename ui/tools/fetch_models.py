r"""Fetch the demo models into this ui folder (copies; nothing is moved or deleted).

    ui\fetch_models.bat                                         (double-click)
    python -m ui.tools.fetch_models                             (search the sources below)
    python -m ui.tools.fetch_models <folder>                    (use this submission_demo_models folder)
    python -m ui.tools.fetch_models --dry-run                   (only show the source and what is missing)

What the demo needs and where it goes:
    ONNX models   <source>/models/<category>/<accurate|balanced|fast-256>/   ->  ui/models/<category>/<op>/        (~1.9 GB)
    type weights  <source>/type/<category>.pt                                ->  ui/data/type/<category>.pt         (~214 MB)
Sources, first one found wins:
    1. a folder given on the command line
    2. submission_demo_models next to the folder that holds ui (or one level higher)
    3. the project itself: cache/onnx/v2 + cache/onnx/v3 (ONNX) and ui/data/type of the project (type weights)
"""
import json
import shutil
import sys
from pathlib import Path

from .. import config as C

OPS_SRC = {"accurate": "v2", "fast-256": "v2", "balanced": "v3"}


def sources(arg):
    """Candidate (kind, path) pairs in the order of the docstring."""
    out = [("split", Path(arg).resolve())] if arg else []
    for base in (C.UI_DIR.parent, C.UI_DIR.parent.parent):
        out.append(("split", base / "submission_demo_models"))
    for base in (C.UI_DIR.parent, C.UI_DIR.parent.parent):
        out.append(("project", base))
    return out


def plan(cats, arg):
    """For every needed file: (source file, target file), from the first source that has it."""
    todo, missing = [], []
    for c in cats:
        for op, ver in OPS_SRC.items():
            for name in ("model.onnx", "meta.json"):
                tgt = C.UI_DIR / "models" / c / op / name
                src = next((p for kind, base in sources(arg) for p in [base / "models" / c / op / name if kind == "split" else base / "cache" / "onnx" / ver / c / op / name]
                            if p.is_file() and p.resolve() != tgt.resolve()), None)
                (todo.append((src, tgt)) if src else missing.append(tgt)) if not (tgt.is_file() and (src is None or src.stat().st_size == tgt.stat().st_size)) else None
        tgt = C.DATA_DIR / "type" / f"{c}.pt"
        src = next((p for kind, base in sources(arg) for p in [base / "type" / f"{c}.pt" if kind == "split" else base / "ui" / "data" / "type" / f"{c}.pt"]
                    if p.is_file() and p.resolve() != tgt.resolve()), None)
        if not tgt.is_file():
            (todo.append((src, tgt)) if src else missing.append(tgt))
    return todo, missing


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cats = json.loads((C.DATA_DIR / "meta.json").read_text(encoding="utf-8"))["categories"]
    todo, missing = plan(cats, args[0] if args else None)
    mb = sum(s.stat().st_size for s, _ in todo) / 2**20
    roots = sorted({str(s.parents[3] if s.suffix in (".onnx", ".json") and "models" in s.parts else s.parent) for s, _ in todo})
    print(f"to copy: {len(todo)} files, {mb:.0f} MB" + (f" from {roots[:2]}" if todo else "") + f" | still missing afterwards: {len(missing)}")
    if "--dry-run" in sys.argv:
        return
    for i, (s, t) in enumerate(todo, 1):
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, t)
        if s.suffix in (".onnx", ".pt"):
            print(f"  [{i}/{len(todo)}] {t.relative_to(C.UI_DIR).as_posix()}  ({s.stat().st_size / 2**20:.0f} MB)", flush=True)
    for t in missing:
        print("  NOT FOUND:", t.relative_to(C.UI_DIR).as_posix())
    print("done. Start the demo with ui\\run_demo.bat" if not missing else
          "Some files were not found. Put the folder submission_demo_models next to this folder, or give its path: python -m ui.tools.fetch_models <folder>")


if __name__ == "__main__":
    main()
