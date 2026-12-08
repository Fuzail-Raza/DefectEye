r"""DefectEye live demo: local web server.

    .venv\Scripts\python -m ui.app                 # starts http://127.0.0.1:8000 and opens the browser
    .venv\Scripts\python -m ui.app --no-browser    # server only
    .venv\Scripts\python -m ui.app --port 8001

Everything is served from this folder; no internet is used. Numbers come from ui/data (built from results_v3) or from live inference.
"""
import base64
import functools
import io
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

T_IMPORT = time.time()
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import config as C
from .inference import BadImage, Engine, TypeClassifier, disable_power_throttling, open_image

THROTTLE_OFF = disable_power_throttling()
ENGINE, TYPES = Engine(), TypeClassifier()
DE_OPS = C.OPS
RUN_LOCK = threading.Lock()                 # one inference at a time, so the measured latency is not shared between requests
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
app = FastAPI(title="DefectEye live demo", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")
for sub in ("samples", "failures", "howto"):
    (C.DATA_DIR / sub).mkdir(parents=True, exist_ok=True)
    app.mount(f"/data/{sub}", StaticFiles(directory=C.DATA_DIR / sub), name=sub)


def err(msg, code=400):
    return JSONResponse(dict(error=msg), status_code=code)


@app.exception_handler(Exception)
async def any_error(request: Request, exc: Exception):      # never show a stack trace to the audience
    return err(f"Unexpected problem: {type(exc).__name__}: {exc}", 500)


def dataset_ok():
    return C.DATASET_ROOT.is_dir() and all((C.DATASET_ROOT / c / "test").is_dir() for c in ENGINE.meta.get("categories", []))


def json_file(name):
    f = C.DATA_DIR / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


@functools.lru_cache(maxsize=1)
def bundled():
    return json_file("samples/index.json") or []


@functools.lru_cache(maxsize=1)
def stored_scores():
    return json_file("stored_scores.json") or {}


# ------------------------------------------------------------------------------------------------ pages and meta
@app.get("/")
def index():
    return FileResponse(C.STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/meta")
def meta():
    m = ENGINE.meta
    if not m:
        return err("ui/data/meta.json is missing. Run:  python -m ui.data_build", 500)
    models = {c: {op: C.model_dir(c, op) is not None for op in C.OPS} for c in m["categories"]}
    own = {}
    for name in ENGINE.own_materials():
        om = json.loads((C.OWN_DIR / name / "meta.json").read_text(encoding="utf-8"))
        own[name] = {k: om[k] for k in ("image_threshold", "sensitive_threshold", "n_good", "coreset_ratio", "built", "lighting", "good_scores") if k in om}
    return dict(meta=m, models=models, op_names=C.OPS, own=own, dataset=dataset_ok(), bundled_samples=len(bundled()),
                type_classifier=dict(available=TYPES.available, message=TYPES.error),
                runtime=dict(threads=C.CPU_THREADS, provider="ONNX Runtime CPU", power_throttling_off=THROTTLE_OFF,
                             cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), max_upload_mb=C.MAX_UPLOAD_MB))


@app.get("/api/dashboard")
def dashboard():
    f = C.DATA_DIR / "dashboard.json"
    return FileResponse(f, media_type="application/json") if f.exists() else err("dashboard.json is missing. Run:  python -m ui.data_build", 500)


@app.get("/api/failures")
def failures():
    return dict(items=json_file("failures/index.json") or [], fallback_figures=sorted(p.name for p in (C.STATIC_DIR / "figs").glob("failures_*.png")))


@app.get("/api/howto")
def howto():
    return json_file("howto/info.json") or {}


@app.get("/api/demo_script")
def demo_script():
    f = C.UI_DIR / "DEMO_SCRIPT.md"
    return dict(markdown=f.read_text(encoding="utf-8") if f.exists() else "DEMO_SCRIPT.md has not been generated yet.")


@app.get("/api/health")
def health():
    import psutil
    p = psutil.Process()
    return dict(ok=True, uptime_s=time.time() - T_IMPORT, rss_mb=p.memory_info().rss / 2**20, loaded=[f"{k}/{o}" for k, o in ENGINE.sessions])


# ------------------------------------------------------------------------------------------------ samples
SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def sample_path(sid):
    """'ds:<category>/<type>/<file>' (dataset) or 'b:<id>' (bundled copy) -> (path, info). Raises BadImage."""
    if sid.startswith("b:"):
        hit = next((s for s in bundled() if s["id"] == sid[2:]), None)
        if hit is None:
            raise BadImage("Unknown bundled sample.")
        return C.DATA_DIR / "samples" / "img" / f"{hit['id']}.png", dict(hit, source="bundled copy (512 px)")
    parts = sid[3:].split("/") if sid.startswith("ds:") else []
    if len(parts) != 3 or not all(SAFE.match(p) for p in parts) or parts[0] not in ENGINE.meta["categories"]:
        raise BadImage("Unknown sample id.")
    p = C.DATASET_ROOT / parts[0] / "test" / parts[1] / parts[2]
    if not p.is_file() or p.suffix.lower() not in IMG_EXT:
        raise BadImage("This sample is not in the dataset folder.")
    return p, dict(id=sid, category=parts[0], defect_type=parts[1], label=int(parts[1] != "good"), file=parts[2], source="MVTec AD test folder", gt=mask_polys(p, parts[1]))


def mask_polys(path, dtype, size=256):
    """Outline of the ground-truth mask of a dataset image (shown to the audience only; the model never sees it)."""
    import cv2, numpy as np
    m = path.parents[2] / "ground_truth" / dtype / f"{path.stem}_mask.png"
    if not m.is_file():
        return []
    with Image.open(m) as im:
        w, h = im.size; s = min(w, h)
        a = np.asarray(im.convert("L").crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.NEAREST)) > 0
    cs, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).tolist() for c in cs if len(c) >= 3]


@app.get("/api/samples")
def samples(category: str):
    if category not in ENGINE.meta.get("categories", []):
        return err("Unknown category.")
    if dataset_ok():
        items = []
        for d in sorted(p for p in (C.DATASET_ROOT / category / "test").iterdir() if p.is_dir()):
            items += [dict(id=f"ds:{category}/{d.name}/{p.name}", defect_type=d.name, label=int(d.name != "good"), file=p.name, thumb=f"/api/thumb?id=ds:{category}/{d.name}/{p.name}")
                      for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXT]
        return dict(source="dataset", note="All test images of the MVTec AD folder. The models never trained on them.", items=items)
    items = [dict(id="b:" + s["id"], defect_type=s["defect_type"], label=s["label"], file=s["file"], thumb=f"/data/samples/thumb/{s['id']}.jpg")
             for s in bundled() if s["category"] == category]
    if not items:
        return dict(source="none", note="No dataset folder and no bundled samples were found. Use upload instead.", items=[])
    return dict(source="bundled", note="Dataset folder not found: showing the small bundled sample set (resized copies of MVTec AD test images).", items=items)


@functools.lru_cache(maxsize=1024)
def _thumb(sid):
    p, _ = sample_path(sid)
    with Image.open(p) as im:
        im = im.convert("RGB").resize((160, 160), Image.BILINEAR)
        buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


@app.get("/api/thumb")
def thumb(id: str):
    try:
        return Response(_thumb(id), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
    except BadImage as e:
        return err(str(e), 404)


# ------------------------------------------------------------------------------------------------ inference
async def read_input(file, sample_id):
    """Returns (PIL image, ground-truth info or None, decode ms)."""
    t = time.perf_counter()
    if sample_id:
        p, info = sample_path(sample_id)
        data = p.read_bytes()
    elif file is not None:
        data = await file.read(C.MAX_UPLOAD_MB * 2**20 + 1)
        if len(data) > C.MAX_UPLOAD_MB * 2**20:
            raise BadImage(f"The file is larger than {C.MAX_UPLOAD_MB} MB.")
        if not data:
            raise BadImage("The upload is empty.")
        info = None
    else:
        raise BadImage("No image was sent.")
    return open_image(data), info, (time.perf_counter() - t) * 1000


def check_args(model, op, mode):
    if not (model in ENGINE.meta["categories"] or (model.startswith("own:") and model[4:] in ENGINE.own_materials())):
        raise BadImage("Unknown material / category.")
    if op not in C.OPS or mode not in C.MODES:
        raise BadImage("Unknown operating point or threshold mode.")


def ground_truth(info, res, model, op):
    """What the audience may know about a gallery image, and whether the system was right."""
    if info is None:
        return None
    is_def, flagged = bool(info["label"]), res["verdict"] == "DEFECT"
    outcome = ("correct: defect found" if flagged else "MISSED DEFECT") if is_def else ("FALSE ALARM" if flagged else "correct: good passed")
    gt = dict(label="defective" if is_def else "good", defect_type=info["defect_type"], file=info["file"], source=info["source"], correct=is_def == flagged, outcome=outcome,
              mask=info.get("gt", []), same_category=info["category"] == model)
    if info["id"].startswith("ds:") and info["category"] == model:
        gt["notebook_score"] = stored_scores().get(op, {}).get(model, {}).get(f"{info['defect_type']}/{info['file']}")
    return gt


@functools.lru_cache(maxsize=1)
def stored_oof():
    return json_file("type_oof.json") or {}


def oof_for(info, model, op):
    """Out-of-fold probabilities stored by the notebook for this exact gallery image, or None."""
    if info is None or not info["label"] or info["category"] != model or op not in ("accurate", "fast-256"):
        return None
    table = stored_oof().get(op, {}).get(model, {})
    probs = table.get(f"{info['defect_type']}/{info['file']}")
    return None if probs is None else (table["_classes"], probs)


def type_part(im, amap, region, res, model, op, info=None):
    if res["verdict"] != "DEFECT" and TYPES.status(model, op) is None:
        return dict(available=True, skipped=True, message="no defect flagged, so no type is predicted")
    stored = oof_for(info, model, op) if res["verdict"] == "DEFECT" else None
    if stored:                                  # gallery defect image: the honest prediction of a model that never saw it
        import numpy as np
        classes, p = stored
        order = np.argsort(p)[::-1]
        acc = stored_oof()[op]["_mean_accuracy"]
        return dict(available=True, source="oof", classes=[classes[i] for i in order], probs=[p[i] for i in order], ms=0.0, crop=None, cv_accuracy=acc,
                    label="out-of-fold prediction (stored by the notebook; that model did not train on this image)",
                    note=f"5-fold cross-validation on the notebook's predicted crop of this image. Mean out-of-fold accuracy of {DE_OPS.get(op, op)}: {acc:.3f}.")
    reason = TYPES.status(model, op)
    if reason:
        return dict(available=False, message=reason)
    if res["verdict"] != "DEFECT":
        return dict(available=True, skipped=True, message="no defect flagged, so no type is predicted")
    out = TYPES.predict(im, amap, region, model)
    acc = ENGINE.meta["type_accuracy"].get("ResNet18 fine-tuned")
    out.update(available=True, source="all-data", cv_accuracy=acc, label="all-data model (fine-tuned on every labelled defect crop of this category)",
               note="This model was fine-tuned on ALL labelled defect crops of this category (Accurate outline). For an upload or camera picture that is fine; "
                    "the honest accuracy is the cross-validated one." + (" For Fast, the same classifier is applied to the Fast outline." if op != "accurate" else ""))
    return out


@app.post("/api/infer")
async def infer(model: str = Form(...), op: str = Form("accurate"), mode: str = Form("Strict"), sample_id: str = Form(""), file: UploadFile | None = File(None)):
    t0 = time.perf_counter()
    try:
        check_args(model, op, mode)
        im, info, decode_ms = await read_input(file, sample_id)
        with RUN_LOCK:
            res, amap, region = ENGINE.analyse(im, model, op, mode)
            res["type"] = type_part(im, amap, region, res, model, op, info)
    except BadImage as e:
        return err(str(e))
    res["ground_truth"] = ground_truth(info, res, model, op)
    res["original_size"] = list(im.size)
    res["timing"].update(decode_ms=decode_ms, server_total_ms=(time.perf_counter() - t0) * 1000)
    return res


@app.post("/api/compare")
async def compare(model: str = Form(...), sample_id: str = Form(""), file: UploadFile | None = File(None)):
    try:
        check_args(model, "accurate", "Strict")
        if model.startswith("own:"):
            raise BadImage("Compare needs the three MVTec operating points; an own-material model has one.")
        im, info, decode_ms = await read_input(file, sample_id)
        keep, out = {(model, o) for o in C.OPS}, {}
        with RUN_LOCK:
            for o in C.OPS:
                if C.model_dir(model, o) is None:
                    out[o] = dict(error="model file not found")
                    continue
                res, _, _ = ENGINE.analyse(im, model, o, "Strict", keep=keep)
                if res["timing"]["cold_start"]:                   # time a warm call too, so the three latencies are comparable
                    res["timing"]["cold_inference_ms"] = res["timing"]["inference_ms"]
                    warm, _, _ = ENGINE.analyse(im, model, o, "Strict", keep=keep, want_images=False)
                    res["timing"]["inference_ms"], res["fps"] = warm["timing"]["inference_ms"], warm["fps"]
                res["ground_truth"] = ground_truth(info, res, model, o)
                out[o] = res
            ENGINE.session(model, "accurate", keep={(model, "accurate")})         # release the other two memory banks
    except BadImage as e:
        return err(str(e))
    return dict(results=out, decode_ms=decode_ms, target_fps=5)


@app.post("/api/export")
async def export(request: Request):
    body = await request.json()
    m = re.match(r"^data:image/png;base64,(.+)$", body.get("png", ""), re.S)
    if not m:
        return err("No PNG was sent.")
    raw = base64.b64decode(m.group(1))
    if len(raw) > 30 * 2**20:
        return err("The picture is too large to save.")
    C.EXPORT_DIR.mkdir(exist_ok=True)
    name = "defecteye_" + time.strftime("%Y%m%d_%H%M%S") + "_" + re.sub(r"[^A-Za-z0-9_-]", "", str(body.get("tag", "result")))[:40] + ".png"
    (C.EXPORT_DIR / name).write_bytes(raw)
    return dict(saved=str(Path("ui") / "exports" / name))


def main():
    import uvicorn
    args = sys.argv[1:]
    port = int(args[args.index("--port") + 1]) if "--port" in args else C.PORT
    url = f"http://{C.HOST}:{port}"
    print(f"DefectEye demo: {url}   (ONNX Runtime CPU, {C.CPU_THREADS} threads; power throttling off: {THROTTLE_OFF}; "
          f"dataset found: {dataset_ok()}; type classifier: {'PyTorch ok' if TYPES.available else TYPES.error})")
    if "--no-browser" not in args:
        threading.Timer(1.2, lambda: __import__("webbrowser").open(url)).start()
    uvicorn.run(app, host=C.HOST, port=port, log_level="warning")


if __name__ == "__main__":
    main()
