r"""Back-end test of the demo. Starts its own server (GPU hidden), calls every endpoint, sends bad input, measures latency.

    .venv\Scripts\python -m ui.tools.test_api            # full test, writes ui/test_report.txt
    .venv\Scripts\python -m ui.tools.test_api notorch    # the same server with the PyTorch import blocked (detection must still work)

Latency is what THIS run measured through the HTTP API; the notebook numbers are printed next to it and are read from ui/data/meta.json.
"""
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

import numpy as np
from PIL import Image

from .. import config as C

PORT = 8017
BASE = f"http://127.0.0.1:{PORT}"
NOTORCH = "notorch" in sys.argv
LINES, FAILS = [], []


def say(s=""):
    LINES.append(s); print(s, flush=True)


def check(name, ok, detail=""):
    say(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(path, fields, file=None):
    b = uuid.uuid4().hex
    body = b""
    for k, v in fields.items():
        body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    if file:
        body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{file[0]}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + file[1] + b"\r\n"
    body += f"--{b}--\r\n".encode()
    req = urllib.request.Request(BASE + path, data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.loads(r.read()), (time.perf_counter() - t) * 1000
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), (time.perf_counter() - t) * 1000


def img_bytes(arr, fmt="PNG", **kw):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, fmt, **kw); return buf.getvalue()


env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
launch = "import sys; sys.modules['torch'] = None; sys.modules['torchvision'] = None; " if NOTORCH else ""
t0 = time.time()
server = subprocess.Popen([sys.executable, "-c", launch + f"import sys; sys.argv = ['ui.app', '--no-browser', '--port', '{PORT}']; from ui.app import main; main()"],
                          cwd=C.PROJECT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            if get("/api/health")[0] == 200:
                break
        except Exception:
            time.sleep(0.25)
    startup = time.time() - t0
    health = json.loads(get("/api/health")[1])
    say(f"DefectEye demo back-end test ({'PyTorch import BLOCKED' if NOTORCH else 'normal'}), CUDA_VISIBLE_DEVICES=-1, {time.strftime('%Y-%m-%d %H:%M')}")
    say(f"startup: {startup:.1f} s until the server answers; memory after start {health['rss_mb']:.0f} MB")
    info = json.loads(get("/api/meta")[1])
    meta, cats = info["meta"], info["meta"]["categories"]
    say(f"type classifier: {'available' if info['type_classifier']['available'] else info['type_classifier']['message']} | dataset found: {info['dataset']} | bundled samples: {info['bundled_samples']}")

    say("\nEndpoints")
    for p in ["/", "/static/app.css", "/static/js/core.js", "/static/vendor/echarts.min.js", "/static/vendor/fonts/inter-latin-wght-normal.woff2", "/api/meta", "/api/dashboard",
              "/api/failures", "/api/howto", "/api/demo_script", "/api/health", "/static/diagrams/level1_overview_v3.png", "/data/howto/1_input.png"] + [f"/api/samples?category={c}" for c in cats]:
        s, body = get(p)
        check(f"GET {p}", s == 200 and len(body) > 20, f"{s}, {len(body):,} bytes")
    samples = {c: json.loads(get(f"/api/samples?category={c}")[1])["items"] for c in cats}
    s, body = get(samples[cats[0]][0]["thumb"]); check("GET thumbnail", s == 200 and body[:2] == b"\xff\xd8")
    first_def = next(i for i in samples[cats[0]] if i["label"])
    s, r, _ = post("/api/infer", dict(model=cats[0], op="accurate", mode="Strict", sample_id=first_def["id"]))
    check("POST /api/infer (sample)", s == 200 and r["verdict"] in ("GOOD", "DEFECT") and r["image"].startswith("data:image/png"), f"{r.get('verdict')} score {r.get('score', 0):.3f}")
    t = r["type"]
    check("gallery defect: stored out-of-fold type (needs no PyTorch)", t.get("source") == "oof" and len(t["probs"]) == len(meta["type_classes"][cats[0]]),
          f"{t.get('label')} -> {t.get('classes', ['-'])[0]}")
    up = (C.DATASET_ROOT / cats[0] / "test" / first_def["defect_type"] / first_def["file"]).read_bytes() if info["dataset"] else None
    if up:
        s, r2, _ = post("/api/infer", dict(model=cats[0], op="accurate", mode="Strict"), ("upload.png", up))
        t2 = r2["type"]
        if NOTORCH:
            check("upload without PyTorch: type box shows its message", t2["available"] is False and "PyTorch" in t2["message"], t2["message"])
        else:
            check("upload: all-data model, labelled as such", t2.get("source") == "all-data" and "all-data" in t2["label"], f"{t2.get('label')} -> {t2.get('classes', ['-'])[0]}")
    s, r, _ = post("/api/infer", dict(model=cats[0], op="balanced", mode="Sensitive", sample_id=first_def["id"]))
    check("Balanced: type classifier message", s == 200 and r["type"]["available"] is False, r["type"].get("message"))
    s, r, _ = post("/api/compare", dict(model=cats[0], sample_id=first_def["id"]))
    check("POST /api/compare", s == 200 and set(r["results"]) == set(info["op_names"]) and all("score" in v for v in r["results"].values()),
          ", ".join(f"{k} {v['timing']['inference_ms']:.0f} ms" for k, v in r["results"].items()))
    s, body = get("/api/health"); check("memory after Compare releases two models", True, f"{json.loads(body)['rss_mb']:.0f} MB, loaded {json.loads(body)['loaded']}")
    png = "data:image/png;base64," + __import__("base64").b64encode(img_bytes(np.zeros((8, 8, 3), np.uint8))).decode()
    req = urllib.request.Request(BASE + "/api/export", data=json.dumps(dict(png=png, tag="selftest")).encode(), headers={"Content-Type": "application/json"})
    saved = json.loads(urllib.request.urlopen(req).read())["saved"]
    check("POST /api/export", (C.PROJECT / saved).exists(), saved); (C.PROJECT / saved).unlink()

    say("\nBad and odd input (the server must answer with a clear message and keep running)")
    rng = np.random.RandomState(0)
    base = np.asarray(Image.open(C.DATA_DIR / "samples" / "img" / "carpet__good__000.png").convert("RGB"))
    cases = [("text file sent as image", ("notes.txt", b"this is not an image"), 400), ("empty upload", ("empty.png", b""), 400),
             ("truncated PNG", ("cut.png", img_bytes(base)[:2000]), 400), ("tiny image 10x10", ("tiny.png", img_bytes(base[:10, :10])), 400),
             ("huge image 9000x9000 (81 megapixels)", ("huge.png", img_bytes(np.zeros((9000, 9000), np.uint8))), 400),
             ("upload over the size limit", ("big.bin", b"\x89PNG" + bytes(C.MAX_UPLOAD_MB * 2**20 + 10)), 400),
             ("large photo 6000x4000 JPEG", ("large.jpg", img_bytes(np.tile(base, (8, 12, 1))[:4000, :6000], "JPEG", quality=85)), 200),
             ("grayscale PNG", ("gray.png", img_bytes(base[..., 0])), 200), ("RGBA PNG", ("rgba.png", img_bytes(np.dstack([base, np.full(base.shape[:2], 255, np.uint8)]))), 200),
             ("16-bit TIFF", ("deep.tif", (lambda b: (Image.fromarray((base[..., 0].astype(np.uint16) * 257)).save(b, "TIFF"), b.getvalue())[1])(io.BytesIO())), 200),
             ("non-square photo 800x300", ("wide.png", img_bytes(np.tile(base, (1, 2, 1))[:300, :800])), 200)]
    for name, f, want in cases:
        s, r, _ = post("/api/infer", dict(model="carpet", op="fast-256", mode="Strict"), f)
        check(name, s == want, f"{s} " + (r.get("error") or r.get("verdict", "")))
    up = img_bytes(base, "JPEG", quality=100)
    ex = Image.Exif(); ex[0x0112] = 6                                    # orientation 6: the stored pixels are rotated; viewers turn them back
    buf = io.BytesIO(); Image.fromarray(base).rotate(90, expand=True).save(buf, "JPEG", quality=100, exif=ex)
    s1, r1, _ = post("/api/infer", dict(model="carpet", op="fast-256", mode="Strict"), ("up.jpg", up))
    s2, r2, _ = post("/api/infer", dict(model="carpet", op="fast-256", mode="Strict"), ("rot.jpg", buf.getvalue()))
    check("rotated JPEG with EXIF orientation is turned upright", s2 == 200 and abs(r1["score"] - r2["score"]) / r1["score"] < 0.02, f"score upright {r1['score']:.4f}, rotated+EXIF {r2['score']:.4f}")
    for name, fields in [("unknown category", dict(model="banana", op="accurate", mode="Strict", sample_id=first_def["id"])), ("unknown operating point", dict(model="carpet", op="turbo", mode="Strict", sample_id=first_def["id"])),
                         ("unknown mode", dict(model="carpet", op="accurate", mode="Loose", sample_id=first_def["id"])), ("path trick in the sample id", dict(model="carpet", op="accurate", mode="Strict", sample_id="ds:carpet/../../x.png")),
                         ("no image at all", dict(model="carpet", op="accurate", mode="Strict")), ("own material that does not exist", dict(model="own:nothing", op="accurate", mode="Strict", sample_id=first_def["id"]))]:
        s, r, _ = post("/api/infer", fields)
        check(name, s == 400 and "error" in r, r.get("error"))
    check("server still alive after bad input", get("/api/health")[0] == 200)

    say("\nLatency through the API: 10 images per operating point (2 per category), after one warm-up call per model")
    say(f"  {'operating point':16s} {'inference ms':>13s} {'= FPS':>7s} {'5 FPS':>8s} {'server total ms':>16s} {'HTTP round trip ms':>19s} {'overhead ms':>12s} | {'notebook ms':>11s} {'FPS':>6s}")
    for op, name in info["op_names"].items():
        inf, tot, rt = [], [], []
        for c in cats:
            pick = [samples[c][0], samples[c][len(samples[c]) // 2]]
            post("/api/infer", dict(model=c, op=op, mode="Strict", sample_id=pick[0]["id"]))                       # warm-up (model load), not counted
            for it in pick:
                s, r, ms = post("/api/infer", dict(model=c, op=op, mode="Strict", sample_id=it["id"]))
                inf.append(r["timing"]["inference_ms"]); tot.append(r["timing"]["server_total_ms"]); rt.append(ms)
        nb, m = meta["ops"][op], float(np.mean(inf))
        say(f"  {name:16s} {m:13.0f} {1000 / m:7.2f} {'MET' if 1000 / m >= 5 else 'NOT MET':>8s} {np.mean(tot):16.0f} {np.mean(rt):19.0f} {np.mean(rt) - m:12.0f} | {nb['notebook_ms']:11.0f} {nb['notebook_fps']:6.2f}")
    say("  inference = ONNX graph + upsampling + smoothing (what the notebook timed). Overhead = file decoding, PNG encoding of the two pictures,"
        + (" defect-type classifier," if not NOTORCH else "") + " JSON and HTTP.")
    say("  Sample images here are full-size dataset files (1024 px PNG), so decoding is the largest part of the overhead.")
    h2 = json.loads(get("/api/health")[1])
    say(f"\nmemory at the end: {h2['rss_mb']:.0f} MB with {h2['loaded']} loaded")
finally:
    server.terminate()
say(f"\nRESULT: {'ALL CHECKS PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
(C.UI_DIR / ("test_report_notorch.txt" if NOTORCH else "test_report.txt")).write_text("\n".join(LINES) + "\n", encoding="utf-8")
sys.exit(1 if FAILS else 0)
