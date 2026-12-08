"""Infrastructure for DefectEye_Pipeline_Final.ipynb (v3; a copy of the v2 module plus `reuse`).

Nothing in this file is part of the algorithms. The algorithms (PatchCore, thresholds, autoencoder,
classifiers, metrics) are written out in the notebook itself. This module only holds the plumbing:

    Cache                 keep expensive results on disk, keyed by a hash of the configuration
    StageTimer            measure how long each notebook stage takes
    disable_power_throttling   stop Windows from running the kernel on slow efficiency cores
    export_onnx / onnx_session / onnx_score / run_inference / bench_onnx   ONNX plumbing
    plot_style / savefig / show_table   consistent figures and tables
    reuse                 copy unchanged cached results of an earlier run into the new cache (the old cache is only read)
"""
import hashlib
import json
import math
import platform
import time
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image


# ------------------------------------------------------------------------------------- caching
def config_hash(cfg):
    """Short stable hash of a configuration dict; a change of any value gives a new cache folder."""
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]


class Cache:
    """cache(name, fn): return fn() and keep it in <folder>/<name>.joblib, or load it if it is already there."""

    def __init__(self, folder, force=False):
        self.folder, self.force = Path(folder), force
        self.folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, name, fn):
        path = self.folder / f"{name}.joblib"
        if path.exists() and not self.force:
            return joblib.load(path)
        t = time.time()
        out = fn()
        if isinstance(out, dict):
            out["_compute_seconds"] = time.time() - t
        joblib.dump(out, path, compress=0)
        return out


class StageTimer:
    """with timer("S2 PatchCore"): ...  Logs the longest time ever seen per stage (= time without cache)."""

    def __init__(self, log_file):
        self.log_file, self.this_run = Path(log_file), {}

    def __call__(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t = time.time()

            def __exit__(self, *exc):
                timer.this_run[name] = timer.this_run.get(name, 0) + time.time() - self.t
                log = json.loads(timer.log_file.read_text()) if timer.log_file.exists() else {}
                log[name] = max(log.get(name, 0), timer.this_run[name])
                timer.log_file.write_text(json.dumps(log, indent=1))

        return _Ctx()

    def table(self):
        log = json.loads(self.log_file.read_text()) if self.log_file.exists() else {}
        return [dict(stage=k, minutes_without_cache=v / 60, seconds_this_run=self.this_run.get(k, 0.0)) for k, v in log.items()]


# ------------------------------------------------------------------------------------- Windows
def disable_power_throttling():
    """Opt THIS process out of Windows 11 efficiency mode (EcoQoS). No system setting is changed.
    Without it a windowless Jupyter kernel runs on efficiency cores and CPU timings are about 4x slower."""
    if platform.system() != "Windows":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = State(1, 0x1, 0)          # control EXECUTION_SPEED, state 0 = never throttle
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))


# ------------------------------------------------------------------------------------- ONNX
def export_onnx(module, img_size, out_dir, meta):
    """Write model.onnx (input 'image' 1x3xSxS in [0,1], output 'patch_scores') and meta.json. Returns the file size in MB."""
    import torch
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module.eval(), torch.zeros(1, 3, img_size, img_size), str(out_dir / "model.onnx"),
                          input_names=["image"], output_names=["patch_scores"], opset_version=17, dynamo=False)
    (out_dir / "meta.json").write_text(json.dumps(dict(meta, img_size=img_size), indent=1, default=str))
    return (out_dir / "model.onnx").stat().st_size / 2**20


_SESSIONS = {}


def onnx_session(model_dir, threads=2):
    """(session, meta) for a model folder; threads=0 lets ONNX Runtime use all cores."""
    import onnxruntime as ort
    key = (str(Path(model_dir).resolve()), threads)
    if key not in _SESSIONS:
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        sess = ort.InferenceSession(str(Path(model_dir) / "model.onnx"), so, providers=["CPUExecutionProvider"])
        _SESSIONS[key] = (sess, json.loads((Path(model_dir) / "meta.json").read_text()))
    return _SESSIONS[key]


def close_sessions():
    _SESSIONS.clear()


def onnx_score(img_uint8, sess, meta):
    """Score map (S x S) and image score of one RGB uint8 image: ONNX graph, then upsampling and smoothing in OpenCV."""
    x = np.ascontiguousarray(img_uint8.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    patch = sess.run(None, {"image": x})[0][0, 0]
    size, sigma = meta["img_size"], meta["sigma"]
    amap = cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)
    k = 2 * int(math.ceil(4 * sigma)) + 1
    amap = cv2.GaussianBlur(amap, (k, k), sigma, borderType=cv2.BORDER_REFLECT)
    return amap, float(amap.max())


def load_square(path, size):
    """RGB uint8 (size, size, 3): centre crop to a square, bicubic resize (same as the notebook)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        return np.asarray(im.resize((size, size), Image.BICUBIC))


def run_inference(image, model_dir, threads=2):
    """Inspect one image (path or RGB array) with an exported model. No PyTorch needed."""
    sess, meta = onnx_session(model_dir, threads)
    img = load_square(image, meta["img_size"]) if isinstance(image, (str, Path)) else image
    t = time.perf_counter()
    amap, score = onnx_score(img, sess, meta)
    ms = (time.perf_counter() - t) * 1000
    flagged = score > meta["image_threshold"]
    region = (amap >= meta["image_threshold"]) & flagged         # the outline uses the image threshold
    return dict(verdict="DEFECT" if flagged else "GOOD", score=score, image_threshold=meta["image_threshold"],
                heatmap=amap, region=region, ms=ms, image=img)


def bench_onnx(model_dir, images, n, threads, warmup=2):
    """Milliseconds per image for the last n of n + warmup single-image calls."""
    sess, meta = onnx_session(model_dir, threads)
    ts = []
    for i in range(n + warmup):
        t = time.perf_counter()
        onnx_score(images[i % len(images)], sess, meta)
        ts.append((time.perf_counter() - t) * 1000)
    close_sessions()                       # the memory bank lives inside the session: free it
    return np.array(ts[warmup:])


# ------------------------------------------------------------------------------------- figures and tables
def plot_style(dpi=110):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 80, "savefig.dpi": dpi, "font.size": 9, "axes.grid": False,
                         "axes.spines.top": False, "axes.spines.right": False})


def savefig(fig, path, show=True):
    """Save a figure as PNG (white background) and optionally show it in the notebook."""
    import matplotlib.pyplot as plt
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def show_table(df, caption=None, precision=3):
    """Display a DataFrame with fixed decimals and an optional caption."""
    from IPython.display import display
    st = df.style.format(precision=precision, na_rep="-")
    display(st.set_caption(caption) if caption else st)


# ------------------------------------------------------------------------------------- reuse of v1 results
def reuse_v1(v1_cache, v2_cache, patterns):
    """Copy cached v1 results into the v2 cache when they are not there yet. The v1 folder is only read.
    Which items may be reused, and why their inputs are unchanged, is listed in PROGRESS.md."""
    import shutil
    copied = 0
    for pattern in patterns:
        for f in sorted(Path(v1_cache).glob(pattern)):
            target = Path(v2_cache) / f.name
            if not target.exists():
                shutil.copy2(f, target)
                copied += 1
    return copied


def reuse(old_cache, new_cache, patterns):
    """Copy cached results of an earlier run into the new cache when they are not there yet. The old folder is only read.
    `patterns` are file-name patterns without extension. Which items may be reused, and why, is listed in PROGRESS.md."""
    import shutil
    copied = 0
    for pattern in patterns:
        for f in sorted(Path(old_cache).glob(pattern + ".*")) + sorted(Path(old_cache).glob(pattern)):
            target = Path(new_cache) / f.name
            if f.is_file() and not target.exists():
                shutil.copy2(f, target)
                copied += 1
    return copied
