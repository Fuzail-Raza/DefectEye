"""ONNX inference for the demo. Same steps as the notebook (defecteye_utils_v3.onnx_score / run_inference):

    centre crop to a square -> bicubic resize to 256 -> /255 -> ONNX graph (normalisation, WideResNet50-2, patch
    embedding, nearest-neighbour distance to the memory bank) -> bilinear upsample -> Gaussian blur (sigma from meta.json)
    -> image score = maximum of the map -> compare with the threshold of the chosen mode.

No PyTorch is needed here. PyTorch is used only by TypeClassifier, and only if it is installed.
"""
import base64
import io
import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config as C

Image.MAX_IMAGE_PIXELS = C.MAX_PIXELS


class BadImage(ValueError):
    """Raised for anything that is not a usable image; the API turns it into a friendly 400 answer."""


def open_image(data):
    """Bytes -> RGB PIL image, with EXIF rotation applied. Raises BadImage."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Image.DecompressionBombError:
        raise BadImage("The image is too large (more than 60 megapixels).")
    except Exception:
        raise BadImage("This file could not be read as an image. Use PNG, JPEG, BMP or TIFF.")
    if im.width * im.height > C.MAX_PIXELS:
        raise BadImage("The image is too large (more than 60 megapixels).")
    if min(im.size) < 32:
        raise BadImage("The image is too small (shorter side under 32 pixels).")
    return ImageOps.exif_transpose(im).convert("RGB")


def square(im, size):
    """Centre crop to a square and bicubic resize: identical to load_square() of the notebook."""
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.BICUBIC))


def light_stats(img):
    g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(g.mean()), float(g.std())


def png_b64(arr):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA if arr.shape[-1] == 4 else cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def heat_rgb(amap, thr):
    """Colour the score map between 0.5 x and 1.5 x the Strict threshold (the scale used in the notebook figures)."""
    n = np.clip((amap - 0.5 * thr) / max(thr, 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def contours(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).tolist() for c in cs if len(c) >= 3]


class Engine:
    """Loads ONNX sessions lazily and keeps only the ones asked for (one model can be 240 MB)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sessions = {}                 # (model_key, op) -> (session, meta, load_seconds)
        self.info_cache = {}
        self.meta = json.loads((C.DATA_DIR / "meta.json").read_text(encoding="utf-8")) if (C.DATA_DIR / "meta.json").exists() else {}

    # ---- which models exist
    def own_materials(self):
        return sorted(d.name for d in C.OWN_DIR.iterdir() if (d / "model.onnx").exists() and (d / "meta.json").exists()) if C.OWN_DIR.is_dir() else []

    def info(self, key, op):
        """Folder, thresholds, lighting statistics and good-score list of a model. key = category or 'own:<material>'."""
        if (key, op) in self.info_cache:
            return self.info_cache[(key, op)]
        if key.startswith("own:"):
            d = C.OWN_DIR / key[4:]
            if not (d / "model.onnx").exists():
                raise BadImage(f"No own-material model named '{key[4:]}' was found.")
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            out = dict(dir=d, strict=m["image_threshold"], sensitive=m["sensitive_threshold"], lighting=m["lighting"], good_scores=m["good_scores"],
                       sigma=m["sigma"], size=m["img_size"], own=True)
        else:
            d = C.model_dir(key, op)
            if d is None:
                raise BadImage(f"The ONNX model for {key} / {C.OPS.get(op, op)} was not found in ui/models or cache/onnx. Run ui\\fetch_models.bat once.")
            m, t = json.loads((d / "meta.json").read_text(encoding="utf-8")), self.meta["thresholds"][op][key]
            assert abs(m["image_threshold"] - t["strict"]) < 1e-6, "threshold in meta.json differs from results_v3"
            out = dict(dir=d, strict=t["strict"], sensitive=t["sensitive"], lighting=self.meta["lighting"][key], good_scores=self.meta["good_scores"][op][key],
                       sigma=m["sigma"], size=m["img_size"], own=False)
        self.info_cache[(key, op)] = out
        return out

    def session(self, key, op, keep=None):
        """ONNX Runtime session on the CPU with the benchmark thread setting. `keep`: the keys allowed to stay loaded."""
        import onnxruntime as ort
        with self.lock:
            for k in [k for k in self.sessions if k not in (keep or {(key, op)})]:
                del self.sessions[k]                       # free the memory bank of models that are no longer shown
            if (key, op) not in self.sessions:
                t = time.perf_counter()
                so = ort.SessionOptions()
                so.intra_op_num_threads, so.inter_op_num_threads = C.CPU_THREADS, 1
                sess = ort.InferenceSession(str(self.info(key, op)["dir"] / "model.onnx"), so, providers=["CPUExecutionProvider"])
                self.sessions[(key, op)] = (sess, time.perf_counter() - t)
                return sess, self.sessions[(key, op)][1], True
            return self.sessions[(key, op)][0], self.sessions[(key, op)][1], False

    # ---- scoring
    def score(self, img, key, op, keep=None):
        """img: RGB uint8, already S x S. Returns the smoothed score map, the image score and the timings."""
        info = self.info(key, op)
        sess, load_s, cold = self.session(key, op, keep)
        t = time.perf_counter()
        x = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        patch = sess.run(None, {"image": x})[0][0, 0]
        amap = cv2.resize(patch, (info["size"], info["size"]), interpolation=cv2.INTER_LINEAR)
        k = 2 * int(math.ceil(4 * info["sigma"])) + 1
        amap = cv2.GaussianBlur(amap, (k, k), info["sigma"], borderType=cv2.BORDER_REFLECT)
        ms = (time.perf_counter() - t) * 1000
        return amap, float(amap.max()), dict(inference_ms=ms, cold_start=cold, model_load_s=load_s if cold else 0.0)

    def analyse(self, im, key, op, mode, keep=None, want_images=True):
        """Full answer for one PIL image."""
        info = self.info(key, op)
        img = square(im, info["size"])
        amap, score, timing = self.score(img, key, op, keep)
        verdicts = {m: bool(score > info[k]) for m, k in C.MODES.items()}
        thr = info[C.MODES[mode]]
        flagged = verdicts[mode]
        # the outline uses the Strict threshold, as in the notebook; if only the Sensitive mode flags the image, its own threshold is used
        outline_thr = info["strict"] if score > info["strict"] else thr
        region = (amap >= outline_thr) if flagged else np.zeros_like(amap, bool)
        b, c = light_stats(img)
        L = info["lighting"]
        zb, zc = (b - L["b_mean"]) / max(L["b_std"], 1.0), (c - L["c_mean"]) / max(L["c_std"], 1.0)
        out = dict(model=key, op=op, op_name=C.OPS.get(op, op), mode=mode, verdict="DEFECT" if flagged else "GOOD", score=score, threshold=thr,
                   thresholds=dict(Strict=info["strict"], Sensitive=info["sensitive"]), verdicts={m: "DEFECT" if v else "GOOD" for m, v in verdicts.items()},
                   outline_threshold=outline_thr if flagged else None, outline=contours(region), region_share=float(region.mean()),
                   timing=timing, fps=1000.0 / timing["inference_ms"], size=info["size"], own=info["own"],
                   lighting=dict(brightness=b, contrast=c, z_brightness=zb, z_contrast=zc, train_brightness=L["b_mean"], train_brightness_std=L["b_std"],
                                 train_contrast=L["c_mean"], train_contrast_std=L["c_std"], warning=bool(abs(zb) > 3 or abs(zc) > 3)))
        if want_images:
            out["image"], out["heatmap"] = png_b64(img), png_b64(heat_rgb(amap, info["strict"]))
        return out, amap, region


class TypeClassifier:
    """Fine-tuned ResNet18 that names the defect type. Needs PyTorch + torchvision; the demo works without them."""
    CROP = 224

    def __init__(self):
        self.models, self.error = {}, None
        try:
            import torch, torchvision          # noqa: F401
            self.available = True
        except Exception:
            self.available, self.error = False, "type classifier needs PyTorch, not installed"

    def status(self, key, op):
        """None if a prediction is possible, otherwise the honest reason why not."""
        if key.startswith("own:"):
            return "no type classifier for own material (the MVTec classifiers never saw this material)"
        if op == "balanced":
            return "type classifier not trained for this operating point"
        if not (C.DATA_DIR / "type" / f"{key}.pt").exists():
            return "type classifier weights not found in ui/data/type (run ui\\fetch_models.bat)"
        return None if self.available else self.error

    def _model(self, key):
        import torch, torchvision
        if key not in self.models:
            ck = torch.load(C.DATA_DIR / "type" / f"{key}.pt", map_location="cpu", weights_only=True)
            classes = json.loads((C.DATA_DIR / "type" / f"{key}.json").read_text(encoding="utf-8"))["classes"]
            m = torchvision.models.resnet18(weights=None)
            m.fc = torch.nn.Linear(m.fc.in_features, len(classes))
            m.load_state_dict(ck)
            self.models = {key: (m.eval(), classes)}        # keep one classifier in memory
        return self.models[key]

    def predict(self, im, amap, region, key):
        """Crop around the connected region that holds the peak (same rule as the notebook), classify, return probabilities."""
        import torch
        model, classes = self._model(key)
        mask = region if region.any() else amap >= 0.9 * amap.max()
        n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)     # 4-connectivity, like scipy.ndimage.label
        if n > 2:
            mask = lab == lab[np.unravel_index(int(amap.argmax()), amap.shape)]
        S = mask.shape[0]
        ys, xs = np.where(mask)
        side = float(np.clip(max(np.ptp(ys), np.ptp(xs)) + 1, 0, S) * 1.5)             # 25 % margin on each side
        side = float(np.clip(side, 0.15 * S, S))
        top = float(np.clip((ys.min() + ys.max() + 1) / 2 - side / 2, 0, S - side)) / S
        left = float(np.clip((xs.min() + xs.max() + 1) / 2 - side / 2, 0, S - side)) / S
        w, h = im.size
        W = min(w, h)
        sq = im.crop(((w - W) // 2, (h - W) // 2, (w - W) // 2 + W, (h - W) // 2 + W))
        box = [int(round(v * W)) for v in (left, top, left + side / S, top + side / S)]
        crop = np.asarray(sq.crop(box).resize((self.CROP, self.CROP), Image.BICUBIC))
        x = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].float() / 255
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        t = time.perf_counter()
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].numpy()
        order = np.argsort(-p)
        return dict(classes=[classes[i] for i in order], probs=[float(p[i]) for i in order], ms=(time.perf_counter() - t) * 1000,
                    crop=png_b64(crop), box=[left, top, side / S])


def disable_power_throttling():
    """Opt this process out of Windows efficiency mode, as the notebook does, so CPU timings are comparable."""
    import platform
    if platform.system() != "Windows":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = State(1, 0x1, 0)
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
