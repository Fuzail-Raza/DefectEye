r"""Build a demo model for my own material from my own good photos.

    .venv\Scripts\python -m ui.tools.build_own_model <OWN_ROOT> <material>

Reads   OWN_ROOT/<material>/train/good/*.jpg|png   (at least 10 photos; 30 to 200 are recommended). Only reads.
Writes  ui/own/<material>/model.onnx and meta.json (two thresholds, lighting statistics, good scores).

Building needs PyTorch (the project's .venv). USING the model in the demo needs only ONNX Runtime.

The steps are the ones of the notebook DefectEye_Pipeline_Final.ipynb (sections S2, S2.1, S8, S9), copied here so that no
notebook or v1-v3 file has to be changed:
  * frozen ImageNet WideResNet50-2, layers 2 + 3, 3x3 local aggregation, 1536 values per 8x8-pixel patch (the Accurate settings)
  * memory bank from 85 % of the good photos (seed 0), greedy k-center coreset; like notebook S9 the coreset share is
    50 % under 40 photos, 25 % under 100 photos, otherwise 10 %
  * thresholds from 5-fold cross-fitted scores of ALL good photos: Strict = maximum, Sensitive = 99th percentile
  * the ONNX graph holds normalisation, backbone, patch embedding and the nearest-neighbour search
No defective photo and no test photo is used.
"""
import copy
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.model_selection import KFold

from .. import config as C
from ..inference import light_stats, square

sys.path.insert(0, str(C.PROJECT))
import defecteye_utils_v3 as U                     # export_onnx: the same exporter the notebook uses

SEED, IMG_SIZE, PROJ_DIM, SMOOTH_SIGMA, N_CROSSFIT, HOLDOUT_FRAC = 0, 256, 128, 4, 5, 0.15
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Backbone(nn.Module):
    """Frozen ImageNet WideResNet50-2, cut after layer3 (notebook S2)."""
    def __init__(self):
        super().__init__()
        m = torchvision.models.wide_resnet50_2(weights=torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.layer2, self.layer3 = m.layer2, m.layer3
        self.requires_grad_(False)

    def forward(self, x):
        l2 = self.layer2(self.stem(x))
        return l2, self.layer3(l2)


def patch_embed(l2, l3):
    f3 = F.interpolate(F.avg_pool2d(l3, 3, 1, 1), size=l2.shape[-2:], mode="bilinear", align_corners=False)
    f = torch.cat([F.avg_pool2d(l2, 3, 1, 1), f3], 1)
    B, Cc, H, W = (int(v) for v in f.shape)
    return f.permute(0, 2, 3, 1).reshape(B, H * W, Cc), (H, W)


def to_input(x, device):
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device).permute(0, 3, 1, 2).float().div_(255)
    return (t - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def extract(net, X, batch=16):
    return torch.cat([patch_embed(*net(to_input(X[i:i + batch], DEVICE)))[0].half().cpu() for i in range(0, len(X), batch)])


@torch.no_grad()
def kcenter_greedy(feats, n_select, seed=SEED, chunk=65536):
    g = torch.Generator().manual_seed(seed)
    R = (torch.randn(feats.shape[1], PROJ_DIM, generator=g) / math.sqrt(PROJ_DIM)).to(DEVICE)
    Z = torch.cat([feats[i:i + chunk].to(DEVICE).float() @ R for i in range(0, len(feats), chunk)])
    zz = (Z * Z).sum(1)
    idx = torch.randint(len(Z), (1,), generator=g).item()
    min_d = torch.full((len(Z),), float("inf"), device=DEVICE)
    chosen = torch.empty(n_select, dtype=torch.long)
    for i in range(n_select):
        chosen[i] = idx
        min_d = torch.minimum(min_d, zz + zz[idx] - 2 * (Z @ Z[idx]))
        idx = int(torch.argmax(min_d))
    return chosen


def build_bank(net, X, ratio):
    feats = extract(net, X)
    feats = feats.reshape(-1, feats.shape[-1])
    return feats[kcenter_greedy(feats, max(1, int(ratio * len(feats))))]


@torch.no_grad()
def predict(net, bank, X, batch=8):
    bank, scores = bank.to(DEVICE).float(), []
    k = 2 * int(math.ceil(4 * SMOOTH_SIGMA)) + 1
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        e, (H, W) = patch_embed(*net(to_input(xb, DEVICE)))
        q = e.reshape(-1, e.shape[-1])
        chunk = max(1, int(2.5e8 // bank.shape[0]))
        d = torch.cat([torch.cdist(q[j:j + chunk], bank).min(1).values for j in range(0, len(q), chunk)]).reshape(len(xb), 1, H, W)
        d = F.interpolate(d, size=xb.shape[1:3], mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        scores += [float(cv2.GaussianBlur(m, (k, k), SMOOTH_SIGMA, borderType=cv2.BORDER_REFLECT).max()) for m in d]
    return np.array(scores, np.float32)


class PatchCoreONNX(nn.Module):
    """Image in [0, 1] -> distance of every patch to its nearest bank vector (notebook S8)."""
    def __init__(self, backbone, bank):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", MEAN.clone()); self.register_buffer("std", STD.clone())
        self.register_buffer("bank", bank.float()); self.register_buffer("bank_sq", (bank.float() ** 2).sum(1)[None])

    def forward(self, x):
        e, (H, W) = patch_embed(*self.backbone((x - self.mean) / self.std))
        q = e[0]
        d2 = (q * q).sum(1, keepdim=True) - 2 * q @ self.bank.t() + self.bank_sq
        return d2.min(1).values.clamp_min(0).sqrt().reshape(1, 1, H, W)


def main(own_root, material, out_root=C.OWN_DIR):
    folder = Path(own_root) / material / "train" / "good"
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT) if folder.is_dir() else []
    if len(files) < 2 * N_CROSSFIT:
        raise SystemExit(f"Need at least {2 * N_CROSSFIT} good photos in {folder}; found {len(files)}.")
    t0 = time.time()
    X = np.stack([square(Image.open(p).convert("RGB"), IMG_SIZE) for p in files])
    ratio = 0.5 if len(X) < 40 else 0.25 if len(X) < 100 else 0.10
    torch.manual_seed(SEED); np.random.seed(SEED)
    net = Backbone().eval().to(DEVICE)
    fold = np.zeros(len(X), int)
    for k, (_, idx) in enumerate(KFold(N_CROSSFIT, shuffle=True, random_state=SEED).split(X)):
        fold[idx] = k
    xf = np.zeros(len(X), np.float32)
    for k in range(N_CROSSFIT):                     # every photo is scored by a bank that does not contain it
        assert not set(np.where(fold != k)[0]) & set(np.where(fold == k)[0])
        xf[fold == k] = predict(net, build_bank(net, X[fold != k], ratio), X[fold == k])
        print(f"cross-fit fold {k + 1}/{N_CROSSFIT} done")
    hold = np.zeros(len(X), bool)
    hold[np.random.RandomState(SEED).permutation(len(X))[:max(2, round(HOLDOUT_FRAC * len(X)))]] = True
    bank = build_bank(net, X[~hold], ratio)         # final bank: the 85 % fit set, as in the notebook
    strict, sensitive = float(xf.max()), float(np.percentile(xf, 99))
    ls = np.array([light_stats(x) for x in X])
    out = Path(out_root) / material
    meta = dict(category=material, config="own (Accurate settings)", sigma=SMOOTH_SIGMA, image_threshold=strict, sensitive_threshold=sensitive,
                n_good=len(X), n_bank_photos=int((~hold).sum()), coreset_ratio=ratio, bank_vectors=int(len(bank)), built=time.strftime("%Y-%m-%d %H:%M"),
                lighting=dict(b_mean=float(ls[:, 0].mean()), b_std=float(ls[:, 0].std()), c_mean=float(ls[:, 1].mean()), c_std=float(ls[:, 1].std()), n=len(X)),
                good_scores=sorted(float(v) for v in xf), source=str(folder))
    mb = U.export_onnx(PatchCoreONNX(copy.deepcopy(net).cpu(), bank), IMG_SIZE, out, meta)
    print(f"'{material}': {len(X)} good photos | coreset {ratio:.0%} -> {len(bank):,} bank vectors | Strict threshold {strict:.3f}, Sensitive {sensitive:.3f} | "
          f"{mb:.0f} MB -> {out} | {time.time() - t0:.0f} s on {DEVICE.type}")
    if len(X) < 30:
        print("NOTE: fewer than 30 photos. The thresholds are rough; take more good photos for a stable result.")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
