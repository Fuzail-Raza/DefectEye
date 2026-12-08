r"""Consistency check: the demo's live ONNX score must equal the score the notebook stored for the same test image.

    .venv\Scripts\python -m ui.tools.check_consistency [n_per_category]

For every operating point and category, the first n images of every... simply: n images spread over the test list (good and defective).
Tolerance: 2e-3 relative (the notebook stored PyTorch scores; ONNX Runtime agrees with PyTorch to about 1e-4).
Needs the dataset folder (the stored scores are per original file).
"""
import json
import sys

import numpy as np
from PIL import Image

from .. import config as C
from ..inference import Engine

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
eng = Engine()
stored = json.loads((C.DATA_DIR / "stored_scores.json").read_text(encoding="utf-8"))
worst, checked, flips = 0.0, 0, 0
for op in C.OPS:
    for cat in eng.meta["categories"]:
        keys = sorted(stored[op][cat])
        pick = [keys[i] for i in np.linspace(0, len(keys) - 1, n).round().astype(int)]         # spread over good and all defect types
        thr = eng.meta["thresholds"][op][cat]
        rel = []
        for k in pick:
            dtype, name = k.split("/")
            res, _, _ = eng.analyse(Image.open(C.DATASET_ROOT / cat / "test" / dtype / name).convert("RGB"), cat, op, "Strict", want_images=False)
            rel.append(abs(res["score"] - stored[op][cat][k]) / stored[op][cat][k])
            for mode in ("strict", "sensitive"):                                               # the verdict must be the same too
                flips += (res["score"] > thr[mode]) != (stored[op][cat][k] > thr[mode])
        assert max(rel) < 2e-3, (op, cat, max(rel))
        worst, checked = max(worst, max(rel)), checked + len(pick)
        print(f"{C.OPS[op]:9s} {cat:8s} {len(pick)} images: largest relative difference {max(rel):.1e}")
assert flips == 0, flips
print(f"CONSISTENCY OK: {checked} images, largest relative score difference {worst:.1e}, verdict differences {flips}")
