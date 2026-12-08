r"""Build ui/data/ from the existing results and caches. Nothing is trained and nothing is benchmarked here.

    .venv\Scripts\python -m ui.data_build            # everything
    .venv\Scripts\python -m ui.data_build meta       # only one part: meta | dashboard | samples | failures | howto | type | static

Sources (all only read):
    results_v3/*.csv, summary.json          tables shown in the dashboard
    cache/v3_7cf7bbff/patchcore_*.joblib    stored test scores, score maps and cross-fitted good scores (ROC/PR curves, histograms)
    cache/v3_7cf7bbff/type_*.joblib, crops  out-of-fold type predictions (confusion matrices), final ResNet18 weights
    dataset train/good                      brightness and contrast statistics for the lighting check (no fitting)
    dataset test folders                    bundled sample images and the failure gallery
If a source is missing, the part that needs it is skipped and reported; no data is invented.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C
from .inference import heat_rgb, light_stats, square

R3 = C.PROJECT / "results_v3"
CACHE = C.PROJECT / "cache" / "v3_7cf7bbff"
OUT = C.DATA_DIR
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CONFIGS = ["accurate", "balanced", "fast-256"]
REPORT = []


def note(msg):
    REPORT.append(msg)
    print(msg)


def dump(obj, name):
    (OUT / name).parent.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def records(name):
    df = pd.read_csv(R3 / f"{name}.csv")
    return json.loads(df.to_json(orient="records"))            # NaN -> null


def categories():
    return json.loads((R3 / "summary.json").read_text())["categories"]


def test_list(cat):
    """Test images in the notebook's order: folders sorted, files sorted. (path, defect type, label)."""
    out = []
    for d in sorted(p for p in (C.DATASET_ROOT / cat / "test").iterdir() if p.is_dir()):
        out += [(p, d.name, int(d.name != "good")) for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXT]
    return out


def pc(cfg, cat):
    import joblib
    return joblib.load(CACHE / f"patchcore_{cfg}_{cat}.joblib")


# ----------------------------------------------------------------------------------------------- meta
def build_meta():
    s = json.loads((R3 / "summary.json").read_text())
    cats = s["categories"]
    frag = pd.read_csv(R3 / "fragility.csv").set_index(["config", "category"])
    ops = pd.read_csv(R3 / "operating_points.csv").set_index("config")
    onnx = pd.read_csv(R3 / "onnx_benchmark_mean.csv").set_index("config")
    thresholds = {c: {k: dict(strict=float(frag.loc[(c, k), "strict_thr"]), sensitive=float(frag.loc[(c, k), "sensitive_thr"])) for k in cats} for c in CONFIGS}
    good = {c: {k: sorted(float(x) for x in pc(c, k)["xf_scores"]) for k in cats} for c in CONFIGS}
    for c in CONFIGS:                       # the thresholds in the table are the rules applied to these scores
        for k in cats:
            assert abs(max(good[c][k]) - thresholds[c][k]["strict"]) < 1e-5 and abs(np.percentile(good[c][k], 99) - thresholds[c][k]["sensitive"]) < 1e-4, (c, k)
    old = json.loads((OUT / "meta.json").read_text(encoding="utf-8")) if (OUT / "meta.json").exists() else {}
    lighting = old.get("lighting") or {}
    if set(lighting) != set(cats):
        if C.DATASET_ROOT.is_dir():
            for k in cats:                  # brightness / contrast of the good training photos at 256 x 256: statistics only
                ls = np.array([light_stats(square(Image.open(p).convert("RGB"), 256)) for p in sorted((C.DATASET_ROOT / k / "train" / "good").iterdir())
                               if p.suffix.lower() in IMG_EXT])
                lighting[k] = dict(b_mean=float(ls[:, 0].mean()), b_std=float(ls[:, 0].std()), c_mean=float(ls[:, 1].mean()), c_std=float(ls[:, 1].std()), n=len(ls))
                print("lighting", k, lighting[k])
        else:
            raise SystemExit("meta: the dataset is needed once for the lighting statistics and was not found at " + str(C.DATASET_ROOT))
    op_info = {}
    for c in CONFIGS + ["fast-192"]:
        o, b = ops.loc[c], onnx.loc[c]
        op_info[c] = dict(name=o.operating_point, embed_dim=int(b.embed_dim), bank_vectors=float(b.bank_vectors), img_size=int(b.img_size), onnx_mb=float(b.onnx_mb),
                          notebook_ms=float(b.ms_2thr), notebook_fps=float(b.fps_2thr), meets_5fps=o.meets_5fps)
    stored = {}
    if C.DATASET_ROOT.is_dir():             # the notebook's stored test scores by file, for the consistency check and the gallery
        for c in CONFIGS:
            stored[c] = {}
            for k in cats:
                tl, sc = test_list(k), pc(c, k)["test_scores"]
                assert len(tl) == len(sc), (c, k)
                stored[c][k] = {f"{t}/{p.name}": float(x) for (p, t, _), x in zip(tl, sc)}
        dump(stored, "stored_scores.json")
    else:
        note("meta: dataset not found, stored_scores.json not rebuilt")
    types = {k: json.loads((OUT / "type" / f"{k}.json").read_text())["classes"] for k in cats if (OUT / "type" / f"{k}.json").exists()}
    dump(dict(run=s["run"], created=s["created"], categories=cats, ops=op_info, modes=s["modes"], thresholds=thresholds, good_scores=good, lighting=lighting,
              stats=records("dataset_stats"), type_classes=types, environment=s["environment"], config=s["config"],
              type_accuracy={m["model"]: m["accuracy"] for m in records("exp4_type_summary")}), "meta.json")
    note(f"meta: {len(cats)} categories, {len(CONFIGS)} operating points, lighting for {len(lighting)}")


# ----------------------------------------------------------------------------------------------- dashboard
def build_dashboard():
    from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
    import joblib
    cats = categories()
    tables = {n: records(n) for n in ["operating_points", "threshold_modes", "threshold_modes_mean", "targets", "detection_metrics", "exp2_baselines", "exp3_summary",
                                      "exp3_leave_one_type_out", "exp4_type_summary", "type_classification", "type_feature_sets", "type_per_class",
                                      "type_rf_importance_by_family", "feature_families", "exp5_tradeoff", "exp5_ablations", "fragility", "fragility_top5",
                                      "localisation", "onnx_benchmark_mean", "speed", "v2_vs_v3", "dataset_stats", "threshold_rule_selection", "failure_by_type", "seed_runs"]}
    tables["findings_md"] = (R3 / "findings.md").read_text(encoding="utf-8")
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    curves, grid = {}, np.linspace(0, 1, 101)
    if C.DATASET_ROOT.is_dir():
        det = pd.read_csv(R3 / "exp1_patchcore_main.csv").set_index("category")
        for c in CONFIGS:
            curves[c], tprs, precs = {}, [], []
            for k in cats:
                y, s = np.array([t[2] for t in test_list(k)]), pc(c, k)["test_scores"].astype(float)
                if c == "accurate":             # the curve data is the data behind the reported AUROC
                    assert abs(roc_auc_score(y, s) - det.loc[k, "auroc"]) < 1e-9, k
                fpr, tpr, _ = roc_curve(y, s)
                prec, rec, _ = precision_recall_curve(y, s)
                pts = {}
                for mode, key in C.MODES.items():
                    pred = s > meta["thresholds"][c][k][key]
                    tp, fp, fn, tn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
                    pts[mode] = dict(fpr=fp / (fp + tn), recall=tp / (tp + fn), precision=tp / max(tp + fp, 1))
                curves[c][k] = dict(roc=np.c_[fpr, tpr].round(4).tolist(), pr=np.c_[rec[::-1], prec[::-1]].round(4).tolist(), points=pts, auroc=roc_auc_score(y, s),
                                    n_good=int((y == 0).sum()), n_defective=int((y == 1).sum()))
                tprs.append(np.interp(grid, fpr, tpr)); precs.append(np.interp(grid, rec[::-1], prec[::-1]))
            curves[c]["MEAN"] = dict(roc=np.c_[grid, np.mean(tprs, 0)].round(4).tolist(), pr=np.c_[grid, np.mean(precs, 0)].round(4).tolist(),
                                     points={m: {q: float(np.mean([curves[c][k]["points"][m][q] for k in cats])) for q in ("fpr", "recall", "precision")} for m in C.MODES},
                                     auroc=float(np.mean([curves[c][k]["auroc"] for k in cats])), note="average of the five per-category curves")
    else:
        note("dashboard: dataset not found, so the test labels are unknown and the ROC/PR curves are omitted")
    conf = {}
    for k in cats:
        v = joblib.load(CACHE / f"crops_accurate_{k}.joblib")
        preds = {m: p["pred"] for src in (f"type_ml_{k}", f"type_ml_v3_{k}") for m, p in joblib.load(CACHE / f"{src}.joblib").items() if "(" in m}
        preds["ResNet18 fine-tuned"] = joblib.load(CACHE / f"type_cnn_accurate_{k}.joblib")["P_pred"].argmax(1)
        classes = [str(x) for x in v["classes"]]
        conf[k] = dict(classes=classes, models={m: confusion_matrix(v["y"], p, labels=range(len(classes))).tolist() for m, p in preds.items()})
    acc = pd.read_csv(R3 / "type_classification.csv").set_index(["model", "category"]).accuracy
    for k in cats:                              # the matrices reproduce the reported accuracies
        for m, cm in conf[k]["models"].items():
            assert abs(np.trace(cm) / np.sum(cm) - acc[(m, k)]) < 1e-9, (m, k)
    dump(dict(tables=tables, curves=curves, confusion=conf), "dashboard.json")
    note(f"dashboard: {len(tables)} tables, curves for {len(curves)} operating points, confusion matrices for {len(conf)} categories")


# ----------------------------------------------------------------------------------------------- samples, failures, how-to
def mask_polys(path, dtype, size=256):
    m = path.parents[2] / "ground_truth" / dtype / f"{path.stem}_mask.png"
    if not m.is_file():
        return []
    with Image.open(m) as im:
        w, h = im.size; s = min(w, h)
        a = np.asarray(im.convert("L").crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.NEAREST)) > 0
    cs, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).tolist() for c in cs if len(c) >= 3]


def build_samples():
    """A small fixed sample set (2 good + the first image of every defect type per category), resized copies."""
    if not C.DATASET_ROOT.is_dir():
        return note("samples: dataset not found, bundled samples not rebuilt")
    d = OUT / "samples"
    if d.exists():
        shutil.rmtree(d)
    index = []
    for k in categories():
        seen = {}
        for p, t, y in test_list(k):
            seen[t] = seen.get(t, 0) + 1
            if seen[t] > (2 if t == "good" else 1):
                continue
            name = f"{k}__{t}__{p.stem}"
            (d / "img").mkdir(parents=True, exist_ok=True); (d / "thumb").mkdir(parents=True, exist_ok=True)
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.resize((512, 512), Image.BICUBIC).save(d / "img" / f"{name}.png")
                im.resize((160, 160), Image.BICUBIC).save(d / "thumb" / f"{name}.jpg", quality=88)
            index.append(dict(id=name, category=k, defect_type=t, label=y, file=p.name, gt=mask_polys(p, t)))
    dump(index, "samples/index.json")
    note(f"samples: {len(index)} bundled images (512 px copies; scores can differ slightly from the full-size originals)")


def build_failures():
    """Closest calls of the Accurate model per category, with the notebook's stored scores and score maps."""
    if not C.DATASET_ROOT.is_dir():
        return note("failures: dataset not found; the app falls back to the figures in ui/static/figs")
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    d = OUT / "failures"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    index = []
    for k in categories():
        r, tl, thr = pc("accurate", k), test_list(k), meta["thresholds"]["accurate"][k]
        s, y = r["test_scores"].astype(float), np.array([t[2] for t in tl])
        good, bad = np.where(y == 0)[0], np.where(y == 1)[0]
        for i in list(good[np.argsort(-s[good])][:4]) + list(bad[np.argsort(s[bad])][:4]):
            p, t, lab = tl[i]
            img = square(Image.open(p).convert("RGB"), 256)
            heat = (0.5 * heat_rgb(r["test_maps"][i].astype(np.float32), thr["strict"]) + 0.5 * img).astype(np.uint8)
            name = f"{k}__{t}__{p.stem}"
            Image.fromarray(img).save(d / f"{name}.jpg", quality=90); Image.fromarray(heat).save(d / f"{name}_heat.jpg", quality=90)
            index.append(dict(id=name, category=k, defect_type=t, label=lab, file=p.name, score=s[i], strict=thr["strict"], sensitive=thr["sensitive"],
                              wrong_strict=bool((s[i] > thr["strict"]) != bool(lab)), wrong_sensitive=bool((s[i] > thr["sensitive"]) != bool(lab))))
    dump(index, "failures/index.json")
    note(f"failures: {len(index)} closest calls (Accurate; stored scores and maps of the notebook)")


def build_howto():
    """One real example carried through every step of the pipeline (Accurate model on a carpet test image)."""
    from .inference import Engine, contours
    import onnxruntime as ort
    eng = Engine()
    src = next((OUT / "samples" / "img").glob("carpet__hole__*.png"), None)
    if src is None or C.model_dir("carpet", "accurate") is None:
        return note("howto: sample image or model missing, example not built")
    d = OUT / "howto"; d.mkdir(exist_ok=True)
    im = Image.open(src).convert("RGB")
    res, amap, region = eng.analyse(im, "carpet", "accurate", "Strict", want_images=False)
    img = square(im, 256)
    so = ort.SessionOptions(); so.intra_op_num_threads = C.CPU_THREADS
    sess = ort.InferenceSession(str(C.model_dir("carpet", "accurate") / "model.onnx"), so, providers=["CPUExecutionProvider"])
    patch = sess.run(None, {"image": np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0})[0][0, 0]
    thr = res["thresholds"]["Strict"]
    Image.fromarray(img).save(d / "1_input.png")
    Image.fromarray(cv2.resize(heat_rgb(patch, thr), (256, 256), interpolation=cv2.INTER_NEAREST)).save(d / "2_patch_scores.png")
    Image.fromarray(heat_rgb(amap, thr)).save(d / "3_score_map.png")
    over = (0.5 * heat_rgb(amap, thr) + 0.5 * img).astype(np.uint8)
    out = img.copy()
    cv2.drawContours(out, [np.array(c) for c in contours(region)], -1, (255, 220, 0), 2)
    Image.fromarray(over).save(d / "4_overlay.png"); Image.fromarray(out).save(d / "5_outline.png")
    info = dict(file=src.name, score=res["score"], threshold=thr, verdict=res["verdict"], patch_grid=list(patch.shape), patch_max=float(patch.max()),
                bank_vectors=json.loads((OUT / "meta.json").read_text())["ops"]["accurate"]["bank_vectors"])
    dump(info, "howto/info.json")
    note(f"howto: example {src.name}, score {res['score']:.3f} vs threshold {thr:.3f} -> {res['verdict']}")


def build_oof():
    """Out-of-fold type probabilities stored by the notebook (5-fold CV): for every defective test image, the ResNet18 that did NOT
    train on that image. Matched to files through the crop indices, which point into the notebook's test list."""
    import joblib
    if not C.DATASET_ROOT.is_dir():
        return note("oof: dataset not found, file names unknown; stored out-of-fold types not rebuilt")
    out, cats = {}, categories()
    acc_table = pd.read_csv(R3 / "exp4_type_summary.csv").set_index("model").accuracy
    for cfg in ("accurate", "fast-256"):
        out[cfg], accs = {}, []
        for k in cats:
            v, t, tl = joblib.load(CACHE / f"crops_{cfg}_{k}.joblib"), joblib.load(CACHE / f"type_cnn_{cfg}_{k}.joblib"), test_list(k)
            classes = [str(c) for c in v["classes"]]
            out[cfg][k] = {}
            for row, i in enumerate(v["idx"]):
                p_, dtype, label = tl[i]
                assert label == 1 and dtype == classes[v["y"][row]], (cfg, k, p_)          # the index really points to this defect
                out[cfg][k][f"{dtype}/{p_.name}"] = [round(float(x), 5) for x in t["P_pred"][row]]
            out[cfg][k]["_classes"] = classes
            accs.append((t["P_pred"].argmax(1) == v["y"]).mean())
        out[cfg]["_mean_accuracy"] = float(np.mean(accs))
    assert abs(out["accurate"]["_mean_accuracy"] - acc_table["ResNet18 fine-tuned"]) < 1e-9, "stored out-of-fold accuracy differs from results_v3"
    dump(out, "type_oof.json")
    note(f"oof: stored out-of-fold type probabilities for {sum(len(v) - 1 for v in out['accurate'].values() if isinstance(v, dict))} defective test images; "
         f"mean accuracy Accurate {out['accurate']['_mean_accuracy']:.4f} (results_v3: {acc_table['ResNet18 fine-tuned']:.4f}), Fast {out['fast-256']['_mean_accuracy']:.4f}")


# ----------------------------------------------------------------------------------------------- type weights, static files
def build_type():
    """Copy the final ResNet18 weights (trained on all Accurate crops in the notebook) as plain tensors + a class list."""
    try:
        import torch
    except Exception:
        return note("type: PyTorch is not installed, weights not converted (existing files are kept)")
    (OUT / "type").mkdir(exist_ok=True)
    for k in categories():
        ck = torch.load(CACHE / f"type_cnn_final_{k}.pt", map_location="cpu", weights_only=False)      # our own file, written by the notebook
        torch.save({n: t.clone() for n, t in ck["state"].items()}, OUT / "type" / f"{k}.pt")
        dump(dict(classes=[str(c) for c in ck["classes"]]), f"type/{k}.json")
    note("type: ResNet18 weights for " + ", ".join(categories()))


def build_static():
    for src, dst, names in ((C.PROJECT / "diagrams_v3", C.STATIC_DIR / "diagrams", None),
                            (R3 / "figures", C.STATIC_DIR / "figs", ["failures_", "fragility_top3", "localisation_examples", "roc_pr_modes", "type_confusion"])):
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.png")):
            if names is None or f.name.startswith(tuple(names)):
                shutil.copy2(f, dst / f.name)
    note("static: diagrams and figures copied")


PARTS = dict(type=build_type, oof=build_oof, meta=build_meta, dashboard=build_dashboard, samples=build_samples, failures=build_failures, howto=build_howto, static=build_static)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in (sys.argv[1:] or list(PARTS)):
        PARTS[name]()
    rep = OUT / "build_report.txt"                 # a partial build appends, so earlier lines are kept
    rep.write_text(("" if not sys.argv[1:] or not rep.exists() else rep.read_text(encoding="utf-8")) + "\n".join(REPORT) + "\n", encoding="utf-8")
