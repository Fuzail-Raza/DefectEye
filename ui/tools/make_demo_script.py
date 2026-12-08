r"""Write ui/DEMO_SCRIPT.md from the result data in ui/data (no number is typed by hand).

    .venv\Scripts\python -m ui.tools.make_demo_script
"""
import json

from .. import config as C

D = json.loads((C.DATA_DIR / "dashboard.json").read_text(encoding="utf-8"))["tables"]
M = json.loads((C.DATA_DIR / "meta.json").read_text(encoding="utf-8"))
ops = {r["config"]: r for r in D["operating_points"]}
A, B, F = ops["accurate"], ops["balanced"], ops["fast-256"]
mm = {(r["config"], r["mode"]): r for r in D["threshold_modes_mean"]}
ST, SE = mm[("accurate", "Strict")], mm[("accurate", "Sensitive")]
best = next(r for r in D["type_feature_sets"] if r["classifier"].startswith("best"))
rn = next(r for r in D["exp4_type_summary"] if r["model"] == "ResNet18 fine-tuned")["accuracy"]
loto = {r["method"]: r for r in D["exp3_summary"]}
sup = max((r for r in D["exp3_summary"] if r["supervised"]), key=lambda r: r["auroc"])
hand = [r for r in D["exp2_baselines"] if "(hand" in r["method"]]
frag = [r for r in D["fragility"] if r["config"] == "accurate" and r["depends_on_one_image"]]
fails = json.loads((C.DATA_DIR / "failures" / "index.json").read_text(encoding="utf-8")) if (C.DATA_DIR / "failures" / "index.json").exists() else []
miss = next((x for x in fails if x["label"] and x["wrong_strict"] and not x["wrong_sensitive"]), None)       # missed in Strict, found in Sensitive
fa = next((x for x in fails if not x["label"] and x["wrong_strict"]), None)
fps = lambda o: f"{o['cpu_fps_2thr']:.2f} FPS"

text = f"""# DefectEye demo script

Numbers in this file are read from `results_v3` by `ui/tools/make_demo_script.py`. Speeds quoted here are the notebook benchmark; the demo shows its own measured latency, which can differ.

## Before the professors arrive
- Start `ui\\run_demo.bat` and keep the black window open. Wait for the browser tab.
- Click one sample in **Inspect** for each operating point once. The first call of a model is slower (warming up).
- Press `P` for Presenter mode (larger text). Press `T` if the room is bright (light theme).

## 5-minute click path

1. **Inspect (key 1), carpet, Accurate, Strict.** Click a `color` or `hole` sample.
> "The system learned only from good images. It flags this image, shows where the defect is, and names the type. The ground truth on the thumbnail is for you; the model never sees it."
2. **Move the Before / after slider and the opacity slider.**
> "The heat-map is the distance of every 8 by 8 pixel patch to the nearest patch of good surface in the memory bank."
3. **Click a `good` sample.**
> "A good image stays below the threshold. The grey bars are the scores of the {M['stats'][0]['train_good']} good carpet training images; the threshold comes from them only, never from test images."
4. **Switch Strict to Sensitive in the top bar** {f"(use {miss['category']} / {miss['defect_type']} / {miss['file']}: missed in Strict, found in Sensitive)" if miss else ""}.
> "Strict has few false alarms: {ST['false_alarms']} of {ST['n_good']} good images, but it misses {ST['missed_defects']} of {ST['n_defective']} defects. Sensitive misses only {SE['missed_defects']} but raises {SE['false_alarms']} false alarms. Which one is right depends on what an error costs. Showing two modes was decided after I saw test results, so it is not pre-registered."
5. **Compare (key 2), Run the three operating points.**
> "Accurate is the main model: image AUROC {A['image_auroc']:.3f}, but in the notebook benchmark it runs at {fps(A)} on two CPU threads, so the 5 FPS target is {A['meets_5fps']}. Balanced uses layer 2 only: {B['image_auroc']:.3f} at {fps(B)} ({B['meets_5fps']}). Fast: {F['image_auroc']:.3f} at {fps(F)} ({F['meets_5fps']}). The speed on the cards is measured live, right now on this laptop; the notebook benchmark is the grey bar, labelled separately."
6. **Dashboard (key 3).** Show the KPI cards, then the ROC curve with the two markers.
> "The curve shows every possible threshold. The two markers are my two modes. Image AUROC {A['image_auroc']:.3f} and pixel AUROC {A['pixel_auroc']:.3f} need no threshold."
7. **Dashboard, New defect types.**
> "On defect types that were hidden during training, PatchCore keeps AUROC {loto['PatchCore']['auroc']:.3f}; the best supervised model ({sup['method']}) gets {sup['auroc']:.3f} and finds {sup['recall_new_type']:.3f} of the new defects against {loto['PatchCore']['recall_new_type']:.3f}."
8. **ML vs DL (key 5).**
> "For the ML part: the best classical type model reaches {best['old handcrafted']:.3f} on my old handcrafted features, {best['hand-v2']:.3f} on the richer hand-v2 set and {best['CNN features']:.3f} on CNN features; the fine-tuned ResNet18 reaches {rn:.3f}. The gap is in the features, not in the classifier. On carpet the handcrafted one-class detectors are even below 0.5 ({min(r['carpet'] for r in hand):.3f} to {max(r['carpet'] for r in hand):.3f}): one vector per image hides a small defect."
9. **About / honesty (key 6).**
> "Three things are not pre-registered: the two modes, Balanced and hand-v2. Outlines are coarse: IoU {A['iou']:.3f}. The Strict threshold depends on one training image in {' and '.join([', '.join(c[:-1]), c[-1]] if len(c := [r['category'] for r in frag]) > 1 else c) or 'no category'}. I have not tested my own photos yet."

## If they ask to see an error
- Dashboard, **Failure gallery**: closest calls per category with their scores.{f" A false alarm in Strict mode: {fa['category']} / good / {fa['file']} (score {fa['score']:.2f}, threshold {fa['strict']:.2f})." if fa else ""}
- In Inspect, the green or red line under the verdict says honestly whether the system was right.

## 2-minute fallback if something breaks
- **The browser shows an error or the page is empty:** look at the black window. If it closed, start `ui\\run_demo.bat` again. If the port is busy: `ui\\run_demo.bat --port 8001` and open `http://127.0.0.1:8001`.
- **Inference fails but the page loads:** the Dashboard, How it works, ML vs DL and About tabs need no model. Present from the Dashboard (keys 3, 5, 6).
- **Nothing starts:** open `reports\\DefectEye_Report_Full_v3.pdf` and `ui\\screenshots\\` and walk through the same nine points with the screenshots.
- **The camera is refused:** use Upload. The camera is optional.
- Say what happened. Do not quote numbers from memory; read them from the report.
"""
(C.UI_DIR / "DEMO_SCRIPT.md").write_text(text, encoding="utf-8")
print("wrote ui/DEMO_SCRIPT.md,", len(text.splitlines()), "lines")
