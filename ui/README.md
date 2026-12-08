# DefectEye live demo

A local web app that shows the project live: pick or upload a surface photo and get the verdict, the heat-map, the outlined region, the defect type and the measured speed. It also holds the results dashboard, an explanation of the method, the ML vs DL comparison and an honesty page.

It runs fully offline and never needs the GPU.

## Start

1. Double-click `ui\run_demo.bat`. A black window opens (the server) and then the browser at `http://127.0.0.1:8000`.
2. Keep the black window open during the demo. Close it to stop.

Other ways: `.venv\Scripts\python -m ui.app` from the project folder. Add `--port 8001` for another port, `--no-browser` to not open the browser.

Read `ui\DEMO_SCRIPT.md` before presenting: it has a 5-minute click path and a 2-minute fallback.

## Using it

| what | where |
|---|---|
| Switch tab | top bar, or keys `1` to `6` |
| Operating point (Accurate / Balanced / Fast) | selector in the top bar |
| Threshold mode (Strict / Sensitive) | switch in the top bar |
| Presenter mode (large text) | screen button in the top bar, or key `P` |
| Light / dark theme | moon button, or key `T` |
| Material (carpet, grid, leather, tile, wood, my material) | Inspect, left panel |
| Sample gallery, upload, camera, my photos | Inspect, left panel, four buttons |
| Heat-map opacity, before/after wipe, outline, ground-truth mask | Inspect, under the picture |
| Save a result picture | Inspect, "Save result" (goes to `ui\exports\`) |

The status pill in the top bar shows the latency of the last request, measured live. The first call of a model is slower (it loads the model); the app says "warming up".

## What the numbers are

* Dashboard, ML vs DL and About read `ui\data\*.json`. These files are generated from `results_v3\*.csv` and the cached scores by `python -m ui.data_build`. Nothing is typed by hand.
* Verdicts, scores and speeds in Inspect and Compare are computed live with ONNX Runtime on the CPU with 2 threads, the benchmark setting of the notebook.
* The dashboard results are test-set evaluations. No model trained on test images. One open exception: the defect-type classifier used live was trained on all labelled defect crops (they exist only in the test folders); the app says so and shows the cross-validated accuracy.

## What works offline

Everything. The chart library (ECharts) and the font (Inter) are stored in `ui\static\vendor\`. The app makes no request to another computer.

## Where the models and the dataset are

* ONNX models: the app looks in `ui\models\<category>\<operating point>\` first, then in `cache\onnx\`. In the project folder they are found in the cache. To make `ui\` self-contained, copy them once (about 1.9 GB):
  `.venv\Scripts\python -m ui.tools.copy_models`
* Dataset: only needed for the full sample gallery (all 515 test images). Default place: `..\mvtec_anomaly_detection.tar\mvtec_anomaly_detection` next to the project. Another place: create `ui\config.json` with `{"dataset_root": "D:/data/mvtec_anomaly_detection"}`. Without the dataset the gallery shows 35 bundled sample images.
* Defect-type prediction needs PyTorch. Without PyTorch the app still detects and outlines; the type box then says "type classifier needs PyTorch, not installed".

## My own photos

Building a model for my own material needs PyTorch, so do it on this laptop with the project `.venv`. Using the model in the demo needs no PyTorch.

1. Take 30 to 200 good photos (fixed camera, fixed lamp, fixed distance; see `docs\protocol.md`) and put them in `OWN_ROOT\<material>\train\good\`.
2. Run once: `.venv\Scripts\python -m ui.tools.build_own_model <OWN_ROOT> <material>`
   It builds the memory bank from the good photos, sets the Strict and Sensitive thresholds from cross-fitted scores of those photos only, and writes `ui\own\<material>\model.onnx` and `meta.json`.
3. Restart the demo. "my material: <material>" appears in the material list and the "My photos" button accepts uploads for it.

The lighting check compares each photo with the training photos and shows a red warning when brightness or contrast is more than 3 standard deviations off. A change of light looks like a defect to the model.

## Another laptop (no GPU, no project environment)

1. Copy the `ui` folder together with its parent folder layout (`submission\ui` is prepared for this and has the models inside).
2. Install Python 3.12, then run `ui\setup_demo.bat` once (needs internet once). It creates `ui\.venv_demo`.
3. Start `ui\run_demo.bat`.

This path was prepared but not tested on a second machine.

## Troubleshooting

* **"Port is busy" or the window closes at once:** another program uses port 8000. Start `ui\run_demo.bat --port 8001` and open `http://127.0.0.1:8001`.
* **The browser does not open:** open `http://127.0.0.1:8000` by hand while the black window is open.
* **"No module named onnxruntime" (or fastapi):** the environment is missing packages. Run `.venv\Scripts\python -m pip install -r ui\requirements_ui.txt` (or `ui\setup_demo.bat`).
* **"The ONNX model ... was not found":** run `python -m ui.tools.copy_models`, or check that `cache\onnx\` exists.
* **Gallery shows only a few images:** the dataset folder was not found; see "Where the models and the dataset are".
* **Camera does not start:** allow the camera in the browser, or use Upload. The camera works only on `127.0.0.1` / `localhost`.
* **Everything is slow:** close other programs; on battery Windows slows the CPU. The first call of each model is always slower.

## Files

```
ui/app.py            server and API          ui/static/           front end (index.html, app.css, js/, vendor/)
ui/inference.py      ONNX inference          ui/data/             generated data, bundled samples, type weights
ui/config.py         paths and settings      ui/tools/            data checks, tests, own-model builder, model copier
ui/data_build.py     builds ui/data          ui/screenshots/      screenshots of every tab from the automated test
```

Tests: `python -m ui.tools.check_consistency`, `python -m ui.tools.test_api`, `python -m ui.tools.screenshots` (the last one needs the server running and Playwright).
