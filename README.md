<p align="center"><img src="docs/eye.png" width="300" alt="DefectEye"></p>

<h1 align="center">DefectEye</h1>
<p align="center"><b>Learning surface defects from good images only</b><br>
Deep vs. classical machine learning on MVTec AD textures (carpet, grid, leather, tile, wood)</p>

<p align="center">
Muhammad Fuzail Raza · Muhammad Imran<br>
Supervisors: Prof. Andrei · Prof. Jorge Loy-Benitez<br>
Department of Artificial Intelligence, Kyungdong University
</p>

---

DefectEye is a joint **Machine Learning + Deep Learning** course project. It learns what a good surface looks like and
flags anything that is not normal. The system:

1. **detects** defective images after training on defect-free images only (PatchCore, a convolutional autoencoder, and the ML detectors One-class SVM, Isolation Forest and kNN),
2. **locates** the defect with a heat-map and an outline,
3. **names** the defect type (fine-tuned ResNet18; ML: kNN, SVM, Random Forest, Gradient Boosting, Logistic Regression),
4. runs on a normal **CPU** through ONNX Runtime, with a local web app for the demo.

## Main results (mean of the 5 textures, MVTec AD test set)

| | |
|---|---|
| Image AUROC (PatchCore, Accurate) | **0.992** |
| Pixel AUROC | **0.972** |
| Defect-type accuracy (ResNet18) | **0.918** (best ML model: 0.876, Logistic Regression on CNN features) |
| Unseen defect types (each type hidden in training) | PatchCore **0.993** vs supervised Random Forest 0.967 (91 % vs 79 % of new defects found) |
| Speed, 2 CPU threads | Accurate 2.7 · Balanced 6.7 · Fast 10.4 images/s (target 5) |

## What is in this repository

| Folder / file | Contents |
|---|---|
| `DefectEye_Pipeline_Final.ipynb` | **Main notebook** (final version), saved with all outputs. Every section is tagged [ML PART], [DL PART] or [SHARED]. |
| `defecteye_utils_v3.py` | Helper module the notebook imports (caching, timing, ONNX export). |
| `ui/` | **Live demo web app** (FastAPI + ONNX Runtime, offline, CPU only). |
| `reports/` | Final reports: Full, ML part and DL part (PDF). `reports/paper/` has the LNCS paper (Word + PDF). |
| `presentation/` | **Final presentation** (`DefectEye_Final_Presentation.pptx` + PDF). `earlier/` has the first and mid-term presentations. |
| `poster/` | Final poster: 96 × 120 cm (pptx + pdf) and an A1 PDF copy. |
| `results_v3/` | All result tables (CSV) and figures of the final version. `results_v2/` is read by one comparison cell. |
| `diagrams_v3/` | Architecture diagrams (PNG + SVG). |
| `docs/` | Method protocol, viva notes, slide notes, status report, the original notebook README. |
| `earlier_versions/` | The v1 and v2 notebooks, for reading only. |
| `get_models.py` / `.bat` | Downloads the trained models (branch `models`) and installs them into `ui/`. |
| `SETUP_AND_RUN.bat` | One-click setup and start of the demo on Windows. |
| `HOW_TO_RUN.md` | Detailed guide (notebook, cache, own photos). |

The trained models (about 2.1 GB) are **not** on this branch. They are stored on the separate branch
[`models`](https://github.com/Fuzail-Raza/DefectEye/tree/models), split into parts under 100 MB, and `get_models.py` downloads them automatically.

---

## Quick start: run the demo (Windows)

You need **Python 3.12** (from [python.org](https://www.python.org/downloads/); tick *"Add python.exe to PATH"*),
about **5 GB free disk space** and internet for the first run. No GPU is needed.

**Easiest:** download or clone this repository, then double-click **`SETUP_AND_RUN.bat`**.
It creates the environment, installs the packages, downloads the models and starts the app in the browser at
`http://127.0.0.1:8000`. The first run takes a while (mostly the 1.5 GB model download, 2.1 GB unpacked). After that, the same file starts the demo in a few seconds.

**Step by step (same result):**

```bat
git clone https://github.com/Fuzail-Raza/DefectEye.git
cd DefectEye
ui\setup_demo.bat                         & rem creates ui\.venv_demo and installs ui\requirements_ui.txt
ui\.venv_demo\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
get_models.bat                            & rem downloads the models (branch models) into ui\models and ui\data\type
ui\run_demo.bat                           & rem starts the app, keep the black window open
```

PyTorch is optional: without it the app still detects and outlines defects; only the defect-type prediction is switched off.

**macOS / Linux:**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r ui/requirements_ui.txt
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu   # optional
python get_models.py
python -m ui.app
```

**If the model download stops** (slow network): just run `get_models.bat` again; finished parts are not downloaded twice.
Alternative with git: `git fetch origin models` and `git checkout origin/models -- .` in a separate folder gives you the parts.

### What to try in the app

* **Inspect:** pick a sample from the gallery (35 images are bundled), upload your own photo or use the webcam. You get the verdict, the heat-map, the outline, the defect type and the measured time.
* **Compare:** Accurate, Balanced and Fast side by side on the same image.
* **Dashboard / ML vs DL / How it works / About:** all results, interactive.
* Top bar: operating point, Strict / Sensitive threshold, presenter mode (`P`), dark theme (`T`).

A 5-minute demo click path is in `ui/DEMO_SCRIPT.md`; all app details are in `ui/README.md`.

<p align="center"><img src="docs/screenshots/inspect.png" width="49%"> <img src="docs/screenshots/dashboard.png" width="49%"></p>

---

## Re-running the notebook (optional)

The notebook is saved with all outputs, so it can be read without running anything. To run it yourself you need the dataset and a PyTorch environment (a GPU helps a lot).

1. Download **MVTec AD** from the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract it.
2. Either put it at `data/mvtec_anomaly_detection` inside this folder, or set the environment variable `DEFECTEYE_DATA_ROOT` to the folder that contains `carpet`, `grid`, `leather`, `tile`, `wood` (or edit `DATA_ROOT` in the config cell).
3. Create the environment (Windows, CUDA 12.4):
   ```bat
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
   .venv\Scripts\python -m pip install -r requirements.txt
   .venv\Scripts\jupyter notebook
   ```
4. Try `QUICK_RUN = True` in the config cell first (one category, few epochs, minutes). A full run without the original cache recomputes everything and takes about 3.5 hours on an RTX 4060 laptop.

To show the full test gallery (515 images) in the demo, point the app to the dataset: create `ui/config.json` with
`{"dataset_root": "D:/data/mvtec_anomaly_detection"}` or set `DEFECTEYE_DATA_ROOT`.

More details: `HOW_TO_RUN.md` and `docs/protocol.md`.

---

## Dataset and licence

This project uses the **MVTec Anomaly Detection (MVTec AD)** dataset:
P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, *"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection"*, CVPR 2019.
MVTec AD is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The dataset itself is **not** included.
The 35 sample images and the small image crops bundled in `ui/data/` (and the images in the poster, slides and reports) are taken from MVTec AD,
are used here for non-commercial academic purposes only, and stay under the same licence.

The code of this project is for academic use in the course. The pretrained backbones (WideResNet50-2, ResNet18) come from torchvision (ImageNet weights).
