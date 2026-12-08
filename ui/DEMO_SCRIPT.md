# DefectEye demo script

Numbers in this file are read from `results_v3` by `ui/tools/make_demo_script.py`. Speeds quoted here are the notebook benchmark; the demo shows its own measured latency, which can differ.

## Before the professors arrive
- Start `ui\run_demo.bat` and keep the black window open. Wait for the browser tab.
- Click one sample in **Inspect** for each operating point once. The first call of a model is slower (warming up).
- Press `P` for Presenter mode (larger text). Press `T` if the room is bright (light theme).

## 5-minute click path

1. **Inspect (key 1), carpet, Accurate, Strict.** Click a `color` or `hole` sample.
> "The system learned only from good images. It flags this image, shows where the defect is, and names the type. The ground truth on the thumbnail is for you; the model never sees it."
2. **Move the Before / after slider and the opacity slider.**
> "The heat-map is the distance of every 8 by 8 pixel patch to the nearest patch of good surface in the memory bank."
3. **Click a `good` sample.**
> "A good image stays below the threshold. The grey bars are the scores of the 280 good carpet training images; the threshold comes from them only, never from test images."
4. **Switch Strict to Sensitive in the top bar** (use tile / gray_stroke / 003.png: missed in Strict, found in Sensitive).
> "Strict has few false alarms: 6 of 133 good images, but it misses 31 of 382 defects. Sensitive misses only 9 but raises 21 false alarms. Which one is right depends on what an error costs. Showing two modes was decided after I saw test results, so it is not pre-registered."
5. **Compare (key 2), Run the three operating points.**
> "Accurate is the main model: image AUROC 0.992, but in the notebook benchmark it runs at 2.72 FPS on two CPU threads, so the 5 FPS target is NOT MET. Balanced uses layer 2 only: 0.990 at 6.71 FPS (MET). Fast: 0.993 at 10.43 FPS (MET). The speed on the cards is measured live, right now on this laptop; the notebook benchmark is the grey bar, labelled separately."
6. **Dashboard (key 3).** Show the KPI cards, then the ROC curve with the two markers.
> "The curve shows every possible threshold. The two markers are my two modes. Image AUROC 0.992 and pixel AUROC 0.972 need no threshold."
7. **Dashboard, New defect types.**
> "On defect types that were hidden during training, PatchCore keeps AUROC 0.993; the best supervised model (RF supervised (cnn)) gets 0.967 and finds 0.792 of the new defects against 0.910."
8. **ML vs DL (key 5).**
> "For the ML part: the best classical type model reaches 0.663 on my old handcrafted features, 0.778 on the richer hand-v2 set and 0.876 on CNN features; the fine-tuned ResNet18 reaches 0.918. The gap is in the features, not in the classifier. On carpet the handcrafted one-class detectors are even below 0.5 (0.374 to 0.482): one vector per image hides a small defect."
9. **About / honesty (key 6).**
> "Three things are not pre-registered: the two modes, Balanced and hand-v2. Outlines are coarse: IoU 0.263. The Strict threshold depends on one training image in grid and tile. I have not tested my own photos yet."

## If they ask to see an error
- Dashboard, **Failure gallery**: closest calls per category with their scores. A false alarm in Strict mode: carpet / good / 009.png (score 1.87, threshold 1.70).
- In Inspect, the green or red line under the verdict says honestly whether the system was right.

## 2-minute fallback if something breaks
- **The browser shows an error or the page is empty:** look at the black window. If it closed, start `ui\run_demo.bat` again. If the port is busy: `ui\run_demo.bat --port 8001` and open `http://127.0.0.1:8001`.
- **Inference fails but the page loads:** the Dashboard, How it works, ML vs DL and About tabs need no model. Present from the Dashboard (keys 3, 5, 6).
- **Nothing starts:** open `reports\DefectEye_Report_Full_v3.pdf` and `ui\screenshots\` and walk through the same nine points with the screenshots.
- **The camera is refused:** use Upload. The camera is optional.
- Say what happened. Do not quote numbers from memory; read them from the report.
