/* How it works, ML vs DL, About / honesty. All numbers come from /api/meta, /api/dashboard and /api/howto. */
(function () {
  const h = DE.h, f = DE.f;
  DE.getDash = async () => DE.dash || (DE.dash = await DE.api("/api/dashboard"));
  const row = (t, pred) => t.find(pred) || {};
  const table = (cols, rows) => h("div", { class: "tablewrap" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.n ? "n" : "" }, c.t)))), h("tbody", {}, rows.map((r) => h("tr", {}, cols.map((c) => h("td", { class: c.n ? "n" : "" }, c.v(r))))))));
  DE.md = function (src) {                                    // tiny markdown: headings, lists, quotes, bold, code
    const inline = (s) => DE.esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, '<span class="shape">$1</span>');
    let out = "", list = null;
    const close = () => { if (list) { out += `</${list}>`; list = null; } };
    for (const ln of src.split(/\r?\n/)) {
      let m;
      if ((m = ln.match(/^(#{1,4})\s+(.*)/))) { close(); out += `<h3>${inline(m[2])}</h3>`; }
      else if ((m = ln.match(/^\s*[-*]\s+(.*)/))) { if (list !== "ul") { close(); out += "<ul>"; list = "ul"; } out += `<li>${inline(m[1])}</li>`; }
      else if ((m = ln.match(/^\s*(\d+)\.\s+(.*)/))) { if (list !== "ol") { close(); out += `<ol start="${m[1]}">`; list = "ol"; } out += `<li>${inline(m[2])}</li>`; }
      else if ((m = ln.match(/^>\s?(.*)/))) { close(); out += `<blockquote>${inline(m[1])}</blockquote>`; }
      else if (ln.trim()) { close(); out += `<p>${inline(ln)}</p>`; } else close();
    }
    close(); return out;
  };

  /* ------------------------------------------------------------------ How it works */
  DE.tabs.how = { async init(root) {
    const info = await DE.api("/api/howto"), ops = DE.meta.ops, cfg = DE.meta.config;
    const img = (n) => "/data/howto/" + n, bank = Math.round(ops.accurate.bank_vectors).toLocaleString();
    const steps = [
      ["Image", "1_input.png", ["3 × 256 × 256"], `A photo is centre-cropped to a square and resized to ${cfg.IMG_SIZE} × ${cfg.IMG_SIZE} pixels. This example is a carpet test image (${info.file || "sample"}); the model never trained on it.`],
      ["Frozen WideResNet50-2", "1_input.png", ["layer 2: 512 × 32 × 32", "layer 3: 1024 × 16 × 16"], "A CNN pretrained on ImageNet reads the image. Its weights are frozen: nothing is trained on defects. I take the feature maps of layer 2 (fine detail) and layer 3 (more context)."],
      ["Patch vectors", "2_patch_scores.png", ["Accurate: 1024 patches × 1536 values", "Balanced: 1024 × 512 (layer 2 only)", "Fast: 1024 × 128"], "A 3 × 3 average lets every patch see its neighbours. Layer 3 is upsampled and joined to layer 2, so each 8 × 8-pixel patch of the image becomes one vector. The grid on the left has one cell per patch."],
      ["Memory bank and coreset", "1_input.png", [`about ${bank} vectors per category (Accurate)`, `${Math.round(cfg.CORESET_RATIO * 100)} % coreset`], `The patch vectors of the good training images form the memory bank. Textures repeat, so most vectors are near-duplicates: a greedy k-center coreset keeps ${Math.round(cfg.CORESET_RATIO * 100)} % that still cover the feature space. This “fit” needs no defect image.`],
      ["Nearest-neighbour distance", "2_patch_scores.png", [`patch scores: 1 × ${(info.patch_grid || [32, 32]).join(" × ")}`], "Each patch of the new image is compared with its nearest neighbour in the memory bank. A patch unlike anything seen on good surfaces gets a large distance. Each square is one patch."],
      ["Score map", "3_score_map.png", ["256 × 256", `Gaussian smoothing, sigma ${cfg.SMOOTH_SIGMA}`], "The 32 × 32 grid is upsampled to the image size and smoothed. This is the heat-map. The image score is its highest value."],
      ["Threshold", "4_overlay.png", [`score ${f(info.score)}`, `Strict threshold ${f(info.threshold)}`, `verdict ${info.verdict}`], "The image score is compared with a threshold that was set from good training images only (5-fold cross-fitting). Strict = the highest good score; Sensitive = the 99th percentile. Here the score is above the threshold."],
      ["Outline", "5_outline.png", ["pixels ≥ threshold"], "On a flagged image, the pixels at or above the threshold form the outlined region. One cell covers 8 × 8 pixels and the map is smoothed, so the outline is coarse."],
      ["Defect type", "5_outline.png", ["crop 224 × 224", "ResNet18 → one probability per type"], "A square crop around the region goes to a fine-tuned ResNet18 that names the defect type. Classical models (kNN, SVM, Random Forest, Gradient Boosting, Logistic Regression) do the same job on feature vectors; see the tab “ML vs DL”."]];
    let cur = 0, timer = null;
    const list = h("div", { class: "steplist card" }), view = h("div", { class: "card stepview" });
    const show = (i) => {
      cur = i; const s = steps[i];
      list.querySelectorAll("button[data-i]").forEach((b) => (b.dataset.i == i ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current")));
      view.innerHTML = "";
      view.append(h("img", { src: img(s[1]), alt: s[0], style: s[1].startsWith("2_") ? "image-rendering:pixelated" : "" }),
        h("div", {}, h("h4", {}, `Step ${i + 1} of ${steps.length}`), h("h2", { style: "margin:4px 0 10px" }, s[0]), h("p", {}, s[3]), h("div", { style: "margin-top:10px" }, s[2].map((x) => h("span", { class: "shape" }, x))),
          h("div", { class: "row", style: "margin-top:16px" }, h("button", { class: "btn", disabled: i === 0, onclick: () => show(i - 1) }, "← Back"), h("button", { class: "btn primary", disabled: i === steps.length - 1, onclick: () => show(i + 1) }, "Next →"))));
    };
    const play = h("button", { class: "btn", style: "width:100%;margin-bottom:8px", onclick: () => { if (timer) { clearInterval(timer); timer = null; play.textContent = "▶ Play the walk-through"; } else { play.textContent = "■ Stop"; show(0); timer = setInterval(() => { if (cur >= steps.length - 1) { play.click(); } else show(cur + 1); }, 2600); } } }, "▶ Play the walk-through");
    list.append(play, ...steps.map((s, i) => h("button", { "data-i": i, onclick: () => show(i) }, h("span", { class: "n" }, i + 1), s[0])));
    // diagrams with zoom and pan
    const levels = [["level1_overview_v3", "Level 1 · overview"], ["level2_pipeline_v3", "Level 2 · pipeline"], ["level3_patchcore_v3", "Level 3 · PatchCore internals"], ["level4_system_v3", "Level 4 · whole system"]];
    const zimg = h("img", { alt: "architecture diagram", draggable: "false" }), zoom = h("div", { class: "zoom" }, zimg);
    let z = { s: 1, x: 0, y: 0 };
    const apply = () => (zimg.style.transform = `translate(${z.x}px, ${z.y}px) scale(${z.s})`);
    const fit = () => { if (!zimg.naturalWidth) return; z.s = Math.min(zoom.clientWidth / zimg.naturalWidth, zoom.clientHeight / zimg.naturalHeight); z.x = (zoom.clientWidth - zimg.naturalWidth * z.s) / 2; z.y = (zoom.clientHeight - zimg.naturalHeight * z.s) / 2; apply(); };
    zimg.onload = fit;
    zoom.addEventListener("wheel", (e) => { e.preventDefault(); const r = zoom.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, k = e.deltaY < 0 ? 1.15 : 1 / 1.15; z.x = px - (px - z.x) * k; z.y = py - (py - z.y) * k; z.s *= k; apply(); }, { passive: false });
    let drag = null;
    zoom.addEventListener("pointerdown", (e) => { drag = [e.clientX - z.x, e.clientY - z.y]; zoom.setPointerCapture(e.pointerId); zoom.style.cursor = "grabbing"; });
    zoom.addEventListener("pointermove", (e) => { if (drag) { z.x = e.clientX - drag[0]; z.y = e.clientY - drag[1]; apply(); } });
    zoom.addEventListener("pointerup", () => { drag = null; zoom.style.cursor = "grab"; });
    const lvBtns = h("div", { class: "seg" }, levels.map(([file, label], i) => h("button", { "aria-pressed": i === 1, onclick: (e) => { lvBtns.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b === e.target)); zimg.src = `/static/diagrams/${file}.png`; } }, label)));
    zimg.src = `/static/diagrams/${levels[1][0]}.png`;
    root.append(h("div", { class: "grid" }, h("div", { class: "steps" }, list, view),
      h("div", { class: "card" }, h("div", { class: "row", style: "margin-bottom:10px" }, h("h3", {}, "Architecture diagrams"), h("div", { class: "spacer" }), lvBtns, h("button", { class: "btn", onclick: fit }, "Fit"),
        h("button", { class: "btn", onclick: () => { z.s *= 1.3; apply(); } }, "+"), h("button", { class: "btn", onclick: () => { z.s /= 1.3; apply(); } }, "−")), zoom,
        h("div", { class: "faint", style: "font-size:.82em;margin-top:6px" }, "Scroll to zoom, drag to move. Levels 1 and 2 are the overview; levels 3 and 4 go deep. Blue = deep learning, green = classical ML, grey = shared, orange = outputs."))));
    show(0); this.fit = fit;
  }, shown() { if (this.fit) requestAnimationFrame(this.fit); } };

  /* ------------------------------------------------------------------ ML vs DL */
  DE.tabs.mlvsdl = { async init(root) {
    const D = await DE.getDash(), T = D.tables, cats = DE.meta.categories;
    const detMean = (m) => row(T.detection_metrics, (r) => r.method === m && r.category === "MEAN").auroc;
    const oc = (fs) => Math.max(...["OC-SVM", "IsolationForest", "kNN-dist"].map((n) => detMean(`${n} (${fs})`)));
    const sup = (fs) => Math.max(...["SVM supervised", "RF supervised"].map((n) => detMean(`${n} (${fs})`)));
    const best = row(T.type_feature_sets, (r) => r.classifier.startsWith("best")), acc = (m) => row(T.exp4_type_summary, (r) => r.model === m).accuracy;
    const A = row(T.operating_points, (r) => r.config === "accurate");
    const lotoPc = row(T.exp3_summary, (r) => r.method === "PatchCore"), lotoSup = [...T.exp3_summary].filter((r) => r.supervised).sort((x, y) => y.auroc - x.auroc)[0];
    const mcard = (cls, title, lines) => h("div", { class: "note " + cls, style: "margin-bottom:10px" }, h("b", { style: "color:var(--text)" }, title), lines.map((l) => h("div", {}, l)));
    const big = (v, label) => h("div", { class: "card kpi" }, h("div", { class: "k-label" }, label), h("div", { class: "k-val" }, f(v)));
    const impEl = h("div", { class: "chart", style: "height:260px" });
    const low = T.exp2_baselines.filter((r) => /\(hand/.test(r.method));
    root.append(h("div", { class: "grid" },
      h("div", { class: "grid two" },
        h("div", { class: "card" }, h("h3", {}, "Deep learning part ", h("span", { class: "chip dl" }, "DL")),
          mcard("dl", "PatchCore (frozen WideResNet50-2 + memory bank)", [`Detection without any defect image: image AUROC ${f(A.image_auroc)}, pixel AUROC ${f(A.pixel_auroc)} (Accurate).`, "No weights are trained: fitting means filling the memory bank."]),
          mcard("dl", "Convolutional autoencoder (trained)", [`Deep baseline: image AUROC ${f(detMean("Autoencoder"))}. Reused from v1, trained with augmentation.`]),
          mcard("dl", "Fine-tuned ResNet18 (trained)", [`Names the defect type: accuracy ${f(acc("ResNet18 fine-tuned"))} on predicted crops (5-fold cross-validation).`])),
        h("div", { class: "card" }, h("h3", {}, "Classical machine-learning part ", h("span", { class: "chip ml" }, "ML")),
          mcard("ml", "One-class detectors: One-class SVM, Isolation Forest, kNN distance", [`Best image AUROC: ${f(oc("hand"))} on old handcrafted features, ${f(oc("hand-v2"))} on hand-v2, ${f(oc("cnn"))} on CNN features.`]),
          mcard("ml", "Supervised detectors: SVM, Random Forest (need labelled defects)", [`Best image AUROC: ${f(sup("hand-v2"))} on hand-v2, ${f(sup("cnn"))} on CNN features, when every defect type was seen in training (scored out-of-fold).`,
            `On new defect types (leave one type out): ${f(lotoSup.auroc)} (${lotoSup.method}) against PatchCore ${f(lotoPc.auroc)}.`]),
          mcard("ml", "Type classifiers: kNN, SVM, Random Forest, Gradient Boosting, Logistic Regression", [`Best accuracy: ${f(best["old handcrafted"])} on old handcrafted, ${f(best["hand-v2"])} on hand-v2, ${f(best["CNN features"])} on CNN features (best picked on the evaluation folds: optimistic).`]))),
      h("div", { class: "card" }, h("h3", {}, "The bridge: classical models on CNN features"),
        h("div", { class: "grid kpis" }, big(best["hand-v2"], "Type accuracy · best classical on hand-v2"), big(best["CNN features"], "Type accuracy · best classical on CNN features"), big(acc("ResNet18 fine-tuned"), "Type accuracy · fine-tuned ResNet18"),
          big(oc("hand-v2"), "Detection AUROC · best one-class on hand-v2"), big(oc("cnn"), "Detection AUROC · best one-class on CNN features"), big(A.image_auroc, "Detection AUROC · PatchCore")),
        h("p", { class: "muted", style: "margin-top:12px" }, "The same classical models get much better when they are given CNN features. So the gap is mostly in the representation, not in the classifier. PatchCore goes one step further: it scores every patch, not one vector per image.")),
      h("div", { class: "grid two" },
        h("div", { class: "card" }, h("h3", {}, "Why handcrafted ML is behind"),
          h("p", {}, "A handcrafted detector sees one vector for the whole image. A small defect on a busy texture hardly changes that vector, so the score mostly measures overall texture and brightness, not the defect."),
          h("p", {}, "On carpet and grid the handcrafted one-class detectors are below 0.5: defective images scored slightly more normal than good ones. This is a property of these features, not a bug; I report it as it is and do not flip the scores."),
          table([{ t: "Handcrafted one-class detector", v: (r) => r.method }, { t: "carpet", n: 1, v: (r) => f(r.carpet) }, { t: "grid", n: 1, v: (r) => f(r.grid) }, ...cats.filter((c) => !["carpet", "grid"].includes(c)).map((c) => ({ t: c, n: 1, v: (r) => f(r[c]) })), { t: "mean", n: 1, v: (r) => f(r.mean) }], low),
          h("div", { class: "faint", style: "font-size:.82em;margin-top:6px" }, `For comparison, PatchCore on the same images: carpet ${f(row(T.exp2_baselines, (r) => r.method === "PatchCore").carpet)}, grid ${f(row(T.exp2_baselines, (r) => r.method === "PatchCore").grid)}. Image AUROC on the test set.`)),
        h("div", { class: "card" }, h("h3", {}, "Which handcrafted features carry the signal"), impEl,
          h("div", { class: "faint", style: "font-size:.82em" }, "Random Forest importance summed per hand-v2 feature family (type classification, mean of 5 categories; number of values in brackets). Impurity importance favours families with many values, so this is a hint, not proof. hand-v2 is not pre-registered.")))));
    DE.chart(impEl, (c) => { const rows = [...T.type_rf_importance_by_family].sort((a, b) => a.mean - b.mean);
      return { legend: false, grid: { left: 110, right: 50, top: 10, bottom: 30 }, tooltip: { trigger: "item", formatter: (p) => `${p.name}<br>share of total importance ${f(p.value)}` }, xAxis: { type: "value" }, yAxis: { type: "category", data: rows.map((r) => `${r.family} (${r.n_values})`), axisLabel: { color: c.text, interval: 0 } },
        series: [{ type: "bar", data: rows.map((r) => r.mean), itemStyle: { color: c.ml, borderRadius: [0, 5, 5, 0] }, label: { show: true, position: "right", color: c.text, formatter: (p) => p.value.toFixed(2) } }] }; });
  } };

  /* ------------------------------------------------------------------ About / honesty */
  DE.tabs.about = { async init(root) {
    const D = await DE.getDash(), T = D.tables, m = DE.meta, st = m.stats, sum = (k) => st.reduce((s, r) => s + r[k], 0);
    const A = row(T.operating_points, (r) => r.config === "accurate"), loc = row(T.localisation, (r) => r.config === "accurate" && r.category === "MEAN");
    const script = await DE.api("/api/demo_script"), rt = DE.info.runtime;
    const li = (...x) => h("li", {}, ...x);
    root.append(h("div", { class: "grid", style: "grid-template-columns:minmax(0,1.5fr) minmax(320px,1fr);align-items:start" },
      h("div", { class: "grid" },
        h("div", { class: "card" }, h("h3", {}, "The data"), h("p", {}, `MVTec AD (Bergmann et al., CVPR 2019), ${m.categories.length} texture categories: ${m.categories.join(", ")}. ${sum("train_good")} good training images, ${sum("test_good")} good and ${sum("test_defective")} defective test images.`),
          table([{ t: "Category", v: (r) => r.category }, { t: "train/good", n: 1, v: (r) => r.train_good }, { t: "fit set (85 %)", n: 1, v: (r) => r.fit }, { t: "held out (15 %)", n: 1, v: (r) => r.held_out }, { t: "test good", n: 1, v: (r) => r.test_good }, { t: "test defective", n: 1, v: (r) => r.test_defective }, { t: "defect types", n: 1, v: (r) => r.defect_types }], st)),
        h("div", { class: "card" }, h("h3", {}, "Train against test"), h("ul", { style: "margin:0;padding-left:20px" },
          li("Memory banks, the autoencoder and all one-class models use good training images only."), li("Both thresholds come from good training images only: every good image is scored by a memory bank that did not contain it (5-fold cross-fitting)."),
          li("Test images are used only to evaluate. Every result in the Dashboard is a test-set evaluation."), li("Exception, stated openly: defect types have labels only in the test folders. Type classifiers are therefore cross-validated on the defective test images, and the classifier used live in Inspect was trained on all of them."),
          li("The ground truth shown in the gallery is for the audience. The model never sees it."))),
        h("div", { class: "card" }, h("h3", {}, "Three choices that are not pre-registered ", h("span", { class: "chip warn" }, "not pre-registered")), h("p", { class: "muted" }, "They were added after earlier test results had been seen. Their definitions were written down before any v3 number was computed, and they were not tuned afterwards."),
          h("ul", { style: "margin:0;padding-left:20px" }, li(h("b", {}, "Two-mode presentation. "), "Strict (maximum of good scores) and Sensitive (99th percentile). Both rules were fixed in v2; showing them as two modes came later."), li(h("b", {}, "Balanced operating point. "), "Layer 2 features only, added after the v1/v2 ablation."), li(h("b", {}, "hand-v2 features. "), "A richer handcrafted set; its feature list was fixed before running."))),
        h("div", { class: "card" }, h("h3", {}, "Limits"), h("ul", { style: "margin:0;padding-left:20px" },
          li(`Small test sets: ${Math.min(...st.map((r) => r.test_good))} to ${Math.max(...st.map((r) => r.test_good))} good test images per category, so one image moves specificity by several points.`),
          li(`Coarse outlines: IoU ${f(A.iou)} (Accurate), although pixel AUROC is ${f(A.pixel_auroc)}. Even a threshold picked on the test masks reaches only IoU ${f(loc.oracle_iou)}.`),
          li(`Speed: Accurate runs at ${A.cpu_fps_2thr.toFixed(2)} FPS in the notebook benchmark, so the 5 FPS target is ${A.meets_5fps} for it.`),
          li("No single threshold gives both high recall and high specificity; the two modes are a trade."), li("Lighting: a change of light looks like a defect. The demo warns; it does not correct."), li("Own photos have not been taken yet. Nothing here shows how the system copes with a real camera."),
          li("The autoencoder and Experiment 5 are reused from v1, where augmentation was on."))),
        h("div", { class: "card" }, h("h3", {}, "Version"), h("dl", { class: "kv" }, h("dt", {}, "Results"), h("dd", {}, `run “${m.run}”, created ${m.created}`), h("dt", {}, "Demo runtime"), h("dd", {}, `${rt.provider}, ${rt.threads} threads, GPU not used` + (rt.power_throttling_off ? ", Windows power throttling off for this process" : "")),
          h("dt", {}, "Dataset folder"), h("dd", {}, DE.info.dataset ? "found (gallery shows all test images)" : `not found (${DE.info.bundled_samples} bundled samples)`), h("dt", {}, "Type classifier"), h("dd", {}, DE.info.type_classifier.available ? "PyTorch found" : DE.info.type_classifier.message),
          h("dt", {}, "Trained with"), h("dd", {}, `Python ${m.environment.python}, PyTorch ${m.environment.torch}, ${m.environment.gpu}`)))),
      h("div", { class: "card md", style: "position:sticky;top:70px;max-height:calc(100vh - 90px);overflow:auto" }, h("h3", {}, "Demo script (for me)"), h("div", { html: DE.md(script.markdown) }))));
  } };
})();
