/* Inspect tab: pick or upload an image, run the chosen model, show verdict, score gauge, heat-map, outline, type, lighting, latency. */
DE.tabs.inspect = (function () {
  const h = DE.h, f = DE.f;
  const S = { source: "samples", input: null, res: null, imgs: null, busy: false, dirty: false, opacity: 0.55, wipe: 0, outline: true, gt: false, typeFilter: "all", live: null, stream: null };
  let el = {};

  function modelOptions() {
    const sel = el.model; sel.innerHTML = "";
    for (const c of DE.meta.categories) sel.append(h("option", { value: c }, c));
    const own = Object.keys(DE.info.own);
    for (const m of own) sel.append(h("option", { value: "own:" + m }, "my material: " + m));
    if (!own.length) sel.append(h("option", { value: "", disabled: true }, "my material (no model built yet)"));
    sel.value = DE.state.model;
  }

  function init(root) {
    el.model = h("select", { "aria-label": "Material", onchange: () => { DE.set({ model: el.model.value }); } });
    el.srcTabs = h("div", { class: "source-tabs", role: "tablist" }, ["samples", "upload", "camera", "mine"].map((s) =>
      h("button", { "data-s": s, role: "tab", onclick: () => setSource(s) }, { samples: "Samples", upload: "Upload", camera: "Camera", mine: "My photos" }[s])));
    el.srcBody = h("div", {});
    const left = h("div", { class: "card" }, h("h3", {}, "Source"),
      h("label", { class: "field" }, "Material / category", el.model), el.srcTabs, el.srcBody);

    el.canvas = h("canvas", { width: 768, height: 768, "aria-label": "Inspected image with heat-map" });
    el.empty = h("div", { class: "empty" }, h("div", {}, h("h3", {}, "Pick a sample or drop a photo"), h("p", { class: "muted" }, "The model has never trained on any test image.")));
    el.wipeLine = h("div", { class: "wipe-line", hidden: true }); el.wipeL = h("div", { class: "wipe-label", hidden: true }, "photo"); el.wipeR = h("div", { class: "wipe-label", hidden: true }, "heat-map");
    el.viewer = h("div", { class: "viewer" }, el.canvas, el.empty, el.wipeLine, el.wipeL, el.wipeR);
    const range = (label, min, max, step, val, fn) => h("label", {}, label, h("input", { type: "range", min, max, step, value: val, "aria-label": label, oninput: (e) => { fn(+e.target.value); redraw(); } }));
    const check = (label, key) => h("label", {}, h("input", { type: "checkbox", checked: S[key], onchange: (e) => { S[key] = e.target.checked; redraw(); } }), label);
    el.save = h("button", { class: "btn", disabled: true, onclick: saveResult }, "Save result");
    el.tools = h("div", { class: "tools" },
      range("Heat-map opacity", 0, 1, 0.01, S.opacity, (v) => (S.opacity = v)),
      range("Before / after", 0, 1, 0.005, S.wipe, (v) => (S.wipe = v)),
      check("Show outline", "outline"), check("Show ground-truth mask (gallery)", "gt"), el.save);
    const mid = h("div", { class: "card viewer-wrap" }, el.viewer, el.tools, h("div", { class: "faint", style: "font-size:.82em" },
      "Heat-map colours run from 0.5 x to 1.5 x the Strict threshold. Yellow line: predicted region. Dashed white: ground-truth mask (audience only, never used by the model)."));

    el.verdict = h("div", { class: "verdict" }, h("div", { class: "muted" }, "No image inspected yet."));
    el.gauge = h("div", { class: "chart", style: "height:190px" });
    el.kv = h("dl", { class: "kv" });
    el.gtBox = h("div", {}); el.typeBox = h("div", {}); el.lightBox = h("div", {});
    const right = h("div", { class: "stack" },
      h("div", { class: "card stack" }, el.verdict, el.gtBox),
      h("div", { class: "card" }, h("h3", {}, "Score against the threshold"), el.gauge, h("div", { class: "faint", style: "font-size:.82em" }, "Grey bars: scores of the good training images of this material (each scored by a memory bank that did not contain it).")),
      h("div", { class: "card" }, h("h3", {}, "Defect type ", h("span", { class: "chip dl" }, "DL")), el.typeBox),
      h("div", { class: "card stack" }, h("h3", {}, "Speed and lighting"), el.kv, el.lightBox));
    root.append(h("div", { class: "grid inspect" }, left, mid, right));

    S.gauge = DE.chart(el.gauge, gaugeOption);
    modelOptions(); setSource("samples"); renderSide();
    DE.on((patch) => {
      if ("model" in patch) { el.model.value = DE.state.model; if (S.source === "samples" || S.source === "mine") setSource(DE.state.model.startsWith("own:") ? "mine" : S.source === "mine" ? "samples" : S.source); }
      if (S.input) { if (DE.state.tab === "inspect") run(); else S.dirty = true; }
    });
    ["dragover", "drop"].forEach((ev) => window.addEventListener(ev, (e) => e.preventDefault()));
  }

  /* ---------- sources */
  function setSource(s) {
    stopCamera();
    S.source = s;
    el.srcTabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", b.dataset.s === s));
    el.srcBody.innerHTML = "";
    ({ samples: srcSamples, upload: srcUpload, camera: srcCamera, mine: srcMine })[s]();
  }

  async function srcSamples() {
    const model = DE.state.model;
    if (model.startsWith("own:")) { el.srcBody.append(h("div", { class: "note" }, "The sample gallery holds MVTec AD test images. For your own material use the tab “My photos”.")); return; }
    el.srcBody.append(h("div", { class: "skeleton", style: "height:120px" }));
    let data;
    try { data = await DE.api("/api/samples?category=" + encodeURIComponent(model)); } catch (e) { el.srcBody.innerHTML = ""; el.srcBody.append(h("div", { class: "note bad" }, e.message)); return; }
    if (S.source !== "samples" || model !== DE.state.model) return;
    el.srcBody.innerHTML = "";
    if (!data.items.length) { el.srcBody.append(h("div", { class: "note warn" }, data.note)); return; }
    const types = ["all", ...new Set(data.items.map((i) => i.defect_type))];
    if (!types.includes(S.typeFilter)) S.typeFilter = "all";
    const sel = h("select", { "aria-label": "Defect type filter", onchange: () => { S.typeFilter = sel.value; fill(); } }, types.map((t) => h("option", { value: t }, t === "all" ? `all types (${data.items.length} images)` : `${t} (${data.items.filter((i) => i.defect_type === t).length})`)));
    sel.value = S.typeFilter;
    const gal = h("div", { class: "gallery" });
    const fill = () => {
      gal.innerHTML = "";
      for (const it of data.items.filter((i) => S.typeFilter === "all" || i.defect_type === S.typeFilter)) {
        const b = h("button", { class: "thumb" + (S.input && S.input.id === it.id ? " sel" : ""), title: `${it.file} · ground truth: ${it.defect_type}`, onclick: () => { gal.querySelectorAll(".sel").forEach((x) => x.classList.remove("sel")); b.classList.add("sel"); S.input = { kind: "sample", id: it.id, name: `${model}/${it.defect_type}/${it.file}` }; run(); } },
          h("img", { src: it.thumb, loading: "lazy", alt: `${it.defect_type} ${it.file}` }),
          h("span", { class: "tag " + (it.label ? "def" : "ok") }, h("b", {}, it.defect_type), it.file));
        gal.append(b);
      }
    };
    fill();
    el.srcBody.append(h("label", { class: "field" }, "Ground truth shown on the thumbnails is for the audience", sel), gal, h("div", { class: "faint", style: "font-size:.8em;margin-top:8px" }, data.note));
  }

  function fileInput(onFile) {
    const inp = h("input", { type: "file", accept: "image/*", hidden: true, onchange: () => inp.files[0] && onFile(inp.files[0]) });
    const drop = h("div", { class: "drop", tabindex: 0, role: "button", onclick: () => inp.click(), onkeydown: (e) => (e.key === "Enter" || e.key === " ") && inp.click(),
      ondragover: (e) => { e.preventDefault(); drop.classList.add("over"); }, ondragleave: () => drop.classList.remove("over"),
      ondrop: (e) => { e.preventDefault(); drop.classList.remove("over"); const fl = e.dataTransfer.files[0]; if (fl) onFile(fl); } },
      h("b", {}, "Drop a photo here"), h("div", {}, "or click to choose a file"), h("div", { class: "faint", style: "font-size:.85em;margin-top:6px" }, `PNG, JPEG, BMP or TIFF, up to ${DE.info.runtime.max_upload_mb} MB`));
    return [drop, inp];
  }
  const useFile = (fl) => { S.input = { kind: "file", blob: fl, name: fl.name || "upload" }; run(); };

  function srcUpload() {
    el.srcBody.append(...fileInput(useFile), h("div", { class: "note warn", style: "margin-top:10px" }, "The photo is judged with the model of the material chosen above. A different material, camera or light will look like a defect."));
  }

  function srcMine() {
    const own = Object.keys(DE.info.own);
    if (!own.length) {
      el.srcBody.append(h("div", { class: "note" }, h("b", {}, "No own-material model yet. "), "Take 30 to 200 good photos, then run once:", h("div", { class: "shape", style: "margin-top:6px" }, "python -m ui.tools.build_own_model <OWN_ROOT> <material>"), h("div", {}, "After that, “my material” appears in the material list. See ui/README.md.")));
      return;
    }
    if (!DE.state.model.startsWith("own:")) { DE.set({ model: "own:" + own[0] }); return; }
    const m = DE.info.own[DE.state.model.slice(4)];
    el.srcBody.append(h("div", { class: "note warn", style: "margin-bottom:10px" }, h("b", {}, "Lighting must match the training photos. "), "A change of lamp, distance or exposure looks like a defect to the model. The lighting check on the right warns when brightness or contrast is off."),
      ...fileInput(useFile), h("div", { class: "faint", style: "font-size:.82em;margin-top:8px" }, `Model built from ${m.n_good} good photos` + (m.built ? ` on ${m.built}` : "") + ". One operating point (Accurate settings); the operating-point selector does not apply."));
  }

  function srcCamera() {
    const video = h("video", { class: "cam", autoplay: true, playsinline: true, muted: true });
    const msg = h("div", { class: "note warn", style: "margin:8px 0" }, h("b", {}, "Lighting must match training. "), "The MVTec models were built from laboratory photos; a webcam picture of another surface will be flagged. Use this with your own-material model.");
    const cap = h("button", { class: "btn primary", disabled: true, onclick: () => grab() }, "Capture and inspect");
    const live = h("button", { class: "btn", disabled: true, onclick: () => { if (S.live) { clearInterval(S.live); S.live = null; live.textContent = "Start live (about 1 per second)"; } else { S.live = setInterval(() => !S.busy && grab(), 1000); live.textContent = "Stop live"; } } }, "Start live (about 1 per second)");
    const grab = () => {
      if (!video.videoWidth) return;
      const c = document.createElement("canvas"); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext("2d").drawImage(video, 0, 0);
      c.toBlob((b) => { if (b) { S.input = { kind: "file", blob: b, name: "camera frame" }; run(); } }, "image/png");
    };
    el.srcBody.append(video, msg, h("div", { class: "row" }, cap, live));
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { msg.className = "note bad"; msg.textContent = "This browser gives no camera access here. Use Upload instead."; return; }
    navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1280 } }, audio: false }).then((st) => {
      if (S.source !== "camera") { st.getTracks().forEach((t) => t.stop()); return; }
      S.stream = st; video.srcObject = st; cap.disabled = live.disabled = false;
    }).catch((e) => { el.srcBody.prepend(h("div", { class: "note bad", style: "margin-bottom:8px" }, "Camera not available (" + e.name + "). Allow the camera in the browser or use Upload.")); });
  }
  function stopCamera() { if (S.live) { clearInterval(S.live); S.live = null; } if (S.stream) { S.stream.getTracks().forEach((t) => t.stop()); S.stream = null; } }

  /* ---------- run and render */
  async function run() {
    if (!S.input || S.busy) { S.dirty = !!S.input; return; }
    S.busy = true; S.dirty = false;
    DE.setStatus("ONNX CPU · inspecting…", "busy"); el.viewer.style.opacity = .6;
    const fd = new FormData();
    fd.append("model", DE.state.model); fd.append("op", DE.state.model.startsWith("own:") ? "accurate" : DE.state.op); fd.append("mode", DE.state.mode);
    if (S.input.kind === "sample") fd.append("sample_id", S.input.id); else fd.append("file", S.input.blob, S.input.name);
    const t0 = performance.now();
    try {
      const res = await DE.api("/api/infer", { method: "POST", body: fd });
      res.round_trip_ms = performance.now() - t0;
      const imgs = { image: await DE.loadImg(res.image), heat: await DE.loadImg(res.heatmap) };
      S.res = res; S.imgs = imgs; el.empty.hidden = true; el.save.disabled = false;
      DE.statusFrom(res); renderSide(); reveal();
    } catch (e) {
      DE.toast(e.message, true); DE.setStatus("ONNX CPU · last request failed", "");
    } finally {
      S.busy = false; el.viewer.style.opacity = 1;
      if (S.dirty) run();
    }
  }

  function reveal() {                       // heat-map fades in over 250 ms
    const t0 = performance.now(), target = S.opacity;
    const step = (t) => { const k = Math.min(1, (t - t0) / 250); redraw(target * k); if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }
  function redraw(opacity) {
    if (!S.res) return;
    DE.draw(el.canvas, S.imgs, S.res, { opacity: opacity == null ? S.opacity : opacity, wipe: S.wipe, outline: S.outline, gt: S.gt });
    const on = S.wipe > 0.01 && S.wipe < 0.99;
    el.wipeLine.hidden = el.wipeL.hidden = el.wipeR.hidden = !on;
    el.wipeLine.style.left = `calc(${S.wipe * 100}% - 1px)`; el.wipeL.style.left = "8px"; el.wipeR.style.right = "8px";
  }

  function gaugeOption(c) {
    const res = S.res, key = res ? res.model : DE.state.model, op = key.startsWith("own:") ? "accurate" : (res ? res.op : DE.state.op);
    const good = key.startsWith("own:") ? (DE.info.own[key.slice(4)] || {}).good_scores || [] : DE.meta.good_scores[op][key] || [];
    const thr = res ? res.thresholds : key.startsWith("own:") ? { Strict: (DE.info.own[key.slice(4)] || {}).image_threshold, Sensitive: (DE.info.own[key.slice(4)] || {}).sensitive_threshold } : { Strict: DE.meta.thresholds[op][key].strict, Sensitive: DE.meta.thresholds[op][key].sensitive };
    const lo = Math.min(...good), hi = Math.max(thr.Strict * 1.15, res ? res.score * 1.16 : 0, Math.max(...good) * 1.1);
    const n = 28, w = (hi - lo) / n, bins = Array.from({ length: n }, (_, i) => [lo + (i + .5) * w, 0]);
    for (const s of good) bins[Math.min(n - 1, Math.floor((s - lo) / w))][1]++;
    const marks = [
      { xAxis: thr.Strict, lineStyle: { color: c.text, type: DE.state.mode === "Strict" ? "solid" : "dashed", width: DE.state.mode === "Strict" ? 2 : 1 }, label: { formatter: "Strict", color: c.text, fontSize: c.fs - 3 } },
      { xAxis: thr.Sensitive, lineStyle: { color: c.text, type: DE.state.mode === "Sensitive" ? "solid" : "dashed", width: DE.state.mode === "Sensitive" ? 2 : 1 }, label: { formatter: "Sensitive", color: c.text, fontSize: c.fs - 3, position: "insideEndTop" } },
    ];
    if (res) marks.push({ xAxis: res.score, lineStyle: { color: res.verdict === "DEFECT" ? c.bad : c.good, width: 4, type: "solid" }, label: { formatter: "this image " + f(res.score, 2), color: res.verdict === "DEFECT" ? c.bad : c.good, fontWeight: 700, fontSize: c.fs - 2, position: "end" } });
    return { legend: false, grid: { left: 14, right: 26, top: 30, bottom: 44 },
      xAxis: { type: "value", min: lo, max: hi, axisLabel: { formatter: (v) => v.toFixed(2) }, name: "image score", nameLocation: "middle", nameGap: 28, splitLine: { show: false } },
      yAxis: { type: "value", show: false },
      tooltip: { trigger: "item", formatter: (p) => p.componentType === "markLine" ? `${p.name || ""} ${f(p.value, 3)}` : `${p.value[1]} good training images near score ${f(p.value[0], 2)}` },
      series: [{ type: "bar", data: bins, barWidth: "92%", itemStyle: { color: c.sh, opacity: .55, borderRadius: [3, 3, 0, 0] }, markLine: { symbol: "none", silent: true, data: marks, animation: false } }] };
  }

  function renderSide() {
    const r = S.res;
    S.gauge.render();
    if (!r) { el.typeBox.innerHTML = '<div class="muted">Shown after a defect is flagged.</div>'; el.kv.innerHTML = '<dt>Latency</dt><dd>no request yet</dd>'; return; }
    const bad = r.verdict === "DEFECT";
    el.verdict.className = "verdict " + (bad ? "defect" : "good");
    const other = DE.state.mode === "Strict" ? "Sensitive" : "Strict";
    el.verdict.innerHTML = (bad ? DE.icon.alert : DE.icon.ok) + `<div><div class="v-text">${r.verdict}</div><div class="v-sub">score <b class="num">${f(r.score, 3)}</b> ${bad ? "&gt;" : "&le;"} ${r.mode} threshold <b class="num">${f(r.threshold, 3)}</b><br>${other} mode would say <b>${r.verdicts[other]}</b> (threshold ${f(r.thresholds[other], 3)})</div></div>`;
    const g = r.ground_truth;
    el.gtBox.innerHTML = "";
    if (g) {
      const cls = g.correct ? "note ml" : "note bad";
      el.gtBox.append(h("div", { class: cls }, h("b", {}, "Ground truth (for the audience): "), `${g.label}` + (g.label === "defective" ? `, type “${g.defect_type}”` : "") + ` · ${g.file}`, h("br"),
        h("b", {}, g.outcome), g.same_category ? "" : " (this image belongs to another category than the chosen model)",
        g.notebook_score != null ? h("div", { class: "faint" }, `Score stored by the notebook for this file: ${f(g.notebook_score, 3)} (live: ${f(r.score, 3)})`) : "", h("div", { class: "faint" }, g.source)));
    } else el.gtBox.append(h("div", { class: "note" }, "Uploaded or camera image: no ground truth is known, so this verdict cannot be checked here."));
    // type
    const t = r.type; el.typeBox.innerHTML = "";
    if (!t.available) el.typeBox.append(h("div", { class: "note warn" }, t.message));
    else if (t.skipped) el.typeBox.append(h("div", { class: "muted" }, t.message));
    else {
      el.typeBox.append(h("div", { class: "chip " + (t.source === "oof" ? "met" : "warn"), style: "margin-bottom:8px;white-space:normal" }, t.label));
      el.typeBox.append(h("div", { class: "row", style: "align-items:flex-start;gap:12px;flex-wrap:nowrap" }, t.crop ? h("img", { src: t.crop, alt: "crop given to the classifier", style: "width:84px;height:84px;border-radius:8px;flex:none" }) : "",
        h("div", { class: "bars", style: "flex:1" }, t.classes.map((c, i) => h("div", { class: "bar" }, h("span", {}, c), h("div", { class: "track" }, h("div", { class: "fill", style: `width:${(t.probs[i] * 100).toFixed(1)}%` })), h("span", {}, (t.probs[i] * 100).toFixed(0) + " %"))))),
        h("div", { class: "faint", style: "font-size:.8em;margin-top:8px" }, t.source === "oof" ? t.note
          : `Cross-validated accuracy on predicted crops: ${f(t.cv_accuracy, 3)} (mean of 5 categories). ` + t.note + ` Classifier time ${t.ms.toFixed(0)} ms (PyTorch CPU).`));
    }
    // speed + lighting
    const tm = r.timing, L = r.lighting, fps = r.fps, nb = r.own ? null : DE.meta.ops[r.op];
    el.kv.innerHTML = `<dt>Model</dt><dd>${DE.esc(r.own ? r.model.slice(4) + " (own)" : r.model + " · " + r.op_name)}</dd>
      <dt>Inference (ONNX + smoothing)</dt><dd><b>${tm.inference_ms.toFixed(0)} ms</b> = ${fps.toFixed(1)} FPS ${fps >= 5 ? '<span class="chip met">5 FPS MET</span>' : '<span class="chip notmet">5 FPS NOT MET</span>'}</dd>
      ${tm.cold_start ? `<dt>First call of this model</dt><dd>warming up; model load ${tm.model_load_s.toFixed(1)} s</dd>` : ""}
      <dt>Whole request in the server</dt><dd>${tm.server_total_ms.toFixed(0)} ms (decode ${tm.decode_ms.toFixed(0)} ms, pictures, type)</dd>
      <dt>Browser round trip</dt><dd>${r.round_trip_ms.toFixed(0)} ms</dd>
      ${nb ? `<dt>Notebook benchmark (same model)</dt><dd>${nb.notebook_ms.toFixed(0)} ms = ${nb.notebook_fps.toFixed(2)} FPS</dd>` : ""}
      <dt>Brightness</dt><dd>${L.brightness.toFixed(0)} (training ${L.train_brightness.toFixed(0)} ± ${L.train_brightness_std.toFixed(1)}; z = ${L.z_brightness.toFixed(1)})</dd>
      <dt>Contrast</dt><dd>${L.contrast.toFixed(0)} (training ${L.train_contrast.toFixed(0)} ± ${L.train_contrast_std.toFixed(1)}; z = ${L.z_contrast.toFixed(1)})</dd>`;
    el.lightBox.innerHTML = "";
    el.lightBox.append(L.warning ? h("div", { class: "note bad" }, h("b", {}, "LIGHTING WARNING. "), "Brightness or contrast is more than 3 standard deviations from the training photos. The verdict may come from the light, not from a defect.")
      : h("div", { class: "note ml" }, "Lighting check passed: brightness and contrast are within 3 standard deviations of the training photos."));
    if (tm.cold_start) el.lightBox.append(h("div", { class: "faint", style: "font-size:.82em" }, "The first call of a model is slower (warming up). Run it again for the steady latency."));
  }

  async function saveResult() {
    const r = S.res; if (!r) return;
    const W = 1100, H = 640, c = document.createElement("canvas"); c.width = W; c.height = H;
    const x = c.getContext("2d"), dark = document.documentElement.dataset.theme === "dark";
    x.fillStyle = DE.css("--bg"); x.fillRect(0, 0, W, H);
    const pic = document.createElement("canvas"); pic.width = pic.height = 600;
    DE.draw(pic, S.imgs, r, { opacity: S.opacity, wipe: S.wipe, outline: S.outline, gt: S.gt }); x.drawImage(pic, 20, 20);
    const bad = r.verdict === "DEFECT"; let y = 60; const X = 650;
    x.fillStyle = DE.css(bad ? "--bad" : "--good"); x.font = "800 56px Inter, sans-serif"; x.fillText(r.verdict, X, y + 20); y += 70;
    x.fillStyle = DE.css("--text"); x.font = "500 20px Inter, sans-serif";
    const g = r.ground_truth, t = r.type;
    const lines = [`score ${f(r.score, 3)}  ·  ${r.mode} threshold ${f(r.threshold, 3)}`, `model: ${r.own ? r.model.slice(4) + " (own)" : r.model + " · " + r.op_name}`, `image: ${S.input.name}`,
      `inference ${r.timing.inference_ms.toFixed(0)} ms = ${r.fps.toFixed(1)} FPS (ONNX CPU, ${DE.info.runtime.threads} threads)`,
      g ? `ground truth: ${g.label}${g.label === "defective" ? " (" + g.defect_type + ")" : ""} → ${g.outcome}` : "ground truth: unknown (uploaded image)",
      t.available && !t.skipped ? `type: ${t.classes[0]} (${(t.probs[0] * 100).toFixed(0)} %, ${t.source === "oof" ? "out-of-fold, stored" : "all-data model"})` : `type: ${t.message}`,
      r.lighting.warning ? "LIGHTING WARNING: verdict may come from the light" : "lighting check passed", "", "DefectEye demo · " + new Date().toLocaleString()];
    for (const ln of lines) { x.fillText(ln, X, y, W - X - 20); y += 34; }
    x.fillStyle = DE.css("--muted"); x.font = "400 15px Inter, sans-serif"; x.fillText("The model never trained on test images. " + (dark ? "" : ""), X, H - 30, W - X - 20);
    try {
      const out = await DE.api("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ png: c.toDataURL("image/png"), tag: (r.own ? "own" : r.model) + "_" + r.verdict }) });
      DE.toast("Saved to " + out.saved);
    } catch (e) { DE.toast(e.message, true); }
  }

  return { init, shown: () => { if (S.dirty) run(); }, _state: S };
})();
