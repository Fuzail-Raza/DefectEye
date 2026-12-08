/* Dashboard tab: every number is read from /api/dashboard (ui/data/dashboard.json, built from results_v3/*.csv and the cached test scores). */
DE.tabs.dashboard = (function () {
  const h = DE.h, f = DE.f;
  let T = null, D = null, el = {}, charts = {}, S = { zoom: true, rocCat: "MEAN", detCat: "mean", detPart: "all", cmModel: "ResNet18 fine-tuned", cmCat: null, failCat: null };
  const TEST_NOTE = "Test-set evaluation. No model trained on test images; thresholds come from good training images only.";
  const part = (m) => (m === "PatchCore" || m === "Autoencoder" ? "dl" : "ml");
  const fset = (m) => (m.includes("(hand-v2)") ? "hand-v2" : m.includes("(hand)") ? "old handcrafted" : m.includes("(cnn)") ? "CNN features" : "deep model");
  const sel = (opts, val, fn, label) => { const s = h("select", { "aria-label": label, onchange: () => fn(s.value) }, opts.map((o) => h("option", { value: Array.isArray(o) ? o[0] : o }, Array.isArray(o) ? o[1] : o))); s.value = val; return s; };
  const card = (id, title, chips, ...body) => h("div", { class: "card", id: "d-" + id }, h("h3", {}, title, ...(chips || []).map((c) => h("span", { class: "chip " + c[0], title: c[2] || "" }, c[1]))), ...body);
  const DL = ["dl", "DL"], ML = ["ml", "ML"], SH = ["sh", "shared"], NPR = ["warn", "not pre-registered", "added after seeing earlier test results"], REUSED = ["sh", "reused from v1"];
  const table = (cols, rows) => h("div", { class: "tablewrap" }, h("table", { class: "t" }, h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.n ? "n" : "" }, c.t)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, cols.map((c) => { const v = c.v(r); return h("td", { class: c.n ? "n" : "" }, v == null ? "–" : v); }))))));
  const metChip = (s) => h("span", { class: "chip " + (s === "MET" ? "met" : "notmet") }, s);

  async function init(root) {
    root.append(h("div", { class: "skeleton", style: "height:300px" }));
    try { D = DE.dash = await DE.api("/api/dashboard"); } catch (e) { root.innerHTML = ""; root.append(h("div", { class: "card" }, e.message)); return; }
    T = D.tables; root.innerHTML = "";
    S.cmCat = S.failCat = DE.meta.categories[0];
    const nav = [["kpi", "KPIs and targets"], ["roc", "ROC / PR"], ["det", "Detection comparison"], ["cat", "Per category"], ["loto", "New defect types"], ["type", "Defect type"], ["speed", "Speed / accuracy"], ["abl", "Ablations"], ["frag", "Threshold fragility"], ["fail", "Failure gallery"]];
    root.append(h("div", { class: "subnav" }, nav.map(([id, t]) => h("button", { class: "btn", onclick: () => document.getElementById("d-" + id).scrollIntoView({ behavior: "smooth", block: "start" }) }, t)), h("span", { class: "faint", style: "align-self:center;font-size:.85em" }, TEST_NOTE)));
    const g = h("div", { class: "grid" }); root.append(g);
    g.append(kpiCard(), rocCard(), detCard(), catCard(), lotoCard(), typeCard(), speedCard(), ablCard(), fragCard(), failCard());
    DE.on((p) => { if ("op" in p || "mode" in p) { kpis(); charts.roc.render(); charts.pr.render(); charts.cat.render(); fragTable(); } });
    kpis();
  }

  /* ---------- KPIs and targets */
  function kpiCard() {
    el.kpis = h("div", { class: "grid kpis" }); el.kpiNote = h("div", { class: "faint", style: "font-size:.85em;margin-top:8px" });
    const defs = [["image_auroc", "Image AUROC", 3], ["pixel_auroc", "Pixel AUROC", 3], ["spec", "Specificity", 3], ["recall", "Recall", 3], ["iou", "Outline IoU", 3], ["cpu_fps_2thr", "CPU FPS (2 threads)", 2], ["type_accuracy_resnet18", "Type accuracy (ResNet18)", 3]];
    el.kv = {};
    for (const [k, label, d] of defs) { const v = h("div", { class: "k-val" }, "–"), s = h("div", { class: "k-sub" }); el.kv[k] = { v, s, d }; el.kpis.append(h("div", { class: "card kpi" }, h("div", { class: "k-label" }, label), v, s)); }
    return h("div", { id: "d-kpi", class: "grid" }, h("div", {}, el.kpis, el.kpiNote),
      card("targets", "Targets against results", [SH], table([{ t: "Target", v: (r) => r.target }, { t: "Achieved (from the result tables)", v: (r) => r.achieved }, { t: "Status", v: (r) => metChip(r.status) }], T.targets)));
  }
  function kpis() {
    const o = T.operating_points.find((r) => r.config === DE.state.op), m = DE.state.mode.toLowerCase();
    const mm = T.threshold_modes_mean.find((r) => r.config === DE.state.op && r.mode === DE.state.mode);
    const vals = Object.assign({}, o, { spec: o["specificity_" + m], recall: o["recall_" + m] });
    for (const [k, e] of Object.entries(el.kv)) { DE.countUp(e.v, vals[k], e.d); e.v.style.color = ""; }
    el.kv.spec.s.textContent = `${DE.state.mode}: ${mm.false_alarms} false alarms of ${mm.n_good} good`;
    el.kv.recall.s.textContent = `${DE.state.mode}: ${mm.missed_defects} missed of ${mm.n_defective} defective`;
    el.kv.image_auroc.s.textContent = "threshold-free"; el.kv.pixel_auroc.s.textContent = `AU-PRO ${f(o.aupro)}`;
    el.kv.iou.s.textContent = `Dice ${f(o.dice)}; outlines are coarse`;
    el.kv.cpu_fps_2thr.s.innerHTML = ""; el.kv.cpu_fps_2thr.s.append("5 FPS target: ", metChip(o.meets_5fps), ` · ${o.cpu_ms_2thr.toFixed(0)} ms`);
    el.kv.type_accuracy_resnet18.s.textContent = o.type_accuracy_resnet18 == null ? "no type classifier for this operating point" : "5-fold cross-validation, predicted crops";
    el.kpiNote.textContent = `${o.operating_point}, ${DE.state.mode} mode (rule “${DE.meta.modes[DE.state.mode]}”), mean of ${DE.meta.categories.length} MVTec AD textures. Speed: notebook benchmark with ONNX Runtime. ` + TEST_NOTE + (DE.state.op === "balanced" ? " Balanced is not pre-registered." : "") + " The two-mode presentation is not pre-registered.";
  }

  /* ---------- ROC / PR */
  function rocCard() {
    const a = h("div", { class: "chart" }), b = h("div", { class: "chart" });
    const c = card("roc", "ROC and precision-recall curves", [DL], h("div", { class: "row", style: "margin-bottom:8px" }, "Category", sel([["MEAN", "mean of 5 (averaged curves)"], ...DE.meta.categories], S.rocCat, (v) => { S.rocCat = v; charts.roc.render(); charts.pr.render(); }, "Category"),
      h("label", { class: "row", style: "gap:6px" }, h("input", { type: "checkbox", checked: true, "aria-label": "Zoom", onchange: (e) => { S.zoom = e.target.checked; charts.roc.render(); charts.pr.render(); } }), "Zoom (false-alarm rate 0–0.4, recall and precision 0.8–1)"),
      h("span", { class: "muted" }, "Operating point: selector in the top bar. Markers: where the Strict and Sensitive thresholds land.")), h("div", { class: "grid two" }, a, b),
      h("div", { class: "faint", style: "font-size:.82em" }, "Curves are drawn from the stored test scores (evaluation only). Both thresholds were fixed from good training images before the test set was scored."));
    if (!D.curves || !D.curves.accurate) { c.append(h("div", { class: "note warn" }, "The curve data was not built (dataset not found when ui/data was generated).")); charts.roc = charts.pr = { render() {} }; return c; }
    const mk = (kind) => (col) => {
      const cur = D.curves[DE.state.op][S.rocCat], roc = kind === "roc";
      const pt = (m, colr, sym) => ({ name: m, type: "scatter", symbol: sym, symbolSize: 15, itemStyle: { color: colr, borderColor: col.text, borderWidth: 1.5 }, data: [roc ? [cur.points[m].fpr, cur.points[m].recall] : [cur.points[m].recall, cur.points[m].precision]], z: 5 });
      return { title: { text: (roc ? "ROC" : "Precision-recall") + ` · ${DE.opName(DE.state.op)} · ${S.rocCat === "MEAN" ? "mean" : S.rocCat}` + (roc ? ` · AUROC ${f(cur.auroc)}` : ""), left: "center", top: 22, textStyle: { color: col.muted, fontSize: col.fs - 2, fontWeight: 500 } },
        grid: { top: 54, left: 54 }, tooltip: { trigger: "item", formatter: (p) => `${p.seriesName}<br>${roc ? "false-alarm rate" : "recall"} ${f(p.value[0])}<br>${roc ? "recall" : "precision"} ${f(p.value[1])}` },
        xAxis: { type: "value", min: S.zoom ? (roc ? 0 : 0.8) : 0, max: S.zoom ? (roc ? 0.4 : 1) : 1, name: roc ? "false-alarm rate (1 − specificity)" : "recall", nameLocation: "middle", nameGap: 26 },
        yAxis: { type: "value", min: S.zoom ? 0.8 : (roc ? 0 : 0.5), max: 1, name: roc ? "recall" : "precision" },
        series: [{ name: "curve", type: "line", data: roc ? cur.roc : cur.pr, showSymbol: false, step: S.rocCat === "MEAN" ? false : "end", lineStyle: { color: col.dl, width: 2.5 }, itemStyle: { color: col.dl }, areaStyle: roc ? { color: col.dl, opacity: .08 } : undefined },
          pt("Strict", col.bad, "circle"), pt("Sensitive", col.good, "rect")] };
    };
    setTimeout(() => { charts.roc = DE.chart(a, mk("roc")); charts.pr = DE.chart(b, mk("pr")); });
    charts.roc = charts.pr = { render() {} };
    return c;
  }

  /* ---------- detection comparison */
  function detCard() {
    const a = h("div", { class: "chart", style: "height:520px" });
    const cats = [["mean", "mean of 5"], ...DE.meta.categories];
    setTimeout(() => { charts.det = DE.chart(a, (c) => {
      const rows = T.exp2_baselines.map((r) => ({ m: r.method, v: r[S.detCat], sup: false })).concat(
        T.detection_metrics.filter((r) => / supervised \(/.test(r.method) && r.category === (S.detCat === "mean" ? "MEAN" : S.detCat)).map((r) => ({ m: r.method, v: r.auroc, sup: true })))
        .filter((r) => S.detPart === "all" || part(r.m) === S.detPart).sort((x, y) => x.v - y.v);
      const colr = (r) => (part(r.m) === "dl" ? c.dl : c.ml), op = (r) => ({ "old handcrafted": .45, "hand-v2": .75, "CNN features": 1, "deep model": 1 }[fset(r.m)]);
      return { legend: false, grid: { left: 200, right: 60, top: 34, bottom: 40 }, tooltip: { trigger: "item", formatter: (p) => `${p.name}<br>image AUROC ${f(p.value)}<br>${p.data.sup ? "supervised: trained with labelled defects, scored out-of-fold" : "never sees a defect"}<br>features: ${p.data.fs}` },
        xAxis: { type: "value", min: 0.3, max: 1, name: "image AUROC", nameLocation: "middle", nameGap: 22 }, yAxis: { type: "category", data: rows.map((r) => r.m + (r.sup ? " *" : "")), axisLabel: { color: c.text, fontSize: c.fs - 3, interval: 0 }, axisTick: { interval: 0 } },
        series: [{ type: "bar", data: rows.map((r) => ({ value: r.v, sup: r.sup, fs: fset(r.m), itemStyle: { color: colr(r), opacity: op(r), borderRadius: [0, 5, 5, 0], borderColor: r.sup ? c.out : "transparent", borderWidth: r.sup ? 2 : 0 } })), label: { show: true, position: "right", color: c.text, formatter: (p) => f(p.value) },
          markLine: { symbol: "none", silent: true, lineStyle: { color: c.muted, type: "dashed" }, data: [{ xAxis: 0.5, label: { formatter: "chance 0.5", color: c.muted, position: "end", distance: 6 } }, { xAxis: 0.95, label: { formatter: "target 0.95", color: c.muted, position: "end", distance: 6 } }] } }] };
    }); });
    charts.det = { render() {} };
    return card("det", "Detection: PatchCore, autoencoder and classical detectors", [DL, ML], h("div", { class: "row", style: "margin-bottom:8px" }, "Show", sel([["all", "ML and DL"], ["dl", "DL only"], ["ml", "ML only"]], S.detPart, (v) => { S.detPart = v; charts.det.render(); }, "Part"),
      "Category", sel(cats, S.detCat, (v) => { S.detCat = v; charts.det.render(); }, "Category")), a,
      h("div", { class: "faint", style: "font-size:.82em" }, "Blue: deep learning. Green: classical ML (pale = old handcrafted features, medium = hand-v2, full = CNN features). * with orange border: supervised baselines that see labelled defects of every type, scored out-of-fold; this favours them. hand-v2 is not pre-registered. The autoencoder is reused from v1 (trained with augmentation)."));
  }

  /* ---------- per category with bootstrap intervals */
  function catCard() {
    const a = h("div", { class: "chart", style: "height:320px" });
    const ci = (s) => (s ? s.replace(/[\[\]]/g, "").split(",").map(Number) : null);
    setTimeout(() => { charts.cat = DE.chart(a, (c) => {
      const cats = DE.meta.categories, rows = (m) => cats.map((k) => T.threshold_modes.find((r) => r.config === "accurate" && r.mode === DE.state.mode && r.category === k));
      const series = [["auroc_ci", "image AUROC", c.dl, (r, k) => T.detection_metrics.find((x) => x.method === "PatchCore" && x.category === k).auroc], ["recall_ci", "recall", c.out, (r) => r.recall], ["specificity_ci", "specificity", c.good, (r) => r.specificity]];
      const out = [];
      series.forEach(([key, name, colr, val], si) => {
        const data = rows().map((r, i) => ({ value: val(r, cats[i]), ci: ci(r[key]) }));
        out.push({ name, type: "bar", data, itemStyle: { color: colr, borderRadius: [4, 4, 0, 0] }, barGap: "12%" });
        out.push({ type: "custom", name: name + " interval", silent: true, z: 6, data: data.map((d, i) => [i, d.ci ? d.ci[0] : d.value, d.ci ? d.ci[1] : d.value]),
          renderItem: (p, api) => { const bw = api.size([1, 0])[0] * 0.8 / 3.36, x = api.coord([api.value(0), 0])[0] + (si - 1) * bw * 1.12, lo = api.coord([0, api.value(1)])[1], hi = api.coord([0, api.value(2)])[1], st = { stroke: c.text, lineWidth: 1.5 };
            return { type: "group", children: [{ type: "line", shape: { x1: x, y1: lo, x2: x, y2: hi }, style: st }, { type: "line", shape: { x1: x - 5, y1: lo, x2: x + 5, y2: lo }, style: st }, { type: "line", shape: { x1: x - 5, y1: hi, x2: x + 5, y2: hi }, style: st }] }; } });
      });
      return { legend: { data: series.map((s) => s[1]) }, tooltip: { trigger: "item", formatter: (p) => `${p.name} · ${p.seriesName}<br>${f(p.value)}` + (p.data.ci ? `<br>95 % interval [${f(p.data.ci[0])}, ${f(p.data.ci[1])}]` : "") },
        xAxis: { type: "category", data: cats, axisLabel: { interval: 0 } }, yAxis: { type: "value", min: 0.5, max: 1 }, series: out };
    }); });
    charts.cat = { render() {} };
    return card("cat", "Per category, with bootstrap intervals", [DL], a, h("div", { class: "faint", style: "font-size:.82em" }, "PatchCore Accurate. Recall and specificity follow the threshold mode in the top bar. Whiskers: stratified bootstrap 95 % intervals (2000 resamples). The test sets are small (19 to 33 good images per category), so the specificity intervals are wide."));
  }

  /* ---------- leave one type out */
  function lotoCard() {
    const a = h("div", { class: "chart", style: "height:470px" });
    setTimeout(() => DE.chart(a, (c) => {
      const rows = [...T.exp3_summary].sort((x, y) => x.auroc - y.auroc);
      const st = (r) => ({ color: part(r.method) === "dl" ? c.dl : c.ml, borderColor: r.supervised ? c.out : "transparent", borderWidth: r.supervised ? 2 : 0, borderRadius: [0, 4, 4, 0] });
      return { grid: { left: 200, right: 50, top: 34, bottom: 34 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: (ps) => { const r = rows[ps[0].dataIndex]; return `${r.method}<br>AUROC on the unseen type ${f(r.auroc)}<br>recall on the unseen type ${f(r.recall_new_type)}<br>false-alarm rate on good images ${f(r.fpr_good)}`; } },
        xAxis: { type: "value", min: 0, max: 1 }, yAxis: { type: "category", data: rows.map((r) => r.method + (r.supervised ? " *" : "")), axisLabel: { color: c.text, fontSize: c.fs - 3, interval: 0 }, axisTick: { interval: 0 } },
        series: [{ name: "AUROC on the unseen type", type: "bar", data: rows.map((r) => ({ value: r.auroc, itemStyle: st(r) })) }, { name: "recall on the unseen type", type: "bar", data: rows.map((r) => ({ value: r.recall_new_type, itemStyle: Object.assign(st(r), { opacity: .45 }) })) }] };
    }));
    const n = new Set(T.exp3_leave_one_type_out.map((r) => r.category + "/" + r.held_out_type)).size;
    return card("loto", "New defect types: leave one type out", [SH], a, h("div", { class: "faint", style: "font-size:.82em" }, `Mean over ${n} (category, unseen type) cases. * supervised models train on good images plus the defects of all OTHER types, then meet the unseen type. Full bars: AUROC; pale bars: recall at each method's own threshold (PatchCore: Strict). Hover for the false-alarm rate, because recall alone can be bought with false alarms.`));
  }

  /* ---------- type classification + confusion matrices */
  function typeCard() {
    const a = h("div", { class: "chart", style: "height:300px" }); el.cm = h("div", {});
    const models = T.exp4_type_summary.map((r) => r.model);
    setTimeout(() => DE.chart(a, (c) => {
      const cls = T.type_feature_sets.filter((r) => !r.classifier.startsWith("best")), sets = ["old handcrafted", "hand-v2", "CNN features"], rn = T.exp4_type_summary.find((r) => r.model === "ResNet18 fine-tuned").accuracy;
      return { tooltip: { trigger: "item", formatter: (p) => `${p.name} on ${p.seriesName}<br>accuracy ${f(p.value)}` }, xAxis: { type: "category", data: cls.map((r) => r.classifier), axisLabel: { interval: 0 } }, yAxis: { type: "value", min: 0, max: 1, name: "accuracy on predicted crops" },
        series: sets.map((s, i) => ({ name: s, type: "bar", data: cls.map((r) => r[s]), itemStyle: { color: c.ml, opacity: [.4, .72, 1][i], borderRadius: [4, 4, 0, 0] }, label: { show: true, position: "top", color: c.muted, fontSize: c.fs - 4, formatter: (p) => p.value.toFixed(2) },
          markLine: i ? undefined : { symbol: "none", silent: true, lineStyle: { color: c.dl, width: 2 }, data: [{ yAxis: rn, label: { formatter: "ResNet18 fine-tuned " + f(rn), color: c.dl, position: "insideEndTop" } }, { yAxis: 0.85, lineStyle: { color: c.muted, type: "dashed", width: 1 }, label: { formatter: "target 0.85", color: c.muted, position: "insideStartBottom" } }] } })) };
    }));
    const c = card("type", "Defect-type classification", [ML, DL], h("div", { class: "grid two" }, h("div", {}, a, h("div", { class: "faint", style: "font-size:.82em" }, "5-fold cross-validation on identical folds, mean of 5 categories. kNN / SVM / RF = Random Forest / GB = Gradient Boosting / LR = Logistic Regression. The best classical model per feature set is picked on these same folds, so it is optimistic. hand-v2 is not pre-registered.")),
      h("div", {}, h("div", { class: "row", style: "margin-bottom:8px" }, "Confusion matrix", sel(models, S.cmModel, (v) => { S.cmModel = v; cm(); }, "Model"), sel(DE.meta.categories, S.cmCat, (v) => { S.cmCat = v; cm(); }, "Category")), el.cm)));
    cm(); return c;
  }
  function cm() {
    const d = D.confusion[S.cmCat], m = d.models[S.cmModel], mx = Math.max(...m.flat()), tot = m.flat().reduce((x, y) => x + y, 0), ok = m.reduce((s, r, i) => s + r[i], 0);
    el.cm.innerHTML = "";
    el.cm.append(h("table", { class: "cm" }, h("tr", {}, h("th", {}, "true ↓ / predicted →"), d.classes.map((c) => h("th", {}, c))),
      m.map((row, i) => h("tr", {}, h("th", { style: "text-align:right" }, d.classes[i]), row.map((v, j) => h("td", { style: `background:color-mix(in srgb, var(--${i === j ? "dl" : "bad"}) ${Math.round(v / mx * 70)}%, transparent);font-weight:${i === j ? 700 : 400}` }, v))))),
      h("div", { class: "muted", style: "text-align:center;margin-top:8px" }, `${S.cmModel} on ${S.cmCat}: ${ok} of ${tot} correct = ${f(ok / tot)} (out-of-fold predictions on predicted crops)`));
  }

  /* ---------- speed / accuracy */
  function speedCard() {
    const a = h("div", { class: "chart", style: "height:360px" });
    setTimeout(() => DE.chart(a, (c) => ({
      tooltip: { trigger: "item", formatter: (p) => `${p.data.name}<br>${p.value[0].toFixed(2)} FPS on the CPU (2 threads)<br>image AUROC ${p.value[1].toFixed(4)}<br><i>${p.seriesName}</i>` },
      grid: { top: 40, bottom: 44, right: 40 }, xAxis: { type: "log", name: "CPU frames per second (log scale)", nameLocation: "middle", nameGap: 26, min: 0.4, max: 30 }, yAxis: { type: "value", min: 0.94, max: 1, name: "image AUROC" },
      series: [{ name: "ONNX Runtime, v3 session", type: "scatter", symbolSize: 20, itemStyle: { color: c.out, borderColor: c.text, borderWidth: 1.5 }, data: T.operating_points.map((o) => ({ name: o.operating_point, value: [o.cpu_fps_2thr, o.image_auroc], itemStyle: { color: c.out, borderColor: c.text, borderWidth: 1.5 } })), label: { show: true, position: "top", color: c.text, fontWeight: 700, formatter: (p) => p.data.name },
        markLine: { symbol: "none", silent: true, lineStyle: { color: c.muted, type: "dashed" }, data: [{ xAxis: 5, label: { formatter: "target 5 FPS", color: c.muted } }, { yAxis: 0.95, label: { formatter: "target 0.95", color: c.muted } }] } },
        { name: "PyTorch CPU, v1 measurement (Experiment 5)", type: "scatter", symbol: "diamond", symbolSize: 11, itemStyle: { color: c.sh, opacity: .8 }, data: T.exp5_tradeoff.map((r) => ({ name: r.config + " — measured on: " + r.measured_on, value: [r.cpu_fps, r.image_auroc], itemStyle: { color: c.sh, opacity: .8 } })) }] })));
    return card("speed", "Speed against accuracy", [DL, REUSED], a, h("div", { class: "faint", style: "font-size:.82em" }, "Orange: the four exported ONNX models, timed in one session in v3 (Accurate, Balanced, Fast, fast-192). Grey diamonds: Experiment 5 of v1, timed with PyTorch, so their speed is not directly comparable with the orange points; all of them except “ACCURATE” were measured with augmentation on. Hover a point for its name."));
  }

  function ablCard() {
    const sg = (x, d = 4) => (x >= 0 ? "+" : "") + x.toFixed(d);
    return card("abl", "Ablations: one change at a time", [DL, REUSED], table([{ t: "Change", v: (r) => r.change }, { t: "Compared with", v: (r) => r.reference === "v2 accurate" ? "Accurate (this model)" : h("span", { class: "chip warn" }, "measured on the v1 baseline (augmentation on)") },
      { t: "Image AUROC (change)", n: 1, v: (r) => `${r.image_auroc.toFixed(4)} (${sg(r.d_image_auroc)})` }, { t: "Pixel AUROC (change)", n: 1, v: (r) => `${r.pixel_auroc.toFixed(4)} (${sg(r.d_pixel_auroc)})` },
      { t: "CPU FPS (PyTorch)", n: 1, v: (r) => r.cpu_fps.toFixed(2) }, { t: "CPU speed vs reference", n: 1, v: (r) => r.speed_ratio_cpu.toFixed(2) + "x" }], T.exp5_ablations),
      h("div", { class: "faint", style: "font-size:.82em;margin-top:8px" }, "10 % coreset, mean over 3 seeds and 5 categories. Only the first row compares against the Accurate model of this demo. The “layer 2 only” row motivated the Balanced operating point; it is background, not the comparison."));
  }

  /* ---------- fragility */
  function fragCard() {
    el.frag = h("div", {});
    const c = card("frag", "Fragility of the Strict threshold", [SH], el.frag,
      h("div", { class: "row", style: "margin-top:10px" }, h("button", { class: "btn", onclick: () => DE.lightbox("/static/figs/fragility_top3.png") }, "Show the three highest-scoring good training images per category"),
        h("span", { class: "faint", style: "font-size:.85em" }, "Uses good training images only. No image was removed from any model.")));
    fragTable(); return c;
  }
  function fragTable() {
    if (!el.frag) return;
    const rows = T.fragility.filter((r) => r.config === DE.state.op), p = (x) => (x >= 0 ? "+" : "") + (100 * x).toFixed(1) + " %";
    el.frag.innerHTML = "";
    el.frag.append(table([{ t: "Category", v: (r) => r.category }, { t: "Good training images", n: 1, v: (r) => r.n_good }, { t: "Top file", v: (r) => r.top_file }, { t: "Strict threshold (max)", n: 1, v: (r) => f(r.strict_thr) }, { t: "Without the top image", n: 1, v: (r) => f(r.strict_thr_without_top) },
      { t: "Change", n: 1, v: (r) => p(r.strict_change) }, { t: "Sensitive (p99) change", n: 1, v: (r) => p(r.sensitive_change) }, { t: "Depends on one image (rule: > 5 % lower)", v: (r) => h("span", { class: "chip " + (r.depends_on_one_image ? "notmet" : "met") }, r.depends_on_one_image ? "YES" : "no") }], rows),
      h("div", { class: "faint", style: "font-size:.82em;margin-top:6px" }, `${DE.opName(DE.state.op)}. The Strict threshold is the single highest cross-fitted good score, so one unusual training image sets it.`));
  }

  /* ---------- failure gallery */
  function failCard() {
    el.fail = h("div", {});
    const c = card("fail", "Failure gallery: closest calls and real errors", [DL], h("div", { class: "row", style: "margin-bottom:10px" }, "Category", sel(DE.meta.categories, S.failCat, (v) => { S.failCat = v; fails(); }, "Category"),
      h("span", { class: "muted" }, "Left four: highest-scoring good images. Right four: lowest-scoring defective images. Accurate model, stored scores of the notebook.")), el.fail);
    DE.api("/api/failures").then((d) => { el.failData = d; fails(); }).catch((e) => el.fail.append(h("div", { class: "note bad" }, e.message)));
    return c;
  }
  function fails() {
    const d = el.failData; if (!d) return;
    el.fail.innerHTML = "";
    const items = d.items.filter((i) => i.category === S.failCat);
    if (!items.length) { const fig = d.fallback_figures.find((n) => n.includes(S.failCat)); el.fail.append(fig ? h("img", { src: "/static/figs/" + fig, style: "width:100%;border-radius:10px;cursor:zoom-in", alt: "failure figure", onclick: () => DE.lightbox("/static/figs/" + fig) }) : h("div", { class: "note warn" }, "No failure images were built.")); return; }
    const wrongKey = DE.state.mode === "Strict" ? "wrong_strict" : "wrong_sensitive";
    el.fail.append(h("div", { class: "fgal" }, items.map((i) => { const wrong = i[wrongKey], what = i.label ? (wrong ? "MISSED " + i.defect_type : i.defect_type + ", found") : (wrong ? "FALSE ALARM" : "good, passed");
      return h("figure", {}, h("img", { src: `/data/failures/${i.id}_heat.jpg`, alt: what, onclick: () => DE.lightbox(`/data/failures/${i.id}_heat.jpg`) }),
        h("figcaption", {}, h("b", { class: wrong ? "err" : "ok" }, what), h("br"), `${i.file} · score ${f(i.score, 2)} / ${DE.state.mode} thr ${f(DE.state.mode === "Strict" ? i.strict : i.sensitive, 2)}`)); })),
      h("div", { class: "faint", style: "font-size:.82em;margin-top:8px" }, `Verdicts shown for ${DE.state.mode} mode. Red = a real error. Click a picture to enlarge.`));
  }
  DE.on((p) => { if ("mode" in p && el.failData) fails(); });

  return { init };
})();
