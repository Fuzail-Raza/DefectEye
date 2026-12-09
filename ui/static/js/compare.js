/* Compare tab: the same image through Accurate, Balanced and Fast, with both threshold modes and measured speed. */
DE.tabs.compare = (function () {
  const h = DE.h, f = DE.f;
  let el = {}, last = null, chart = null, input = null;

  function init(root) {
    el.src = h("span", { class: "muted" });
    el.run = h("button", { class: "btn primary", id: "cmp-run", onclick: run }, "Run the three operating points");
    el.grid = h("div", { class: "grid cmp" });
    el.fps = h("div", { class: "chart", style: "height:210px" });
    root.append(h("div", { class: "grid" },
      h("div", { class: "card" }, h("div", { class: "row" }, h("h3", {}, "Same image, three operating points"), h("div", { class: "spacer" }), el.src, el.run)),
      el.grid));
    DE.on((p) => { if ("mode" in p && last) render(); if ("model" in p) { last = null; el.grid.innerHTML = ""; describe(); } });
    describe();
  }

  function describe() {
    const s = DE.tabs.inspect._state.input;
    input = s;
    const own = DE.state.model.startsWith("own:");
    el.run.disabled = own;
    el.src.textContent = own ? "Not available for an own-material model (it has one operating point)." : s ? "Image: " + s.name : "No image chosen in Inspect: the first defective sample of " + DE.state.model + " will be used.";
  }

  async function run() {
    describe();
    el.run.disabled = true; el.grid.innerHTML = "";
    for (let i = 0; i < 3; i++) el.grid.append(h("div", { class: "card" }, h("div", { class: "skeleton", style: "aspect-ratio:1" }), h("div", { class: "skeleton", style: "margin-top:10px;height:60px" })));
    DE.setStatus("ONNX CPU · running three models…", "busy");
    try {
      const fd = new FormData(); fd.append("model", DE.state.model);
      if (!input) {
        const sm = await DE.api("/api/samples?category=" + encodeURIComponent(DE.state.model));
        const first = sm.items.find((i) => i.label) || sm.items[0];
        if (!first) throw new Error("No sample image is available. Choose an image in Inspect first.");
        input = { kind: "sample", id: first.id, name: `${DE.state.model}/${first.defect_type}/${first.file}` };
        el.src.textContent = "Image: " + input.name;
      }
      if (input.kind === "sample") fd.append("sample_id", input.id); else fd.append("file", input.blob, input.name);
      const out = await DE.api("/api/compare", { method: "POST", body: fd });
      for (const r of Object.values(out.results)) if (!r.error) r._imgs = { image: await DE.loadImg(r.image), heat: await DE.loadImg(r.heatmap) };
      last = out; render();
      const a = out.results.accurate; if (a && !a.error) DE.statusFrom(a);
    } catch (e) { el.grid.innerHTML = ""; DE.toast(e.message, true); DE.setStatus("ONNX CPU · last request failed", ""); }
    el.run.disabled = false;
  }

  function render() {
    el.grid.innerHTML = "";
    for (const [op, r] of Object.entries(last.results)) {
      const card = h("div", { class: "card stack" }, h("h3", {}, DE.opName(op), op === "balanced" ? h("span", { class: "chip warn", title: "added after seeing the v1/v2 ablation" }, "not pre-registered") : ""));
      if (r.error) { card.append(h("div", { class: "note bad" }, r.error)); el.grid.append(card); continue; }
      const cv = h("canvas", { width: 512, height: 512 });
      const flaggedNow = r.verdicts[DE.state.mode] === "DEFECT";
      DE.draw(cv, r._imgs, r, { opacity: 0.55, wipe: 0, outline: flaggedNow, gt: false });
      const vline = (m) => { const bad = r.verdicts[m] === "DEFECT"; return h("div", { class: "verdict-line row", style: `color:var(--${bad ? "bad" : "good"});font-weight:700;${m === DE.state.mode ? "" : "opacity:.6"}` },
        h("span", { html: (bad ? DE.icon.alert : DE.icon.ok).replace("<svg ", '<svg width="20" height="20" ') }), `${m}: ${r.verdicts[m]}`, h("span", { class: "muted num", style: "font-weight:400" }, `threshold ${f(r.thresholds[m], 3)}`)); };
      const fps = r.fps, nb = DE.meta.ops[op], g = r.ground_truth;
      card.append(cv, vline("Strict"), vline("Sensitive"));
      el.grid.append(card);
    }
  }

  function fpsOption(c) {
    const ops = Object.keys(DE.info.op_names), res = last ? last.results : {};
    return { grid: { left: 80, right: 30, top: 34, bottom: 30 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v) => (v == null ? "not measured yet" : v.toFixed(2) + " FPS") },
      xAxis: { type: "value", name: "frames per second" }, yAxis: { type: "category", data: ops.map(DE.opName), inverse: true, axisLabel: { interval: 0 } },
      series: [
        { name: "measured now", type: "bar", data: ops.map((o) => (res[o] && !res[o].error ? res[o].fps : null)), itemStyle: { color: c.out, borderRadius: [0, 5, 5, 0] }, label: { show: true, position: "right", color: c.text, formatter: (p) => (p.value == null ? "" : p.value.toFixed(1)) },
          markLine: { symbol: "none", silent: true, data: [{ xAxis: 5 }], lineStyle: { color: c.text, type: "dashed" }, label: { formatter: "target 5 FPS", color: c.text } } },
        { name: "notebook benchmark", type: "bar", data: ops.map((o) => DE.meta.ops[o].notebook_fps), itemStyle: { color: c.sh, borderRadius: [0, 5, 5, 0] }, label: { show: true, position: "right", color: c.muted, formatter: (p) => p.value.toFixed(1) } }] };
  }

  return { init, shown: describe };
})();
