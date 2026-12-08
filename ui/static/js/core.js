/* DefectEye demo: shared state, helpers, top bar, tabs, theme, presenter mode. No number is typed here: all come from /api. */
const DE = {
  state: { model: null, op: "accurate", mode: "Strict", tab: "inspect" },
  meta: null, info: null, dash: null, tabs: {}, listeners: [], charts: new Set(),
};

DE.h = function (tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v; else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v); else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
};
DE.f = (x, d = 3) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(d));
DE.pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + " %");
DE.esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
DE.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
DE.opName = (op) => (DE.info.op_names[op] || (DE.meta.ops[op] || {}).name || op);
DE.icon = {
  ok: '<svg viewBox="0 0 48 48"><circle cx="24" cy="24" r="21" fill="none" stroke="currentColor" stroke-width="4"/><path d="M14 25l7 7 14-15" fill="none" stroke="currentColor" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  alert: '<svg viewBox="0 0 48 48"><path d="M24 5l21 37H3z" fill="none" stroke="currentColor" stroke-width="4" stroke-linejoin="round"/><path d="M24 19v11" stroke="currentColor" stroke-width="4.5" stroke-linecap="round"/><circle cx="24" cy="36" r="2.6" fill="currentColor"/></svg>',
};

DE.toast = function (msg, bad) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.className = "toast" + (bad ? " bad" : ""); t.hidden = false;
  clearTimeout(DE._toast); DE._toast = setTimeout(() => (t.hidden = true), bad ? 6000 : 3000);
};

DE.api = async function (path, opts) {
  let r;
  try { r = await fetch(path, opts); } catch (e) { throw new Error("The demo server does not answer. Is the black server window still open?"); }
  let body = null;
  try { body = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) throw new Error((body && body.error) || `Request failed (${r.status}).`);
  return body;
};

/* count-up animation for KPI numbers (250 ms) */
DE.countUp = function (el, value, digits) {
  const from = parseFloat(el.dataset.v || "0") || 0, t0 = performance.now();
  el.dataset.v = value;
  if (value == null || Number.isNaN(value)) { el.textContent = "–"; return; }
  const step = (t) => {
    const k = Math.min(1, (t - t0) / 250);
    el.textContent = (from + (value - from) * (1 - Math.pow(1 - k, 3))).toFixed(digits);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
};

/* ECharts with colours taken from the CSS theme; re-rendered when the theme or presenter mode changes */
DE.chart = function (el, makeOption) {
  const c = echarts.init(el, null, { renderer: "canvas" });
  const rec = { c, el, makeOption };
  rec.render = () => {
    const text = DE.css("--text"), muted = DE.css("--muted"), line = DE.css("--line"), fs = parseFloat(DE.css("--fs")) || 14;
    const base = {
      backgroundColor: "transparent", animationDuration: 250, textStyle: { fontFamily: "Inter, system-ui, sans-serif", color: text, fontSize: fs - 2 },
      grid: { left: 52, right: 18, top: 34, bottom: 40, containLabel: false },
      tooltip: { backgroundColor: DE.css("--card2"), borderColor: line, textStyle: { color: text, fontSize: fs - 2 }, confine: true },
      legend: { textStyle: { color: muted, fontSize: fs - 3 }, top: 0, type: "scroll" },
    };
    const opt = makeOption({ text, muted, line, fs, dl: DE.css("--dl"), ml: DE.css("--ml"), sh: DE.css("--sh"), out: DE.css("--out"), good: DE.css("--good"), bad: DE.css("--bad"), warn: DE.css("--warn"), card2: DE.css("--card2") });
    const ax = (a) => a && [].concat(a).map((x) => Object.assign({ axisLine: { lineStyle: { color: line } }, axisLabel: { color: muted, fontSize: fs - 3 }, splitLine: { lineStyle: { color: line, opacity: .5 } }, nameTextStyle: { color: muted, fontSize: fs - 3 } }, x));
    if (opt.xAxis) opt.xAxis = ax(opt.xAxis); if (opt.yAxis) opt.yAxis = ax(opt.yAxis);
    c.setOption(Object.assign({}, base, opt, { grid: Object.assign({}, base.grid, opt.grid), legend: opt.legend === false ? { show: false } : Object.assign({}, base.legend, opt.legend), tooltip: Object.assign({}, base.tooltip, opt.tooltip) }), true);
  };
  rec.render();
  DE.charts.add(rec);
  return rec;
};
DE.refreshCharts = function () { for (const r of DE.charts) { if (!document.body.contains(r.el)) { r.c.dispose(); DE.charts.delete(r); } else { r.c.resize(); r.render(); } } };
window.addEventListener("resize", () => { for (const r of DE.charts) r.c.resize(); });

DE.lightbox = function (src) {
  const lb = document.getElementById("lightbox");
  lb.innerHTML = ""; lb.append(DE.h("img", { src, alt: "enlarged figure" })); lb.hidden = false;
  lb.onclick = () => (lb.hidden = true);
};

/* draw one result on a canvas: photo, heat-map with opacity (right of the wipe position), outline, optional ground-truth mask */
DE.draw = function (canvas, imgs, res, o) {
  const S = canvas.width, ctx = canvas.getContext("2d"), k = S / res.size;
  ctx.clearRect(0, 0, S, S); ctx.imageSmoothingQuality = "high";
  ctx.drawImage(imgs.image, 0, 0, S, S);
  const x0 = Math.round((o.wipe == null ? 0 : o.wipe) * S);
  if (o.opacity > 0 && x0 < S) {
    ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, S - x0, S); ctx.clip();
    ctx.globalAlpha = o.opacity; ctx.drawImage(imgs.heat, 0, 0, S, S); ctx.restore();
  }
  const poly = (pts) => { ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo((p[0] + .5) * k, (p[1] + .5) * k) : ctx.moveTo((p[0] + .5) * k, (p[1] + .5) * k))); ctx.closePath(); };
  if (o.gt && res.ground_truth && res.ground_truth.mask) {
    ctx.save(); ctx.setLineDash([7, 5]); ctx.lineWidth = Math.max(2, S / 256); ctx.strokeStyle = "#ffffff";
    for (const p of res.ground_truth.mask) { poly(p.map((q) => [q[0] * res.size / 256, q[1] * res.size / 256])); ctx.stroke(); }
    ctx.restore();
  }
  if (o.outline) {
    ctx.lineJoin = "round";
    for (const p of res.outline) { poly(p); ctx.lineWidth = Math.max(4, S / 110); ctx.strokeStyle = "rgba(0,0,0,.55)"; ctx.stroke(); ctx.lineWidth = Math.max(2, S / 200); ctx.strokeStyle = "#ffd60a"; ctx.stroke(); }
  }
};
DE.loadImg = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error("picture could not be shown")); i.src = src; });

DE.setStatus = function (text, cls) {
  document.getElementById("status-text").textContent = text;
  document.getElementById("status-pill").className = "pill " + (cls || "");
};
DE.statusFrom = function (res) {
  const t = res.timing;
  DE.setStatus(`ONNX CPU · ${DE.info.runtime.threads} threads · ${t.inference_ms.toFixed(0)} ms` + (t.cold_start ? " (warming up)" : ""), "ok");
};

DE.on = (fn) => DE.listeners.push(fn);
DE.set = function (patch) {
  Object.assign(DE.state, patch);
  document.getElementById("op-select").value = DE.state.op;
  document.querySelectorAll("#mode-seg button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.v === DE.state.mode));
  DE.listeners.forEach((fn) => fn(patch));
};

DE.TABS = [["inspect", "Inspect"], ["compare", "Compare"], ["dashboard", "Dashboard"], ["how", "How it works"], ["mlvsdl", "ML vs DL"], ["about", "About / honesty"]];
DE.show = function (id) {
  DE.state.tab = id;
  for (const [t] of DE.TABS) {
    document.getElementById("tab-" + t).hidden = t !== id;
    document.getElementById("tabbtn-" + t).setAttribute("aria-selected", t === id);
  }
  const mod = DE.tabs[id];
  if (mod && !mod._init) {
    mod._init = true;
    const fail = (e) => { console.error(e); DE.toast("This tab could not be built: " + e.message, true); };
    try { Promise.resolve(mod.init(document.getElementById("tab-" + id))).then(() => requestAnimationFrame(DE.refreshCharts), fail); } catch (e) { fail(e); }
  }
  if (mod && mod.shown) mod.shown();
  requestAnimationFrame(DE.refreshCharts);
  history.replaceState(null, "", "#" + id);
};

DE.start = async function () {
  const tabs = document.getElementById("tabs");
  DE.TABS.forEach(([id, label], i) => tabs.append(DE.h("button", { id: "tabbtn-" + id, role: "tab", onclick: () => DE.show(id) }, DE.h("kbd", {}, i + 1), label)));
  const saved = (k, d) => { try { return localStorage.getItem(k) || d; } catch (e) { return d; } };
  const save = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* private window */ } };
  const setTheme = (t) => { document.documentElement.dataset.theme = t; save("de-theme", t); requestAnimationFrame(DE.refreshCharts); };
  const setPresenter = (on) => { document.documentElement.classList.toggle("presenter", on); document.getElementById("btn-presenter").setAttribute("aria-pressed", on); save("de-presenter", on ? "1" : "0"); setTimeout(DE.refreshCharts, 60); };
  const q = new URLSearchParams(location.search);
  setTheme(q.get("theme") || saved("de-theme", "dark")); setPresenter((q.get("presenter") || saved("de-presenter", "0")) === "1");
  document.getElementById("btn-theme").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  document.getElementById("btn-presenter").onclick = () => setPresenter(!document.documentElement.classList.contains("presenter"));
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key >= "1" && e.key <= "6") DE.show(DE.TABS[+e.key - 1][0]);
    else if (e.key.toLowerCase() === "p") document.getElementById("btn-presenter").click();
    else if (e.key.toLowerCase() === "t") document.getElementById("btn-theme").click();
    else if (e.key === "Escape") document.getElementById("lightbox").hidden = true;
  });
  try {
    DE.info = await DE.api("/api/meta"); DE.meta = DE.info.meta;
  } catch (e) {
    document.getElementById("main").innerHTML = `<div class="card"><h2>The demo could not start</h2><p class="muted">${DE.esc(e.message)}</p></div>`;
    return;
  }
  const sel = document.getElementById("op-select");
  for (const op of Object.keys(DE.info.op_names)) sel.append(DE.h("option", { value: op }, DE.opName(op)));
  sel.onchange = () => DE.set({ op: sel.value });
  const seg = document.getElementById("mode-seg");
  for (const m of Object.keys(DE.meta.modes)) seg.append(DE.h("button", { "data-v": m, title: `${m} = rule '${DE.meta.modes[m]}' on good training scores`, onclick: () => DE.set({ mode: m }) }, m));
  DE.state.model = DE.meta.categories[0];
  DE.set({});
  DE.setStatus(`ONNX CPU · ${DE.info.runtime.threads} threads · no request yet`, "");
  const want = location.hash.slice(1);
  DE.show(DE.TABS.some(([t]) => t === want) ? want : "inspect");
};
