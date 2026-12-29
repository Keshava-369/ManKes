"use strict";
/* The Algorithms screen: every algorithm, the file it needs, its options, a run and its results.
   Loaded after app.js and shares its helpers. */

const A = { list: null, cat: "Regression", id: null, q: "", files: {}, values: {}, results: {} };

const SLOT_NAMES = { data: "Data file", "ratings?": "Ratings of items (optional)", nodes: "Nodes file", edges: "Edges file", "map?": "Your own grid map (optional)" };
const FROM_STEPS = ["table", "text", "sequence", "ratings"];          // inputs the 8-step dataset can serve
const slotKey = (a, slot) => `${a.input}:${slot.replace("?", "")}`;
const acceptFor = (a, slot) => a.input === "images" ? ".zip" : slot.startsWith("map") ? ".txt" : a.input === "text" ? TABLE_TYPES + ",.txt" : TABLE_TYPES;
const four = v => typeof v !== "number" ? esc(v) : Number.isInteger(v) ? num(v) : Math.abs(v) >= 1000 ? num(Math.round(v)) : String(Number(v.toPrecision(4)));

/* ------------------------------------------------------------------ charts */
const SERIES_COLORS = 8;
const seriesColor = i => i < SERIES_COLORS ? `var(--s${i + 1})` : "var(--before)";
const seriesKey = names => `<div class="legend">${names.map(([n, c]) => `<span><i style="background:${c}"></i>${esc(n)}</span>`).join("")}</div>`;
function span(values) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) { if (v === null) continue; if (v < lo) lo = v; if (v > hi) hi = v; }
  if (lo === Infinity) return [0, 1];
  return lo === hi ? [lo - 1, hi + 1] : [lo, hi];
}
const FRAME = { W: 600, H: 370 };
function axes(xlo, xhi, ylo, yhi, xLabel, yLabel) {
  const f = plot(FRAME.W, FRAME.H, { l: 70, r: 18, t: 12, b: 58 }, axisFor(xlo, xhi), axisFor(ylo, yhi), xLabel, yLabel);
  return { x: f.x, y: f.y, grid: f.frame };
}
const chartSvg = (title, body) => svgChart(FRAME.W, FRAME.H, title, body);

function scatterChart(c) {
  let [xlo, xhi] = span(c.x), [ylo, yhi] = span(c.y);
  if (c.diagonal) { xlo = ylo = Math.min(xlo, ylo); xhi = yhi = Math.max(xhi, yhi); }
  const f = axes(xlo, xhi, ylo, yhi, c.xLabel, c.yLabel);
  const groups = c.group ? [...new Set(c.group)].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) : [];
  const colorOf = g => g === "-1" ? "var(--before)" : seriesColor(groups.filter(n => n !== "-1").indexOf(g));
  const dots = c.x.map((v, i) => c.y[i] === null || v === null ? "" :
    `<circle cx="${f.x(v).toFixed(1)}" cy="${f.y(c.y[i]).toFixed(1)}" r="4" fill="${c.group ? colorOf(c.group[i]) : "var(--s1)"}" fill-opacity=".7" data-tip="${c.group ? esc(c.group[i]) + "\n" : ""}${compact(v)}, ${compact(c.y[i])}"/>`).join("");
  const line = c.diagonal ? `<line x1="${f.x(xlo)}" y1="${f.y(ylo)}" x2="${f.x(xhi)}" y2="${f.y(yhi)}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="6 4"/>` : "";
  const shown = groups.slice(0, SERIES_COLORS + 1).map(g => [g === "-1" ? "no group" : g, colorOf(g)]);
  return (groups.length > 1 ? seriesKey(shown) : "") + chartSvg(c.title, f.grid + line + dots);
}
function lineSeries(c) {
  const [xlo, xhi] = span(c.series.flatMap(s => s.points.map(p => p[0])));
  const [ylo, yhi] = span(c.series.flatMap(s => s.points.map(p => p[1])));
  const f = axes(xlo, xhi, ylo, yhi, c.xLabel, c.yLabel);
  const body = c.series.map((s, i) => {
    const pts = s.points.filter(p => p[1] !== null), every = Math.max(1, Math.ceil(pts.length / 120));
    return `<path d="M${pts.map(p => `${f.x(p[0]).toFixed(1)},${f.y(p[1]).toFixed(1)}`).join(" L")}" fill="none" stroke="${seriesColor(i)}" stroke-width="2" stroke-linejoin="round"/>` +
      pts.filter((_, j) => j % every === 0).map(p => `<circle cx="${f.x(p[0]).toFixed(1)}" cy="${f.y(p[1]).toFixed(1)}" r="6" fill="transparent" data-tip="${esc(s.name)}\n${compact(p[0])}: ${compact(p[1])}"/>`).join("");
  }).join("");
  return (c.series.length > 1 ? seriesKey(c.series.map((s, i) => [s.name, seriesColor(i)])) : "") + chartSvg(c.title, f.grid + body);
}
const barChart = c => rankBars(c.labels.map((l, i) => ({ column: l, value: c.values[i] ?? 0 })), four);
const CHART = { scatter: scatterChart, lines: lineSeries, bars: barChart };

function resultHtml(r) {
  return `<h2>Results: ${esc(r.algorithm)}</h2>
    <div class="grid4">${r.metrics.map(m => stat(esc(m.label), m.value === null ? "–" : four(m.value), esc(m.note))).join("")}</div>
    ${r.notes.map(n => `<div class="card small warn">${esc(n)}</div>`).join("")}
    ${r.charts.length ? `<div class="grid2">${r.charts.map(c => `<div class="card"><h3>${esc(c.title)}</h3>${CHART[c.type](c)}</div>`).join("")}</div>` : ""}
    ${r.tables.map(t => `<div class="card"><h3>${esc(t.title)}</h3>${table(t.columns, t.rows)}${t.total > t.rows.length ? `<p class="small muted">First ${num(t.rows.length)} of ${num(t.total)} rows. The files in the folder have all of them.</p>` : ""}</div>`).join("")}
    <div class="card stack"><div class="row"><h2 style="margin:0">Exported files</h2><span class="grow"></span><button class="btn soft" id="algoFolder">Open folder</button></div>
      <div class="chips">${r.files.map(f => `<span class="chip">${esc(f)}</span>`).join("")}</div>
      <p class="small muted">Saved in ${esc(r.folder)}. “python run.py” in that folder repeats this run. Took ${four(r.seconds)} seconds on ${esc(r.device || "CPU")}.</p></div>`;
}

/* ------------------------------------------------------------------ the form */
const fileFor = (a, slot) => {
  const f = A.files[slotKey(a, slot)];
  return f && (!f.current || f.current === S.data) ? f : null;
};
const columnsFor = a => (fileFor(a, a.files.includes("nodes") ? "nodes" : a.files[0]) || {}).columns || [];
function field(a, p) {
  const saved = (A.values[a.id] || {})[p.key], v = saved ?? p.default ?? "";
  const attr = `data-p="${p.key}"`;
  if (p.kind === "column") {
    const cols = columnsFor(a);
    return `<label>${esc(p.label)}<select ${attr}><option value="">${cols.length ? "(not chosen)" : "(pick a file first)"}</option>${cols.map(c => `<option ${c.name === v ? "selected" : ""}>${esc(c.name)}</option>`).join("")}</select></label>`;
  }
  if (p.kind === "columns") {
    const cols = columnsFor(a), on = Array.isArray(saved) ? saved : [];
    return `<details class="span2"><summary>${esc(p.label)}${on.length ? ` · ${on.length} chosen` : ""}</summary><div class="picks">${cols.length ? cols.map(c => `<label class="check"><input type="checkbox" data-many="${p.key}" value="${esc(c.name)}" ${on.includes(c.name) ? "checked" : ""}>${esc(c.name)}</label>`).join("") : '<span class="muted">Pick a file first.</span>'}</div></details>`;
  }
  if (p.kind === "choice") return `<label>${esc(p.label)}<select ${attr}>${p.choices.map(c => `<option ${String(c) === String(v) ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>`;
  if (p.kind === "bool") return `<label class="check"><input type="checkbox" ${attr} ${v === true || v === "true" ? "checked" : ""}>${esc(p.label)}</label>`;
  if (p.kind === "text") return `<label>${esc(p.label)}<input type="text" ${attr} value="${esc(v)}"></label>`;
  return `<label>${esc(p.label)}<input type="number" ${attr} value="${esc(v)}" step="${p.kind === "int" ? 1 : "any"}" ${p.low === null ? "" : `min="${p.low}"`} ${p.high === null ? "" : `max="${p.high}"`}></label>`;
}
function detail(a) {
  if (!a) return '<div class="card muted">Pick an algorithm above.</div>';
  const ready = !a.missing.length && a.files.every(s => s.endsWith("?") || fileFor(a, s));
  const slots = a.files.map(slot => {
    const f = fileFor(a, slot);
    return `<div class="slot"><div><b>${esc(SLOT_NAMES[slot] || slot)}</b><span class="small muted">${f ? esc(f.name) + " · " + esc(f.note) : "Nothing chosen"}</span></div><span class="grow"></span>
      ${S.data && FROM_STEPS.includes(a.input) && slot === "data" ? `<button class="btn soft" data-current="${slot}">Use my cleaned data</button>` : ""}
      <button class="btn soft" data-pick="${slot}">${f ? "Change file" : "Choose file"}</button>
      <input type="file" hidden data-file="${slot}" accept="${acceptFor(a, slot)}"></div>`;
  }).join("");
  return `<div class="card stack" id="algoDetail">
      <div class="row"><h2 style="margin:0">${esc(a.name)}</h2><span class="tag">${esc(a.category)}</span></div>
      <p class="muted" style="margin:0">${esc(a.note)}</p>
      <p class="small" style="margin:0"><b>Input it needs:</b> ${esc(a.needs)}</p>
      ${a.missing.length ? `<div class="card small warn">Not available in this copy: it needs ${esc(a.missing.join(", "))}. Install requirements-algorithms.txt and build the app again.</div>` : ""}
      ${slots}
      <div class="picks params">${a.params.map(p => field(a, p)).join("")}</div>
      <div class="row end"><button class="btn" id="algoRun" ${ready ? "" : "disabled"}>Run ${esc(a.name)}</button></div>
    </div>
    ${A.results[a.id] ? resultHtml(A.results[a.id]) : ""}`;
}

VIEWS.algos = v => {
  v.innerHTML = head("Algorithms", "Run any method on your own file. Each run saves its results, the model and a run.py in one folder.") +
    '<div class="stack"><div class="card muted" id="algoLoading">Loading the list…</div></div>';
  const paint = () => {
    if (current !== "algos" || !A.list) return;
    const { categories, items } = A.list, q = A.q.trim().toLowerCase();
    const shown = items.filter(a => q ? (a.name + " " + a.category).toLowerCase().includes(q) : a.category === A.cat);
    const chosen = items.find(a => a.id === A.id);
    const top = v.scrollTop;
    $(".stack", v).innerHTML = `<div class="card stack">
        <input type="search" id="algoSearch" placeholder="Search ${items.length} algorithms" value="${esc(A.q)}" aria-label="Search algorithms">
        <div class="chips cats">${categories.map(c => `<button class="chip ${!q && c === A.cat ? "on" : ""}" data-cat="${esc(c)}">${esc(c)}</button>`).join("")}</div>
        <div class="algos">${shown.map(a => `<button class="algo ${a.id === A.id ? "on" : ""}" data-id="${a.id}" aria-pressed="${a.id === A.id}"><span>${esc(a.name)}</span>${a.missing.length ? '<small class="warn">needs install</small>' : ""}</button>`).join("") || '<span class="muted">No algorithm matches.</span>'}</div>
      </div>${detail(chosen)}`;
    v.scrollTop = top;
    const search = $("#algoSearch", v);
    search.oninput = () => { A.q = search.value; paint(); const s = $("#algoSearch", v); s.focus(); s.setSelectionRange(s.value.length, s.value.length); };
    $$("[data-cat]", v).forEach(b => b.onclick = () => { A.cat = b.dataset.cat; A.q = ""; A.id = null; paint(); });
    $$("[data-id]", v).forEach(b => b.onclick = () => { A.id = b.dataset.id; paint(); $("#algoDetail", v)?.scrollIntoView({ behavior: "smooth", block: "nearest" }); });
    if (chosen) wire(chosen);
  };
  const keep = a => {
    const values = A.values[a.id] = A.values[a.id] || {};
    $$("[data-p]", v).forEach(i => values[i.dataset.p] = i.type === "checkbox" ? i.checked : i.value);
    a.params.filter(p => p.kind === "columns").forEach(p => values[p.key] = $$(`[data-many="${p.key}"]:checked`, v).map(i => i.value));
    return values;
  };
  const wire = a => {
    $$("[data-p], [data-many]", v).forEach(i => i.onchange = () => keep(a));
    $$("[data-pick]", v).forEach(b => b.onclick = () => $(`[data-file="${b.dataset.pick}"]`, v).click());
    $$("[data-file]", v).forEach(input => input.onchange = guard(async () => {
      const file = input.files[0], slot = input.dataset.file;
      if (!file) return;
      keep(a);
      const q = `?name=${encodeURIComponent(file.name)}&kind=${a.input}&slot=${slot.replace("?", "")}`;
      A.files[slotKey(a, slot)] = await job("algo-add", file, { raw: true, query: q });
      paint();
    }));
    $$("[data-current]", v).forEach(b => b.onclick = guard(async () => {
      keep(a);
      const data = S.data, f = await job("algo-current");
      A.files[slotKey(a, b.dataset.current)] = { ...f, current: data };
      paint();
    }));
    $("#algoRun", v).onclick = guard(async () => {
      const options = { ...keep(a) }, files = {};
      for (const slot of a.files) { const f = fileFor(a, slot); if (f) files[slot.replace("?", "")] = f.token; }
      delete A.results[a.id];
      paint();
      A.results[a.id] = await job("algo-run", { id: a.id, files, options });
      if (current === "algos" && A.id === a.id) { paint(); $("#algoDetail", v).nextElementSibling?.scrollIntoView({ behavior: "smooth" }); }
    });
    if ($("#algoFolder", v)) $("#algoFolder", v).onclick = guard(() => api("open-folder", { which: "algorithm" }));
  };
  if (A.list) paint();
  else guard(async () => { A.list = await api("algo-list"); paint(); })();
};
