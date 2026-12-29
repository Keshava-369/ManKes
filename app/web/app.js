"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const TOKEN = $('meta[name=token]').content;
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const num = v => Number(v).toLocaleString();

const TABLE_TYPES = ".csv,.tsv,.txt,.xlsx,.xlsm,.xls,.ods,.json,.jsonl,.xml,.parquet,.feather,.db,.sqlite,.sqlite3,.gz,.zip";
const STEPS = [["data", "Data"], ["algo", "Algorithm"], ["filter", "Filter"], ["repair", "AI repair"],
  ["prepare", "Preprocess"], ["recheck", "Recheck"], ["visual", "Visualise"], ["suggest", "Suggest & export"]];
let meta, S, current = "data";
function freshState() {
  return { data: null, task: "Regression", target: "", algo: "Let the app decide", configured: false,
    plan: {}, result: {}, checks: null, visuals: null, bench: null, model: null, exported: null };
}
S = freshState();

/* ------------------------------------------------------------------ server */
async function api(name, body, opts = {}) {
  const r = await fetch("/api/" + name + (opts.query || ""), { method: "POST", signal: opts.signal,
    headers: { "X-Token": TOKEN, ...(opts.raw ? {} : { "Content-Type": "application/json" }) },
    body: opts.raw ? body : JSON.stringify(body || {}) });
  const data = await r.json();
  if (!r.ok || data.error) throw new Error(data.error || "Request failed");
  return data;
}

/* ------------------------------------------------------------- tasks, cancel */
class Cancelled extends Error {
  constructor(partial) { super("Cancelled"); this.partial = partial || {}; }
}
let running = null;   // the task on screen
function newRun() {
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
  running = { id, ctrl: new AbortController(), asked: false, partial: {} };
  $("#cancel").disabled = false; $("#cancel").textContent = "Cancel";
  return running;
}
async function cancelRun() {
  const run = running;
  if (!run || run.asked) return;
  run.asked = true;
  $("#cancel").disabled = true; $("#cancel").textContent = "Cancelling…";
  try {
    const out = await api("cancel", { job: run.id });
    if (out.cancelled) { Object.assign(run.partial, out.partial); run.ctrl.abort(); }   // abort stops an upload
    else run.asked = false;                                                             // it had already finished
  } catch (e) { run.asked = false; $("#cancel").disabled = false; $("#cancel").textContent = "Cancel"; toast(e.message, true); }
}
async function job(name, body, opts = {}, run = newRun()) {
  busy(true, "Starting", .02);
  try {
    const sent = opts.raw ? body : { ...(body || {}), job: run.id };
    const query = opts.raw ? opts.query + "&job=" + run.id : opts.query;
    const { job: id } = await api(name, sent, { ...opts, query, signal: run.ctrl.signal });
    for (let wait = 30; ; wait = Math.min(200, wait * 1.5)) {      // quick steps answer at once
      const j = await (await fetch("/api/job/" + id, { headers: { "X-Token": TOKEN } })).json();
      if (j.done) {
        if (j.cancelled) throw new Cancelled({ ...run.partial, ...j.partial });
        if (j.error) throw new Error(j.error);
        return j.result;
      }
      busy(true, j.message, j.progress);
      await new Promise(r => setTimeout(r, wait));
    }
  } catch (e) {
    if (run.asked && e.name === "AbortError") throw new Cancelled(run.partial);
    throw e;
  } finally { busy(false); }
}
function busy(on, msg, p) {
  $("#busy").hidden = !on; document.body.classList.toggle("working", on);
  if (on) { $("#busyMsg").textContent = running?.asked ? "Cancelling…" : msg; $("#busyBar").style.width = Math.round(p * 100) + "%"; }
}
function afterCancel() {
  toast("Cancelled. Your data and finished steps are kept.");
  if (["media", "convert", "algos"].includes(current)) return go(current);
  const done = STEPS.map(s => s[0]).filter(k => finished(k) && unlocked(k));
  go(done.length ? done[done.length - 1] : "data");
}
let toastTimer;
function toast(text, error) {
  const t = $("#toast"); t.textContent = text; t.className = error ? "error" : ""; t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.hidden = true, error ? 8000 : 3500);
}
const guard = fn => async (...a) => {
  try { await fn(...a); } catch (e) { if (e instanceof Cancelled) afterCancel(); else toast(e.message, true); }
};

/* -------------------------------------------------------------- navigation */
function unlocked(k) {
  return { data: true, media: true, convert: true, algos: true, algo: !!S.data, filter: S.configured, repair: !!S.result.filter, prepare: !!S.result.repair,
    recheck: !!S.result.prepare, visual: !!S.result.prepare, suggest: !!S.result.prepare }[k];
}
function finished(k) {
  return { data: !!S.data, algo: S.configured, filter: !!S.result.filter, repair: !!S.result.repair,
    prepare: !!S.result.prepare, recheck: !!S.checks, visual: !!S.visuals, suggest: !!S.bench }[k];
}
function paintNav() {
  $$("#nav button").forEach((b, i) => {
    const k = STEPS[i][0];
    b.disabled = !unlocked(k); b.className = (k === current ? "on " : "") + (finished(k) ? "done" : "");
    b.querySelector("i").textContent = finished(k) && k !== current ? "✓" : i + 1;
    b.setAttribute("aria-current", k === current ? "step" : "false");
  });
  $$("#tools button").forEach(b => { b.className = b.dataset.k === current ? "on" : ""; });
  const at = STEPS.findIndex(s => s[0] === current);
  $("#kicker").textContent = at < 0 ? "More tools" : `Step ${at + 1} of ${STEPS.length}`;
  $("#crumb").textContent = at < 0 ? ({ media: "Images, audio and video", convert: "File converter", algos: "Algorithms" })[current] : STEPS[at][1];
  $$("#stepline i").forEach((bar, i) => bar.className = i === at ? "on" : finished(STEPS[i][0]) ? "done" : "");
  const chip = $("#datachip");
  chip.hidden = !S.data;
  if (S.data) { $("b", chip).textContent = S.data.name; $("span", chip).textContent = `${num(S.data.rows)} rows · ${S.data.cols} columns`; }
  const last = S.result.prepare || S.result.repair || S.result.filter;
  $("#meter").hidden = !last;
  if (last) { $("#meterNow").textContent = Math.round(last.score); $("#meterBar").style.width = last.score + "%"; }
}
function go(k) {
  if (!unlocked(k)) return;
  current = k; $("#tip").hidden = true; paintNav();
  const v = $("#view"); v.style.animation = "none"; void v.offsetWidth; v.style.animation = "";
  v.scrollTop = 0; v.innerHTML = ""; VIEWS[k](v);
}
const head = (title, text) => `<div class="head"><h1>${title}</h1><p class="muted">${text}</p></div>`;
const table = (cols, rows) => `<div class="scroll"><table><thead><tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${
  rows.map(r => `<tr>${r.map(x => `<td>${x === null ? '<span class="muted">empty</span>' : esc(x)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;

/* ------------------------------------------------------------- reset, theme */
function resetAll() {
  if (!$("#busy").hidden) return toast("Please wait: a step is still running.", true);
  S = freshState(); go("data");
  api("reset").catch(e => toast(e.message, true));
}
const SUN = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const MOON = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10Z"/></svg>';
function paintTheme() {
  const dark = document.documentElement.dataset.theme === "dark", b = $("#theme");
  b.innerHTML = dark ? SUN : MOON;
  b.title = dark ? "Switch to pale white theme" : "Switch to dark theme"; b.setAttribute("aria-label", b.title);
}

/* ------------------------------------------------------------------- views */
const VIEWS = {};

VIEWS.data = v => {
  const d = S.data;
  v.innerHTML = head("Bring in your data", "CSV, TSV, Excel, JSON, XML, ODS, SQLite, Parquet, ZIP and more, up to 1 GB. Everything is processed on this computer.") + `
  <div class="stack">
    <div class="card dropzone ${d ? "compact" : ""}" id="drop" tabindex="0" role="button">
      <h2>${d ? "Drop another file to replace this one" : "Drop a dataset here"}</h2>
      <p class="muted">or click to browse</p><p class="small muted">${esc(meta.limits.data)}</p><input type="file" id="file" hidden accept="${TABLE_TYPES}">
    </div>
    ${d ? `<div class="card"><div class="row"><h2>${esc(d.name)}</h2><span class="grow"></span><button class="btn" id="next">Choose algorithm →</button></div>
      <p class="muted">${num(d.rows)} rows · ${d.cols} columns · ${d.size_mb} MB</p>
      ${d.note ? `<p class="small warn">${esc(d.note)}</p>` : ""}
      <div class="chips" style="margin-bottom:12px">${d.columns.map(c => `<span class="chip">${esc(c.name)} · ${esc(c.kind.replace("_", " as "))}${c.missing ? ` · ${c.missing}% empty` : ""}</span>`).join("")}</div>
      ${table(d.columns.map(c => c.name), d.preview)}</div>` : ""}
  </div>`;
  const drop = $("#drop", v), input = $("#file", v);
  drop.onclick = () => input.click();
  drop.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  const load = guard(async file => {
    if (!file) return;
    const data = await job("upload", file, { raw: true, query: "?name=" + encodeURIComponent(file.name) });
    S = freshState(); S.data = data; go("data");
  });
  drop.ondrop = e => { e.preventDefault(); load(e.dataTransfer.files[0]); };
  input.onchange = () => load(input.files[0]);
  if ($("#next", v)) $("#next", v).onclick = () => go("algo");
};

VIEWS.algo = v => {
  const cols = S.data.columns.map(c => c.name);
  if (!cols.includes(S.target)) S.target = cols[cols.length - 1];
  const list = meta.algorithms[S.task];
  if (!list.some(a => a.name === S.algo)) S.algo = list[0].name;
  const needs = !meta.no_target.includes(S.task);
  v.innerHTML = head("What will you train?", "Every later step is shaped around this choice. Not sure? Let the app decide.") + `
  <div class="stack">
    <div class="tasks">${meta.tasks.map(t => `<button class="card task ${t === S.task ? "on" : ""}" aria-pressed="${t === S.task}" data-t="${esc(t)}">${esc(t)}</button>`).join("")}</div>
    <div class="card stack">
      <div class="grid2">
        <label>Algorithm<select id="algo">${list.map(a => `<option ${a.name === S.algo ? "selected" : ""}>${esc(a.name)}</option>`).join("")}</select></label>
        ${needs ? `<label>Target column (what you want to predict)<select id="target">${cols.map(c => `<option ${c === S.target ? "selected" : ""}>${esc(c)}</option>`).join("")}</select></label>` : '<p class="muted">This task has no target column.</p>'}
      </div>
      <p class="muted" id="note">${esc(list.find(a => a.name === S.algo).note)}</p>
      <div class="row end">
        <button class="btn soft" id="auto" data-tip="Filter, repair, preprocess and re-check with the recommended choices">Autopilot: do it all</button>
        <button class="btn" id="next">Continue step by step →</button>
      </div>
    </div>
  </div>`;
  $$(".task", v).forEach(b => b.onclick = () => { S.task = b.dataset.t; go("algo"); });
  $("#algo", v).onchange = e => { S.algo = e.target.value; $("#note", v).textContent = list.find(a => a.name === S.algo).note; };
  if (needs) $("#target", v).onchange = e => S.target = e.target.value;
  const configure = async () => {
    await api("configure", { task: S.task, target: S.target, algorithm: S.algo });
    Object.assign(S, { configured: true, plan: {}, result: {}, checks: null, visuals: null, bench: null, model: null, exported: null, combo: null, comboOpts: null });
  };
  $("#next", v).onclick = guard(async () => { await configure(); go("filter"); });
  $("#auto", v).onclick = guard(async () => {
    await configure();
    try { S.checks = await job("autopilot"); }
    catch (e) {   // stages that had finished before Cancel stay finished
      for (const [s, score] of Object.entries(e.partial || {})) S.result[s] = { score, auto: true };
      throw e;
    }
    for (const s of ["filter", "repair", "prepare"]) S.result[s] = { score: S.checks.score, auto: true };
    go("recheck");
  });
};

const STAGE = {
  filter: ["Filter the dataset", "Removes duplicate rows, ID and constant columns, copied columns and data leakage, and fixes wrong types.", "repair"],
  repair: ["AI repair", "Handles outliers with the IQR rule and fills every missing value. The AI proposes, you approve, Python runs it here.", "prepare"],
  prepare: ["Preprocess for your algorithm", "Dates, text and categories become numbers, with scaling where the algorithm needs it.", "recheck"],
};
["filter", "repair", "prepare"].forEach(stage => VIEWS[stage] = v => {
  const [title, text, next] = STAGE[stage];
  const paint = () => {
    const plan = S.plan[stage], res = S.result[stage];
    v.innerHTML = head(title, text) + '<div class="stack"></div>';
    const box = $(".stack", v);
    if (plan) {
      if (plan.warnings.length) box.insertAdjacentHTML("beforeend", `<div class="card warn">${plan.warnings.map(esc).join("<br>")}</div>`);
      if (plan.notes) box.insertAdjacentHTML("beforeend", `<div class="card"><b>AI notes</b><br>${esc(plan.notes)}</div>`);
      box.insertAdjacentHTML("beforeend", plan.actions.length ? plan.actions.map(a => `
        <label class="card step check"><input type="checkbox" value="${esc(a.id)}" ${a.selected ? "checked" : ""}>
          <div><b>${esc(a.title)}</b><span>${esc(a.reason)}</span></div>
          <span class="tag ${a.source === "ai" ? "ai" : ""}">${a.source === "ai" ? "AI" : "Built-in"}</span>
          ${a.risk !== "low" ? '<span class="tag check">Check this</span>' : ""}</label>`).join("")
        : '<div class="card">Nothing needs changing here. Apply to save this step and move on.</div>');
      box.insertAdjacentHTML("beforeend", `<div class="row"><button class="btn" id="apply">Apply & save changes</button><button class="btn soft" id="replan">Suggest again</button></div>`);
    } else if (!res) box.innerHTML = '<div class="card">Looking at your data…</div>';
    if (res && !res.auto) box.insertAdjacentHTML("beforeend", `<div class="card stack">
        <h2>Saved as ${esc(res.file)}</h2>
        <div class="row"><span class="chip">${num(res.rows)} rows</span><span class="chip">${res.cols} columns</span><span class="chip">Quality ${Math.round(res.score_before)} → ${Math.round(res.score)}</span></div>
        ${res.log.map(l => `<div class="small">✓ <b>${esc(l.title)}</b> <span class="muted">${esc(l.detail)}</span></div>`).join("")}
        ${table(res.columns, res.preview)}
        <div class="row end"><button class="btn soft" id="folder">Open folder</button><button class="btn" id="next">Next step →</button></div></div>`);
    if (res && res.auto) box.insertAdjacentHTML("beforeend", `<div class="card">Autopilot already ran and saved this step. Use “Suggest again” to redo it by hand. <div class="row end"><button class="btn soft" id="replan">Suggest again</button></div></div>`);
    if ($("#replan", v)) $("#replan", v).onclick = fetchPlan;
    if ($("#folder", v)) $("#folder", v).onclick = guard(() => api("open-folder"));
    if ($("#next", v)) $("#next", v).onclick = () => go(next);
    if ($("#apply", v)) $("#apply", v).onclick = guard(async () => {
      const ids = $$("input[type=checkbox]:checked", v).map(i => i.value);
      plan.actions.forEach(a => a.selected = ids.includes(a.id));
      const out = await job("apply", { stage, ids });
      const order = ["filter", "repair", "prepare"];
      order.slice(order.indexOf(stage) + 1).forEach(s => { delete S.result[s]; delete S.plan[s]; });
      S.result[stage] = out; S.checks = S.visuals = S.bench = S.model = S.exported = S.combo = S.comboOpts = null;
      paint(); paintNav(); $("#next", v).scrollIntoView({ behavior: "smooth", block: "end" });
    });
  };
  const fetchPlan = guard(async () => { S.plan[stage] = await job("plan", { stage }); if (S.result[stage]?.auto) delete S.result[stage].auto, delete S.result[stage]; if (current === stage) { paint(); paintNav(); } });
  paint();
  if (!S.plan[stage] && !S.result[stage]) fetchPlan();
});

VIEWS.recheck = v => {
  const paint = () => {
    const c = S.checks;
    v.innerHTML = head("Recheck every change", "Independent checks on the saved file, ending with a real training run.") + (c ? `
    <div class="stack">
      <div class="card verdict"><div class="orb ${c.ready ? "" : "no"}">${c.ready ? "✓" : "!"}</div><div>
        <h2>${c.ready ? "Ready for machine learning" : "Not ready yet"}</h2>
        <div class="muted">Quality ${Math.round(c.score_before)} → <b>${Math.round(c.score)}</b>. ${c.ready ? "Load it, split it, fit your model." : "Go back and tick the steps that fix the red items."}</div>
        <div class="small muted">${esc(meta.limits.score)}</div></div></div>
      ${c.ai ? `<div class="card small ${c.ai.warnings.length ? "warn" : "muted"}">${c.ai.warnings.length ? c.ai.warnings.map(esc).join("<br>") : c.ai.used.length ? "The AI planned: " + c.ai.used.map(s => s === "repair" ? "AI repair" : "Preprocess").join(" and ") + "." : "No AI is connected, so built-in rules planned every step."}</div>` : ""}
      <div class="grid2">${c.items.map(i => `<div class="card step"><b class="${i.ok ? "ok" : i.level === "warn" ? "warn" : "no"}">${i.ok ? "✓" : "!"}</b><div><b>${esc(i.name)}</b><span>${esc(i.detail)}</span></div></div>`).join("")}</div>
      ${c.audit ? `<div class="card stack"><h3>Deeper audit of rows and labels</h3>
        ${c.audit.findings.map(a => `<div class="step"><b class="${a.ok ? "ok" : "warn"}">${a.ok ? "✓" : "!"}</b><div><b>${esc(a.title)}</b><span>${esc(a.detail)}</span></div></div>`).join("")}
        ${c.audit.flagged ? `<div class="row"><button class="btn soft" id="flagged">Show the ${num(c.audit.flagged)} flagged row(s)</button><span class="small muted">Nothing is deleted. Export saves them as rows_to_check.</span></div><div id="flaggedBox"></div>` : ""}
        <p class="small muted">${esc(c.audit.not_covered)}</p></div>` : ""}
      <div class="row end"><button class="btn" id="next">See the charts →</button></div>
    </div>` : "");
    if (c) $("#next", v).onclick = () => go("visual");
    if ($("#flagged", v)) $("#flagged", v).onclick = guard(async () => {
      const f = await api("flagged-rows");
      $("#flaggedBox", v).innerHTML = table(f.columns, f.rows) + (f.total > f.rows.length ? `<p class="small muted">First ${f.rows.length} of ${num(f.total)} rows.</p>` : "");
    });
  };
  paint();
  if (!S.checks) guard(async () => { S.checks = await job("recheck"); if (current === "recheck") { paint(); paintNav(); } })();
};

/* ------------------------------------------------------------------ charts */
const key = items => `<div class="legend">${items.map(([c, t]) => `<span><i style="background:var(--${c})"></i>${t}</span>`).join("")}</div>`;
const legend = key([["before", "Before"], ["after", "After"]]);
const short = (s, n = 22) => s.length > n ? s.slice(0, n - 1) + "…" : s;
const compact = v => { const a = Math.abs(v); return a >= 1e9 ? (v / 1e9).toFixed(1) + "B" : a >= 1e6 ? (v / 1e6).toFixed(1) + "M" : a >= 1e3 ? (v / 1e3).toFixed(0) + "k" : String(Number(v.toPrecision(3))); };
const stat = (label, value, note) => `<div class="card stat"><small>${label}</small><b>${value}</b><span>${note || "&nbsp;"}</span></div>`;

// Shared plot area: gridlines, tick labels and axis titles. All charts are plain SVG.
function plot(W, H, box, xs, ys, xTitle, yTitle) {
  const { l, r, t, b } = box;
  const x = v => l + (v - xs.lo) / (xs.hi - xs.lo || 1) * (W - l - r), y = v => H - b - (v - ys.lo) / (ys.hi - ys.lo || 1) * (H - t - b);
  const rows = ys.ticks.map(v => `<line class="gridline" x1="${l}" x2="${W - r}" y1="${y(v)}" y2="${y(v)}"/><text x="${l - 10}" y="${y(v) + 4}" text-anchor="end">${ys.fmt(v)}</text>`).join("");
  const cols = (xs.ticks || []).map((v, i, all) => `<text x="${x(v)}" y="${H - b + 22}" text-anchor="${i === 0 ? "start" : i === all.length - 1 ? "end" : "middle"}">${xs.fmt(v)}</text>`).join("");
  const titles = (xTitle ? `<text class="axis" x="${(l + W - r) / 2}" y="${H - 6}" text-anchor="middle">${esc(xTitle)}</text>` : "") +
    (yTitle ? `<text class="axis" x="14" y="${(t + H - b) / 2}" text-anchor="middle" transform="rotate(-90 14 ${(t + H - b) / 2})">${esc(yTitle)}</text>` : "");
  return { x, y, frame: rows + `<line class="baseline" x1="${l}" x2="${W - r}" y1="${H - b}" y2="${H - b}"/>` + cols + titles };
}
const ticks = (lo, hi, n = 4) => Array.from({ length: n + 1 }, (_, i) => lo + (hi - lo) * i / n);
// Tick labels that never repeat: short forms (12k) only when they stay distinct.
function tickFmt(values) {
  const step = Math.abs(values[1] - values[0]) || 1, big = Math.max(...values.map(Math.abs)) >= 1e4;
  if (big && new Set(values.map(compact)).size === values.length) return compact;
  const d = step >= 1 ? 0 : Math.min(4, Math.ceil(-Math.log10(step)) + 1);
  return v => big ? v.toLocaleString(undefined, { maximumFractionDigits: d }) : v.toFixed(d);
}
const axisFor = (lo, hi) => { const t = ticks(lo, hi); return { lo, hi, ticks: t, fmt: tickFmt(t) }; };
// Round steps (1, 2, 2.5, 5) for axes that start at zero.
function niceAxis(max, n = 4) {
  const raw = max / n, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].find(m => m * mag >= raw) * mag;
  return { lo: 0, hi: step * n, ticks: ticks(0, step * n, n) };
}
const svgChart = (W, H, label, body, style = "") => `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" style="${style}" role="img" aria-label="${esc(label)}">${body}</svg>`;

function gauge(score, before) {
  const cx = 180, cy = 168, R = 132, from = 210, sweep = 240;       // an open ring, 240 degrees
  const at = (v, r = R) => { const a = (from - sweep * Math.max(0, Math.min(100, v)) / 100) * Math.PI / 180; return [cx + r * Math.cos(a), cy - r * Math.sin(a)]; };
  const arc = v => { const [x0, y0] = at(0), [x1, y1] = at(v); return `M${x0.toFixed(1)} ${y0.toFixed(1)}A${R} ${R} 0 ${sweep * v / 100 > 180 ? 1 : 0} 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`; };
  const ring = (d, color) => `<path d="${d}" fill="none" stroke="var(--${color})" stroke-width="22" stroke-linecap="round"/>`;
  const [bx0, by0] = at(before, R - 17), [bx1, by1] = at(before, R + 17);
  const gain = Math.round(score - before);
  return svgChart(360, 276, `Quality score ${Math.round(score)} of 100, was ${Math.round(before)}`,
    ring(arc(100), "soft") + ring(arc(Math.max(score, .5)), "after") +
    `<line x1="${bx0}" y1="${by0}" x2="${bx1}" y2="${by1}" stroke="var(--ink)" stroke-width="3" stroke-linecap="round" data-tip="Before: ${Math.round(before)}"/>
     <text class="hero" x="${cx}" y="${cy + 8}" text-anchor="middle">${Math.round(score)}</text>
     <text class="axis" x="${cx}" y="${cy + 34}" text-anchor="middle">out of 100</text>
     <text x="${cx}" y="${cy + 62}" text-anchor="middle">was ${Math.round(before)} · ${gain >= 0 ? "+" : ""}${gain} points</text>
     <text x="${at(0)[0]}" y="${at(0)[1] + 30}" text-anchor="middle">0</text><text x="${at(100)[0]}" y="${at(100)[1] + 30}" text-anchor="middle">100</text>`,
    "max-width:380px;margin:auto");
}
function lineChart(points, label) {
  const W = 640, H = 320, n = points.length;
  const low = Math.max(0, Math.floor((Math.min(...points.map(p => p.score)) - 10) / 10) * 10);
  const f = plot(W, H, { l: 62, r: 24, t: 30, b: 44 }, { lo: -.35, hi: n - 1 + .35, fmt: String },
    { lo: low, hi: 100, ticks: ticks(low, 100), fmt: v => Math.round(v) }, "", "Quality score");
  const path = points.map((p, i) => `${f.x(i)},${f.y(p.score)}`).join(" L"), base = H - 44;
  return svgChart(W, H, label, `<defs><linearGradient id="fade" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--after)" stop-opacity=".20"/><stop offset="1" stop-color="var(--after)" stop-opacity="0"/></linearGradient></defs>
    ${f.frame}<path d="M${path} L${f.x(n - 1)},${base} L${f.x(0)},${base}Z" fill="url(#fade)"/><path d="M${path}" fill="none" stroke="var(--after)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
    ${points.map((p, i) => `<circle cx="${f.x(i)}" cy="${f.y(p.score)}" r="6" fill="var(--card)" stroke="var(--after)" stroke-width="3" data-tip="${esc(p.name)}\nScore ${Math.round(p.score)}"/>
      <text class="val" x="${f.x(i)}" y="${f.y(p.score) - 14}" text-anchor="middle">${Math.round(p.score)}</text><text x="${f.x(i)}" y="${H - 20}" text-anchor="middle">${esc(p.name)}</text>`).join("")}`);
}
function histogram(h) {
  // before = grey columns, after = a blue outline on top of them, so both shapes stay readable
  const W = 560, H = 300, n = h.before.length, step = (h.hi - h.lo) / n, share = niceAxis(Math.max(...h.before, ...h.after) || 1);
  const f = plot(W, H, { l: 66, r: 16, t: 14, b: 56 }, axisFor(h.lo, h.hi),
    { ...share, fmt: v => +(v * 100).toFixed(2) + "%" }, h.column, "Share of rows");
  const w = f.x(h.lo + step) - f.x(h.lo), base = f.y(0);
  const columns = h.before.map((v, i) => `<rect x="${f.x(h.lo + i * step) + 1}" y="${f.y(v)}" width="${Math.max(1, w - 2)}" height="${base - f.y(v)}" rx="2" fill="var(--before)" fill-opacity=".75"/>`).join("");
  const outline = `M${f.x(h.lo)},${base} ` + h.after.map((v, i) => `L${f.x(h.lo + i * step)},${f.y(v)} L${f.x(h.lo + (i + 1) * step)},${f.y(v)}`).join(" ") + ` L${f.x(h.hi)},${base}`;
  const hover = h.before.map((v, i) => `<rect x="${f.x(h.lo + i * step)}" y="14" width="${w}" height="${base - 14}" fill="transparent" data-tip="${compact(h.lo + i * step)} to ${compact(h.lo + (i + 1) * step)}\nBefore ${(v * 100).toFixed(1)}%\nAfter ${(h.after[i] * 100).toFixed(1)}%"/>`).join("");
  return svgChart(W, H, `Distribution of ${h.column} before and after`,
    f.frame + columns + `<path d="${outline}" fill="var(--after)" fill-opacity=".14" stroke="var(--after)" stroke-width="2.25" stroke-linejoin="round"/>` + hover);
}
const tint = (v, color) => `color-mix(in srgb, var(--${color}) ${Math.round(Math.min(1, v) * 100)}%, var(--soft))`;
function heatmap(c) {
  const n = c.columns.length, cw = n > 9 ? 56 : 68, ch = 42, left = 178, head = 118, key = 52;
  const W = left + n * cw + 70, H = head + n * ch + key;
  const cells = c.columns.map((name, i) => `<text x="${left - 12}" y="${head + i * ch + ch / 2 + 4}" text-anchor="end"><title>${esc(name)}</title>${esc(short(name, 24))}</text>` +
    c.values[i].map((val, j) => `<rect x="${left + j * cw + 1.5}" y="${head + i * ch + 1.5}" width="${cw - 3}" height="${ch - 3}" rx="6" style="fill:${tint(Math.abs(val), val >= 0 ? "after" : "neg")}" data-tip="${esc(name)} × ${esc(c.columns[j])}\n${val}"/>
      <text class="cell" x="${left + j * cw + cw / 2}" y="${head + i * ch + ch / 2 + 4}" text-anchor="middle" style="fill:${Math.abs(val) > .6 ? "#fff" : "var(--ink)"};pointer-events:none">${val.toFixed(2)}</text>`).join("")).join("");
  const tops = c.columns.map((name, j) => { const x = left + j * cw + cw / 2 - 4; return `<text x="${x}" y="${head - 10}" transform="rotate(-40 ${x} ${head - 10})"><title>${esc(name)}</title>${esc(short(name, 18))}</text>`; }).join("");
  const scale = ticks(-1, 1, 20).map((v, i) => `<rect x="${left + i * 12}" y="${H - 34}" width="12.5" height="10" style="fill:${tint(Math.abs(v), v >= 0 ? "after" : "neg")}"/>`).join("") +
    ["-1", "0", "+1"].map((t, i) => `<text x="${left + 6 + i * 120}" y="${H - 8}" text-anchor="middle">${t}</text>`).join("");
  return `<div style="overflow-x:auto">${svgChart(W, H, "Correlation between columns", tops + cells + scale, `min-width:${Math.min(W, 620)}px;max-width:${Math.round(W * 1.1)}px`)}</div>`;
}
const rankBars = (items, fmt) => { const max = Math.max(...items.map(i => Math.abs(i.value))) || 1;
  return items.map(i => `<div class="bar"><span title="${esc(i.column)}">${esc(i.column)}</span><div class="track"><i class="${i.value < 0 ? "neg" : ""}" style="width:${Math.abs(i.value) / max * 100}%"></i></div><span>${fmt(i.value)}</span></div>`).join(""); };
const pairBar = (name, b, a, unit) => `<div class="bar"><span title="${esc(name)}">${esc(name)}</span><div>
  <div class="track" style="margin-bottom:3px"><i class="before" style="width:${b}%"></i></div><div class="track"><i style="width:${a ?? 0}%"></i></div></div>
  <span class="small">${Math.round(b)}${unit} → ${a === null ? "gone" : Math.round(a) + unit}</span></div>`;
const listed = names => names.length > 4 ? `${names.slice(0, 3).join(", ")} and ${names.length - 3} more` : names.join(", ");

VIEWS.visual = v => {
  const paint = () => {
    const d = S.visuals;
    v.innerHTML = head("See what changed", "Before and after, from the original file to the model-ready one.") + (d ? `
    <div class="stack">
      <div class="grid4">
        ${stat("Rows", num(d.shape.rows[1]), `from ${num(d.shape.rows[0])}`)}
        ${stat("Columns", num(d.shape.cols[1]), `from ${num(d.shape.cols[0])}`)}
        ${stat("Empty cells", num(d.shape.missing[1]), `from ${num(d.shape.missing[0])}`)}
        ${stat("Data quality", Math.round(d.score.after.overall), `<span class="badge">${d.score.after.overall >= d.score.before.overall ? "+" : ""}${Math.round(d.score.after.overall - d.score.before.overall)}</span> points`)}
      </div>
      <div class="hero2">
        <div class="card"><h3>Overall quality</h3>${gauge(d.score.after.overall, d.score.before.overall)}<p class="small muted center">${esc(meta.limits.score)}</p></div>
        <div class="card"><h3>Quality after each step</h3>${lineChart(d.timeline, "Quality score after each step")}</div>
      </div>
      ${d.drivers ? `<div class="card"><h3>What relates most to ${esc(S.target)}</h3>${key([["after", "Rises together"], ["neg", "Moves opposite"]])}${rankBars(d.drivers, x => x.toFixed(2))}
        <p class="small muted">Correlation from -1 to 1. A longer bar means a stronger straight-line relationship.</p></div>` : ""}
      <div class="grid2">
        <div class="card"><h3>Quality breakdown</h3>${legend}${Object.keys(d.score.after.components).map(k => `<div data-tip="${esc(d.formulas[k].replace(/(.{60}\S*) /g, "$1\n"))}">${pairBar(k, d.score.before.components[k], d.score.after.components[k], "")}</div>`).join("")}</div>
        <div class="card"><h3>Missing values</h3>${d.missing.length ? legend + d.missing.map(m => pairBar(m.column, m.before, m.after, "%")).join("") : '<p class="muted">The original file had no empty cells.</p>'}</div>
        ${d.histograms.map(h => `<div class="card"><h3>${esc(h.column)}${h.target ? " (target)" : ""}</h3>${legend}${histogram(h)}</div>`).join("")}
      </div>
      ${d.correlation ? `<div class="card"><h3>Which columns move together</h3>${key([["after", "Move together"], ["neg", "Move opposite"]])}${heatmap(d.correlation)}</div>` : ""}
      <div class="card"><h3>Journey of every column</h3><div class="scroll"><table><thead><tr><th>Original column</th><th>What happened</th><th>In the final file</th></tr></thead><tbody>
        ${d.journey.map(j => `<tr><td><b>${esc(j.column)}</b>${j.target ? " (target)" : ""}</td><td class="wrap">${esc(j.events.join(" · ") || "unchanged")}</td>
          <td class="wrap">${j.result.length ? esc(listed(j.result)) : '<span class="muted">removed</span>'}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="row end"><button class="btn" id="next">Suggest an algorithm →</button></div>
    </div>` : "");
    if (d) $("#next", v).onclick = () => go("suggest");
  };
  paint();
  if (!S.visuals) guard(async () => { S.visuals = await job("visuals"); if (current === "visual") { paint(); paintNav(); } })();
};

const pct = v => (v * 100).toFixed(1) + "%";
function scatter(points, target) {
  const all = points.flat(), lo = Math.min(...all), hi = Math.max(...all);
  const W = 540, H = 400, axis = axisFor(lo, hi === lo ? lo + 1 : hi);
  const f = plot(W, H, { l: 70, r: 20, t: 14, b: 58 }, axis, axis, "Actual " + target, "Predicted");
  return svgChart(W, H, "Predicted against actual " + target, `${f.frame}
    <line x1="${f.x(lo)}" y1="${f.y(lo)}" x2="${f.x(axis.hi)}" y2="${f.y(axis.hi)}" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="7 5"/>
    ${points.map(([a, p]) => `<circle cx="${f.x(a).toFixed(1)}" cy="${f.y(p).toFixed(1)}" r="4" fill="var(--after)" fill-opacity=".6" stroke="var(--card)" stroke-width="1" data-tip="Actual ${compact(a)}\nPredicted ${compact(p)}"/>`).join("")}`,
    "max-width:720px;margin:auto");
}
function confusion(m) {
  const max = Math.max(...m.confusion.flat()) || 1;
  return `<div class="scroll"><table><thead><tr><th>Actual ↓ · Predicted →</th>${m.classes.map(c => `<th>${esc(c.name)}</th>`).join("")}</tr></thead><tbody>${
    m.confusion.map((row, i) => `<tr><td><b>${esc(m.classes[i].name)}</b></td>${row.map(n => `<td style="background:${tint(n / max * .75, "after")}">${num(n)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function modelResults(m) {
  if (!m) return '<div class="card muted">Testing the model on rows it has not seen…</div>';
  if (m.kind === "none") return `<div class="card muted">${esc(m.reason)}</div>`;
  if (m.kind === "cancelled") return '<div class="card row"><span class="muted">The model test was cancelled.</span><span class="grow"></span><button class="btn soft" id="retest">Test the model</button></div>';
  if (m.kind === "clustering") return `<div class="card"><h3>Silhouette score by number of clusters</h3>${rankBars(m.tries.map(t => ({ column: t.k + " clusters", value: t.score })), x => x.toFixed(3))}<p class="small muted">Higher is better. F1 score and recall need labelled data, so they do not apply to clustering.</p></div>`;
  if (m.kind === "reduction") return `<div class="card"><h3>Variance kept by number of components</h3>${rankBars(m.cumulative.map((v, i) => ({ column: `${i + 1} component${i ? "s" : ""}`, value: v })), pct)}</div>`;
  const cls = m.kind === "classification";
  const fit = `training ${m.train_score.toFixed(3)}${m.train_score - m.score > .15 ? " · overfitting" : ""}`;
  return `<h2>Model results: ${esc(m.model)}</h2>
    <div class="grid4">${cls
      ? stat("Model score (accuracy)", pct(m.score), fit) + stat("F1 score", pct(m.f1), esc(m.average)) + stat("Recall", pct(m.recall), esc(m.average)) + stat("Precision", pct(m.precision), esc(m.average))
      : stat("Model score (R²)", m.score.toFixed(3), fit) + stat("Typical error (MAE)", compact(m.mae), "average miss") + stat("RMSE", compact(m.rmse), "punishes big misses") + stat("Test rows", num(m.test_rows), `trained on ${num(m.train_rows)}`)}</div>
    ${cls ? "" : '<p class="small muted">F1 score and recall only apply to classification. For a number such as a price, R² is the model score: 1 is perfect, 0 is no better than guessing the average.</p>'}
    ${m.excluded ? `<div class="card small warn">${num(m.excluded)} test row(s) with an extreme ${esc(m.target)} are left out of these figures, as such rows were removed from training. With them included, R² is ${m.score_all.toFixed(3)}.</div>` : ""}
    <div class="grid2">
      ${cls ? `<div class="card"><h3>Per class</h3>${key([["before", "Recall"], ["after", "F1 score"]])}${m.classes.map(c => `<div class="bar"><span>${esc(c.name)} (${num(c.rows)})</span><div><div class="track" style="margin-bottom:3px"><i class="before" style="width:${c.recall * 100}%"></i></div><div class="track"><i style="width:${c.f1 * 100}%"></i></div></div><span class="small">${pct(c.recall)} · ${pct(c.f1)}</span></div>`).join("")}</div>
        ${m.confusion ? `<div class="card"><h3>Confusion matrix</h3>${confusion(m)}</div>` : ""}`
        : `<div class="card"><h3>Predicted against actual</h3>${scatter(m.points, m.target)}<p class="small muted center">Dots on the dashed line are perfect predictions.</p></div>`}
      ${m.importance?.length ? `<div class="card"><h3>Columns the model relies on most</h3>${rankBars(m.importance, x => x.toFixed(3))}<p class="small muted">How much the score drops when that column is shuffled.</p></div>` : ""}
    </div>`;
}

VIEWS.suggest = v => {
  const paint = () => {
    const b = S.bench, x = S.exported;
    const scored = b ? b.results.filter(r => r.score !== null) : [];
    const max = Math.max(1, ...scored.map(r => r.score));
    v.innerHTML = head("Best algorithm, results and your files", "A quick comparison, then a proper test on rows the model has not seen.") + (b ? `
    <div class="stack">
      <div class="card"><h3>Algorithm comparison</h3><h2>${b.best ? "Start with " + esc(b.best) : "No suggestion available"}</h2>
        ${b.results.map(r => `<div class="bar" data-tip="${esc(r.extra)}"><span>${esc(r.name)}</span><div class="track"><i class="${r.name === b.best ? "" : "before"}" style="width:${r.score === null ? 0 : Math.max(0, r.score) / max * 100}%"></i></div><span>${r.score === null ? "–" : r.score.toFixed(3)}</span></div>`).join("")}
        <p class="small muted">${scored[0] ? "Score: " + esc(scored[0].metric) + ". " : ""}${esc(b.notes.join(" · "))} ${esc(b.caveat)}</p></div>
      ${modelResults(S.model)}
      <div class="card"><h3>Limits to know</h3><ul class="limits">${Object.values(meta.limits).map(t => `<li>${esc(t)}</li>`).join("")}</ul></div>
      ${comboCard()}
      <div class="card stack"><h3>Export</h3>
        <p class="muted">cleaned_data is the final file: all numbers, ready for a model. train and test are the pair to use for fair testing: fill values, limits and encoders are learned from the training rows only. The step1 and step2 files still contain text.</p>
        ${formatPicker("x", S.formats)}
        <div class="row"><button class="btn" id="export">${x ? "Export again" : "Export everything"}</button>${x ? '<button class="btn soft" id="folder">Open folder</button>' : ""}<span class="grow"></span><button class="btn soft" id="clear">Clear &amp; insert new data</button></div>
        ${x ? `<div class="chips">${x.files.map(f => `<span class="chip">${esc(f)}</span>`).join("")}</div>
          ${(x.notes || []).map(n => `<p class="small warn">${esc(n)}</p>`).join("")}
          <p class="small muted">Saved in ${esc(x.folder)}${x.split ? ` · leak-safe split: ${num(x.split.train_rows)} train, ${num(x.split.test_rows)} test${x.split.left_out ? `, ${num(x.split.left_out)} set aside with an impossible target value (test_left_out.csv)` : ""}` : ""}</p>
          <div class="row"><h2 style="margin:0">Your whole training code</h2><button class="btn soft" id="copy">Copy</button></div><pre>${esc(x.script)}</pre>` : ""}
      </div>
    </div>` : "");
    if (!b) return;
    wireCombo(v, paint);
    if ($("#retest", v)) $("#retest", v).onclick = () => { S.model = null; go("suggest"); };
    $("#export", v).onclick = guard(async () => { S.formats = pickedFormats(v, "x"); S.exported = await job("export", { formats: S.formats }); paint(); toast("Files saved"); });
    $("#clear", v).onclick = () => { resetAll(); $("#file").click(); };
    if (x) {
      $("#folder", v).onclick = guard(() => api("open-folder"));
      $("#copy", v).onclick = guard(async () => { await navigator.clipboard.writeText(x.script); toast("Code copied"); });
    }
  };
  paint();
  const run = guard(async () => {
    const state = S;
    if (!state.comboOpts) state.comboOpts = await api("combine-options");
    if (!state.bench) { state.bench = await job("suggest"); if (current === "suggest") { paint(); paintNav(); } }
    if (!state.model) {
      try { state.model = await job("evaluate"); }
      catch (e) {
        if (e instanceof Cancelled) { state.model = { kind: "cancelled" }; throw e; }
        state.model = { kind: "none", reason: "The model test failed: " + e.message };
      }
      if (current === "suggest" && S === state) paint();
    }
  });
  if (!S.bench || !S.model || !S.comboOpts) run();
};

/* ------------------------------------------------------------------ device */
let device = { mode: "auto", info: null };
function paintDevice() {
  const { mode, info } = device;
  $("#device").value = mode;
  $("#deviceName").textContent = mode === "cpu" ? "CPU" : !info ? "Checking…" : info.gpu || "CPU";
  $("#devicebox").title = (mode !== "cpu" && info?.note ? info.note + "\n" : "") +
    "Used by deep learning, XGBoost, LightGBM, CatBoost and DQN on the Algorithms screen. The 8 steps run on the CPU.";
}
async function loadDevice() {
  device = await api("device"); paintDevice();
  if (!device.info) setTimeout(() => loadDevice().catch(() => {}), 700);
}

/* ---------------------------------------------------------------- settings */
function paintAI() {
  const s = meta.settings;
  $("#aiState").textContent = s.connected ? "● " + s.model : "Using built-in rules";
}
function openAI() {
  const s = meta.settings;
  $("#provider").innerHTML = Object.keys(s.providers).map(p => `<option ${p === s.provider ? "selected" : ""}>${esc(p)}</option>`).join("");
  $("#base_url").value = s.base_url; $("#model").value = s.model; $("#api_key").value = "";
  $("#api_key").placeholder = s.has_key ? "saved — leave blank to keep" : "";
  $("#share_samples").checked = s.share_samples; $("#remember_key").checked = s.remember_key;
  $("#aiMsg").textContent = ""; $("#aiDialog").showModal();
}
const formAI = () => ({ provider: $("#provider").value, base_url: $("#base_url").value.trim(), model: $("#model").value.trim(),
  api_key: $("#api_key").value, share_samples: $("#share_samples").checked, remember_key: $("#remember_key").checked, use_ai: true });

/* ------------------------------------------------------------------- start */
(async () => {
  paintTheme();
  $("#home").onclick = resetAll;
  $("#cancel").onclick = cancelRun;
  $("#theme").onclick = guard(async () => {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"; paintTheme();
    await api("settings", { theme: root.dataset.theme });
  });
  $("#nav").insertAdjacentHTML("beforeend", STEPS.map(([k, n]) => `<button data-k="${k}"><i></i>${n}</button>`).join(""));
  $$("#nav button").forEach(b => b.onclick = () => go(b.dataset.k));
  meta = await api("meta");
  paintAI(); go("data");
  $("#aiBtn").onclick = openAI;
  $("#device").onchange = guard(async e => { device.mode = e.target.value; paintDevice(); await api("settings", { device: device.mode }); });
  loadDevice().catch(() => { device.info = { gpu: null, note: "" }; paintDevice(); });
  $("#provider").onchange = e => { const u = meta.settings.providers[e.target.value]; if (u) $("#base_url").value = u; };
  $("#aiSave").onclick = guard(async () => { meta.settings = await api("settings", formAI()); paintAI(); $("#aiDialog").close(); });
  $("#aiOff").onclick = guard(async () => { meta.settings = await api("settings", { use_ai: false }); paintAI(); $("#aiDialog").close(); });
  $("#aiTest").onclick = async () => {
    const m = $("#aiMsg"); m.className = "muted"; m.textContent = "Testing…";
    try { meta.settings = await api("test-ai", formAI()); m.className = "ok"; m.textContent = "Connected."; paintAI(); }
    catch (e) { m.className = "no"; m.textContent = e.message; $("#aiState").textContent = "AI test failed · built-in rules will be used"; }
  };
  document.addEventListener("pointermove", e => {
    const t = e.target.closest?.("[data-tip]"), tip = $("#tip");
    tip.hidden = !t;
    if (t) { tip.textContent = t.dataset.tip; tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px"; tip.style.top = e.clientY + 16 + "px"; }
  });
  addEventListener("dragover", e => e.preventDefault());
  addEventListener("drop", e => e.preventDefault());
  setInterval(() => api("ping").catch(() => {}), 20000);
})().catch(e => toast(e.message, true));
