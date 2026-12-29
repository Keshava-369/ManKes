"use strict";
/* The 3.0 additions: output formats, combined models, media datasets and the file converter.
   Loaded after app.js and shares its helpers. */

/* ------------------------------------------------------------ output formats */
const FORMAT_NAMES = { csv: "CSV", tsv: "TSV", xlsx: "Excel", json: "JSON", parquet: "Parquet" };
const DEFAULT_PICK = ["csv", "tsv", "xlsx"];
function formatPicker(name, picked) {
  const on = picked || DEFAULT_PICK;
  return `<div class="checks"><span class="small muted">Save as</span>${meta.formats.map(f =>
    `<label class="check"><input type="checkbox" data-format="${name}" value="${f}" ${on.includes(f) ? "checked" : ""}>${FORMAT_NAMES[f] || f}</label>`).join("")}</div>`;
}
const pickedFormats = (v, name) => {
  const got = $$(`input[data-format="${name}"]:checked`, v).map(i => i.value);
  return got.length ? got : ["csv"];
};

/* ----------------------------------------------------------- combined models */
function comboCard() {
  const o = S.comboOpts;
  if (!o) return "";
  const title = '<h3>Combine several algorithms (optional)</h3>';
  if (!o.available) return `<div class="card">${title}<p class="muted">${esc(o.reason)}</p></div>`;
  S.pick = S.pick && S.pick.mode === o.mode ? S.pick : { mode: o.mode, models: o.default, method: "stack", pca: false, clusters: false };
  const p = S.pick, r = S.combo, cluster = o.mode === "clustering";
  const rows = r ? [...r.alone, r.combined] : [];
  const max = Math.max(...rows.map(x => x.score), 0.0001);
  return `<div class="card stack" id="combo">${title}
    <p class="muted">Pick ${cluster ? "2 to 4" : "2 to 5"} algorithms. The app joins them into one model, tests it ${cluster ? "" : "on the test rows "}and writes the code.</p>
    <div class="picks">${o.models.map(m => `<label class="check"><input type="checkbox" data-model value="${m.key}" ${p.models.includes(m.key) ? "checked" : ""}>${esc(m.name)}</label>`).join("")}</div>
    ${o.methods.length ? `<label>How to join them<select id="method">${o.methods.map(m => `<option value="${m.key}" ${m.key === p.method ? "selected" : ""}>${esc(m.name)}</option>`).join("")}</select></label>` : ""}
    <div class="checks"><label class="check"><input type="checkbox" id="pca" ${p.pca ? "checked" : ""}>First shrink the columns (PCA)</label>
      ${cluster ? "" : `<label class="check"><input type="checkbox" id="clusters" ${p.clusters ? "checked" : ""}>Add groups found by K-Means as columns</label>`}</div>
    <div class="row"><button class="btn" id="combine">Combine and test</button></div>
    ${r ? `<div><h2>${esc(r.verdict)}</h2>
      ${rows.map((x, i) => `<div class="bar"><span title="${esc(x.name)}">${esc(x.name)}</span><div class="track"><i class="${i === rows.length - 1 ? "" : "before"}" style="width:${Math.max(0, x.score) / max * 100}%"></i></div><span>${x.score.toFixed(3)}</span></div>`).join("")}
      <p class="small muted">Score: ${esc(r.metric)}${cluster ? ` · ${r.groups} groups` : ` on ${num(r.test_rows)} test rows`}. ${r.notes.map(esc).join(" ")}</p>
      <div class="row"><h2 style="margin:0">Code for the combined model</h2><button class="btn soft" id="copyCombo">Copy</button></div><pre id="comboCode">${esc(r.script)}</pre>
      <p class="small muted">Saved as hybrid_model.py and hybrid_model.ipynb. ${cluster ? "It reads cleaned_data.csv." : "It reads train.csv and test.csv."} Press Export first if you want to run it from the folder.</p></div>` : ""}
  </div>`;
}
function wireCombo(v, paint) {
  if (!$("#combine", v)) return;
  const read = () => Object.assign(S.pick, { models: $$("input[data-model]:checked", v).map(i => i.value),
    method: $("#method", v)?.value || "stack", pca: $("#pca", v).checked, clusters: !!$("#clusters", v)?.checked });
  $$("#combo input, #combo select", v).forEach(i => i.onchange = read);
  $("#combine", v).onclick = guard(async () => {
    const state = S;
    state.combo = await job("combine", read());
    if (current === "suggest" && S === state) { paint(); $("#combo").scrollIntoView({ behavior: "smooth" }); }
  });
  if ($("#copyCombo", v)) $("#copyCombo", v).onclick = guard(async () => { await navigator.clipboard.writeText(S.combo.script); toast("Code copied"); });
}

/* ------------------------------------------------------------ media datasets */
const MEDIA_TYPES = {
  images: /\.(jpe?g|png|bmp|gif|tiff?|webp)$/i, audio: /\.(wav|mp3|flac|ogg|oga|m4a|aac|opus|wma|aiff?)$/i,
  video: /\.(mp4|avi|mov|mkv|webm|wmv|m4v|flv|mpe?g|3gp)$/i, zip: /\.zip$/i,
};
const M = { files: [], result: null, options: { image_size: 224, fit: "pad", gray: false, remove_blurry: false, sample_rate: 16000, seconds: 0, frames: 16, frame_size: 112 }, formats: null };
const mediaKind = name => Object.keys(MEDIA_TYPES).find(k => MEDIA_TYPES[k].test(name));

function addMedia(list) {   // [{file, path}]
  const seen = new Set(M.files.map(f => f.path + f.file.size));
  const good = list.filter(f => mediaKind(f.file.name) && !seen.has(f.path + f.file.size));
  M.files.push(...good); M.result = null;
  if (list.length && !good.length) toast("No new image, audio, video or ZIP files there.", true);
}
async function walk(entry, prefix, out) {   // a dropped folder
  if (entry.isFile) return out.push({ file: await new Promise((ok, no) => entry.file(ok, no)), path: prefix + entry.name });
  const reader = entry.createReader();
  for (;;) {
    const batch = await new Promise((ok, no) => reader.readEntries(ok, no));
    if (!batch.length) return;
    for (const e of batch) await walk(e, prefix + entry.name + "/", out);
  }
}
const choice = (id, label, value, items) => `<label>${label}<select id="${id}">${items.map(([k, t]) => `<option value="${k}" ${String(k) === String(value) ? "selected" : ""}>${t}</option>`).join("")}</select></label>`;

function mediaGroup(g, i) {
  const name = { images: "Images", audio: "Audio", video: "Video" }[g.kind], m = g.model;
  const most = Math.max(...g.classes.map(c => c.files), 1);
  return `<h2>${name}</h2>
    <div class="grid4">${stat("Files checked", num(g.total))}${stat("Kept, cleaned", num(g.kept))}${stat("Removed", num(g.removed), "originals untouched")}${stat("Train / test", `${num(g.train)} / ${num(g.test)}`)}</div>
    <div class="grid2">
      <div class="card"><h3>Why files were removed</h3>${g.reasons.length ? rankBars(g.reasons.map(r => ({ column: r.reason, value: r.files })), num) : '<p class="muted">Nothing needed removing.</p>'}</div>
      ${g.classes.length ? `<div class="card"><h3>Files per class</h3>${rankBars(g.classes.map(c => ({ column: c.name, value: c.files })), num)}
        ${Math.min(...g.classes.map(c => c.files)) * 3 < most ? '<p class="small warn">The classes are very uneven. Collect more of the small ones if you can.</p>' : ""}</div>` : ""}
    </div>
    <div class="card"><h3>First model test</h3>${m ? `
      <div class="grid4">${stat("Accuracy", pct(m.accuracy), `guessing: ${pct(m.guessing)}`)}${stat("F1 score", pct(m.f1), "average of classes")}${stat("Recall", pct(m.recall), "average of classes")}${stat("Model", esc(m.model), `${num(m.test_files)} test files`)}</div>
      <p class="small muted">A simple model on simple measurements. It is a starting point; a deep network on the arrays can do much better.</p>`
      : `<p class="muted">${g.classes.length >= 2 ? "Too few files per class to test a model (each needs a few in training)." : "No class folders, so there are no labels to test against."}</p>`}</div>
    <div class="card stack"><h3>Cleaned files</h3>
      ${table(g.columns, g.preview)}
      <div class="chips">${["clean/", ...g.files].map(f => `<span class="chip">${esc(g.kind + "/" + f)}</span>`).join("")}</div>
      ${g.notes.map(n => `<p class="small warn">${esc(n)}</p>`).join("")}
      <div class="row">${g.kept ? `<button class="btn" data-table="${g.kind}">Continue with these numbers in the 8 steps →</button>` : ""}<button class="btn soft" data-open>Open folder</button></div>
      ${g.script ? `<details><summary>Training code (train_model.py)</summary><div class="row end" style="margin:8px 0"><button class="btn soft" data-copy="${i}">Copy</button></div><pre>${esc(g.script)}</pre></details>` : ""}
    </div>`;
}

VIEWS.media = v => {
  const o = M.options, r = M.result;
  const count = M.files.reduce((a, f) => (a[mediaKind(f.file.name)] = (a[mediaKind(f.file.name)] || 0) + 1, a), {});
  const size = M.files.reduce((a, f) => a + f.file.size, 0) / 1048576;
  v.innerHTML = head("Images, audio and video", "Checks every file, removes the bad ones and makes the rest the same size and format. Put each class in its own folder (cats, dogs) to make labels. Your original files are never changed.") + `
  <div class="stack">
    <div class="card dropzone ${M.files.length ? "compact" : ""}" id="mdrop">
      <h2>${M.files.length ? `${num(M.files.length)} file(s) · ${size.toFixed(1)} MB · ${Object.entries(count).map(([k, n]) => `${n} ${k}`).join(", ")}` : "Drop a folder or files here"}</h2>
      <div class="row" style="justify-content:center;margin-top:8px">
        <button class="btn soft" id="pickFolder">Choose a folder</button><button class="btn soft" id="pickFiles">Choose files or a ZIP</button>
        ${M.files.length ? '<button class="btn ghost" id="mclear">Clear</button>' : ""}
      </div>
      <input type="file" id="mfolder" hidden webkitdirectory multiple><input type="file" id="mfiles" hidden multiple accept="image/*,audio/*,video/*,.zip,.mkv,.flv,.opus,.wma">
    </div>
    ${M.files.length ? `<div class="card stack"><h3>Settings (the defaults suit most projects)</h3>
      <div class="grid4">
        ${choice("image_size", "Image size", o.image_size, [64, 128, 224, 256, 512].map(n => [n, `${n} × ${n}`]))}
        ${choice("fit", "Picture and video shape", o.fit, [["pad", "Keep all, add black edges"], ["crop", "Cut to a square"], ["stretch", "Stretch"]])}
        ${choice("gray", "Colour", o.gray, [[false, "Keep colour"], [true, "Grey"]])}
        ${choice("remove_blurry", "Blurry images", o.remove_blurry, [[false, "Mark them"], [true, "Remove them"]])}
        ${choice("sample_rate", "Audio sample rate", o.sample_rate, [8000, 16000, 22050, 44100].map(n => [n, `${n} Hz`]))}
        ${choice("seconds", "Audio length in arrays", o.seconds, [[0, "Automatic"], [1, "1 s"], [3, "3 s"], [5, "5 s"], [10, "10 s"], [30, "30 s"]])}
        ${choice("frames", "Frames per video", o.frames, [8, 16, 32].map(n => [n, n]))}
        ${choice("frame_size", "Video frame size", o.frame_size, [112, 224].map(n => [n, `${n} × ${n}`]))}
      </div>
      ${formatPicker("m", M.formats)}
      <div class="row end"><button class="btn" id="mrun">Clean and preprocess</button></div></div>` : ""}
    ${r ? `${r.skipped ? `<div class="card small warn">${num(r.skipped)} other file(s) were ignored, such as ${esc(r.skipped_examples.join(", "))}.</div>` : ""}
      ${r.groups.map(mediaGroup).join("")}
      <p class="small muted">Saved in ${esc(r.folder)}</p>` : ""}
  </div>`;
  const repaint = () => { if (current === "media") go("media"); };
  const picked = input => { addMedia([...input.files].map(f => ({ file: f, path: f.webkitRelativePath || f.name }))); repaint(); };
  $("#pickFolder", v).onclick = () => $("#mfolder", v).click();
  $("#pickFiles", v).onclick = () => $("#mfiles", v).click();
  $("#mfolder", v).onchange = e => picked(e.target);
  $("#mfiles", v).onchange = e => picked(e.target);
  if ($("#mclear", v)) $("#mclear", v).onclick = () => { M.files = []; M.result = null; repaint(); };
  const drop = $("#mdrop", v);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = guard(async e => {
    e.preventDefault(); drop.classList.remove("over");
    const entries = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry?.()).filter(Boolean), out = [];
    for (const entry of entries) await walk(entry, "", out);
    addMedia(out); repaint();
  });
  const readOptions = () => {
    for (const k of Object.keys(o)) { const el = $("#" + k, v); if (el) o[k] = el.value === "true" ? true : el.value === "false" ? false : isNaN(el.value) ? el.value : Number(el.value); }
    M.formats = pickedFormats(v, "m");
  };
  if ($("#mrun", v)) {
    $$("select, input[data-format]", v).forEach(i => i.onchange = readOptions);
    $("#mrun", v).onclick = guard(async () => {
      if (!$("#busy").hidden) return;
      readOptions();
      const run = newRun();
      try {
        await api("media-new");
        for (let i = 0; i < M.files.length; i++) {
          if (run.asked) throw new Cancelled();
          busy(true, `Copying file ${num(i + 1)} of ${num(M.files.length)}`, i / M.files.length);
          await api("media-add", M.files[i].file, { raw: true, signal: run.ctrl.signal, query: "?path=" + encodeURIComponent(M.files[i].path) });
        }
      } catch (e) {
        busy(false);
        if (!run.asked) throw e;
        await api("media-new").catch(() => {});   // drop the copies made so far
        throw new Cancelled();
      }
      M.result = await job("media-run", { options: o, formats: M.formats }, {}, run);
      repaint();
    });
  }
  $$("[data-open]", v).forEach(b => b.onclick = guard(() => api("open-folder", { which: "media" })));
  $$("[data-copy]", v).forEach(b => b.onclick = guard(async () => { await navigator.clipboard.writeText(r.groups[b.dataset.copy].script); toast("Code copied"); }));
  $$("[data-table]", v).forEach(b => b.onclick = guard(async () => {
    const data = await job("media-to-table", { kind: b.dataset.table });
    S = freshState(); S.data = data; S.task = "Classification";
    S.target = data.columns.some(c => c.name === "label") ? "label" : "";
    if (!S.target) S.task = "Clustering";
    go("data");
  }));
};

/* ------------------------------------------------------------ file converter */
const C = { results: [], formats: null };
VIEWS.convert = v => {
  v.innerHTML = head("File converter", "Turn CSV into Excel, Excel into CSV, and more. Only the file type changes: no cleaning, no rows removed. Numbers like 00123 keep their zeros.") + `
  <div class="stack">
    <div class="card stack">${formatPicker("c", C.formats || ["csv", "xlsx"])}
      <div class="dropzone" id="cdrop" tabindex="0" role="button"><h2>Drop files here to convert</h2>
        <p class="muted">or click to browse</p><p class="small muted">CSV, TSV, Excel, ODS, JSON, XML, SQLite, Parquet, ZIP. Several files at once are fine.</p>
        <input type="file" id="cfile" hidden multiple accept="${TABLE_TYPES}"></div></div>
    ${C.results.length ? `<div class="card stack"><h3>Converted</h3>
      ${C.results.map(r => `<div class="step"><b class="${r.error ? "no" : "ok"}">${r.error ? "!" : "✓"}</b><div><b>${esc(r.name)}</b>
        <span>${r.error ? esc(r.error) : `${num(r.rows)} rows${r.tables > 1 ? ` in ${r.tables} tables` : ""} → ${esc(r.files.join(", "))}`}</span>
        ${(r.notes || []).map(n => `<span class="warn">${esc(n)}</span>`).join("")}</div></div>`).join("")}
      ${C.folder ? `<div class="row"><button class="btn soft" id="copen">Open folder</button><span class="small muted">${esc(C.folder)}</span></div>` : ""}</div>` : ""}
  </div>`;
  const drop = $("#cdrop", v), input = $("#cfile", v);
  const run = guard(async files => {
    if (!files.length || !$("#busy").hidden) return;
    C.formats = pickedFormats(v, "c"); C.results = []; C.folder = "";
    let first = 1, stopped = false;
    for (const file of files) {
      try {
        const r = await job("convert", file, { raw: true, query: `?name=${encodeURIComponent(file.name)}&formats=${C.formats.join(",")}&first=${first}` });
        C.results.push({ name: file.name, ...r }); C.folder = r.folder; first = 0;
      } catch (e) {
        if (e instanceof Cancelled) { stopped = true; break; }   // the files already converted stay
        C.results.push({ name: file.name, error: e.message });
      }
    }
    if (stopped) afterCancel();
    else if (current === "convert") go("convert");
  });
  $$("input[data-format]", v).forEach(i => i.onchange = () => C.formats = pickedFormats(v, "c"));
  drop.onclick = e => { if (e.target !== input) input.click(); };
  drop.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); run([...e.dataTransfer.files]); };
  input.onchange = () => run([...input.files]);
  if ($("#copen", v)) $("#copen", v).onclick = guard(() => api("open-folder", { which: "convert" }));
};

$$("#tools button").forEach(b => b.onclick = () => go(b.dataset.k));
