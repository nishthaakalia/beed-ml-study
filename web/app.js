/* BEED ML Study: results explorer. All data comes from web/data.js (built from the real result files). */
const BLUE = "#1F3A8A", PERI = "#9E1B32", NAVY = "#0F1B3D", MIST = "#E3D8BE";

// ---- headline stats
(function () {
  const cvv = (task, prot, model) => DATA.cv.find(r => r.task === task && r.protocol === prot && r.model === model);
  const r = cvv("4class", "random", "LightGBM"), b = cvv("4class", "blocked", "LightGBM");
  const s = DATA.structure;
  $("#stats").innerHTML = [
    [fmt(r.macro_f1_mean, 3), "LightGBM macro-F1, random CV (4 classes)"],
    [fmt(b.macro_f1_mean, 3), "LightGBM macro-F1, blocked CV (4 classes)"],
    [s.class_counts.reduce((a, c) => a + c, 0).toLocaleString(), `rows, ${s.class_counts[0]} per class, ${s.duplicate_rows} duplicates`],
    [`${s.rows_per_bonn_segment_min}–${s.rows_per_bonn_segment_max}`, "rows per matched Bonn segment (class 0)"],
  ].map(([v, t]) => `<div class="card"><div class="stat">${v}<small>${t}</small></div></div>`).join("");
})();

// ---- results: cv bars
function drawCV() {
  const task = $("#cvTask").value;
  const models = [...new Set(DATA.cv.filter(r => r.task === task).map(r => r.model))];
  const val = (m, p) => DATA.cv.find(r => r.task === task && r.model === m && r.protocol === p);
  models.sort((a, b) => val(b, "blocked").macro_f1_mean - val(a, "blocked").macro_f1_mean);
  hbars($("#cvBars"), models.map(m => ({
    label: m, bars: [
      { name: "random split", value: val(m, "random").macro_f1_mean, color: BLUE, text: `${fmt(val(m, "random").macro_f1_mean)} ± ${fmt(val(m, "random").macro_f1_sd)}` },
      { name: "blocked split", value: val(m, "blocked").macro_f1_mean, color: PERI, text: `${fmt(val(m, "blocked").macro_f1_mean)} ± ${fmt(val(m, "blocked").macro_f1_sd)}` }]
  })), 1);
}
$("#cvTask").onchange = drawCV; drawCV();

// ---- results: hold-out table
function drawHO() {
  const t = $("#hoTask").value, featSel = $("#hoFeat");
  const feats = [...new Set(DATA.holdout.filter(r => r.task === t).map(r => r.features))];
  if (!feats.includes(featSel.value) || featSel.dataset.task !== t) { featSel.innerHTML = feats.map(f => `<option>${f}</option>`).join(""); featSel.dataset.task = t; }
  const f = featSel.value;
  const models = [...new Set(DATA.holdout.filter(r => r.task === t && r.features === f).map(r => r.model))];
  const g = (m, p) => DATA.holdout.find(r => r.task === t && r.features === f && r.model === m && r.protocol === p);
  table($("#hoTable"), ["Model", "Random macro-F1", "Blocked macro-F1", "Blocked 95% CI", "Blocked accuracy", "Blocked ECE"],
    models.map(m => { const a = g(m, "random"), b = g(m, "blocked"); return [m, a ? fmt(a.macro_f1) : "–", b ? `<b>${fmt(b.macro_f1)}</b>` : "–", b ? `${fmt(b.f1_ci_lo, 2)}–${fmt(b.f1_ci_hi, 2)}` : "–", b ? fmt(b.accuracy) : "–", b ? fmt(b.ece) : "–"]; }));
}
$("#hoTask").onchange = drawHO; $("#hoFeat").onchange = drawHO; drawHO();

// ---- explorer tabs
const panel = $("#panel");
const classNames = ["H (healthy, Bonn-derived)", "GS (generalised seizure)", "FS (focal seizure)", "SE (seizure events)"];
const views = [
  function blockSize() {
    panel.innerHTML = `<h3>Leakage versus held-out block size</h3><p>Move the slider: the larger the block of consecutive rows that is held out, the lower the score. Row-level random splits correspond to a block size of 1.</p>
      <div class="controls"><label>Block size: <b id="bsv"></b> rows <input id="bs" type="range" min="0" max="0" value="0"></label><label><input type="checkbox" id="purge" checked> show 50-row purge gap</label></div><div id="bsChart"></div><div id="bsTxt"></div>`;
    const draw = () => {
      const sizes = [...new Set(DATA.block_curve.map(r => r.block_size))].sort((a, b) => a - b);
      const sl = $("#bs"); sl.max = sizes.length - 1;
      const cur = sizes[+sl.value]; $("#bsv").textContent = cur;
      const series = [];
      [["1-NN (raw)", BLUE], ["LightGBM (raw+eng)", NAVY]].forEach(([m, c]) => {
        [0, 50].forEach(gap => {
          if (gap === 50 && !$("#purge").checked) return;
          const pts = DATA.block_curve.filter(r => r.model === m && r.gap === gap).sort((a, b) => a.block_size - b.block_size).map(r => [r.block_size, r.macro_f1]);
          if (pts.length > 1) series.push({ name: `${m}, gap ${gap}`, color: gap ? PERI : c, points: pts, mark: cur });
        });
      });
      lineChart($("#bsChart"), series, { xlog: true, ymin: 0.3, ymax: 1, xlabel: "held-out block size (rows)", ylabel: "macro-F1" });
      const row = DATA.block_curve.filter(r => r.block_size === cur && r.gap === 0).map(r => `${r.model}: <b>${fmt(r.macro_f1)}</b>`).join(" · ");
      $("#bsTxt").innerHTML = row ? `At block size ${cur} (no gap): ${row}` : "";
    };
    $("#bs").oninput = draw; $("#purge").onchange = draw; draw();
  },
  function eeg() {
    panel.innerHTML = `<h3>Look at real EEG rows</h3><p>Each BEED row is 16 consecutive amplitude values. Pick a class and a row to plot it (rows are sampled evenly from the real data file).</p>
      <div class="controls"><label>Class <select id="eegC">${classNames.map((n, i) => `<option value="${i}">${n}</option>`).join("")}</select></label>
      <label>Example <input id="eegI" type="range" min="0" max="24" value="0"> <b id="eegL"></b></label></div><div id="eegChart"></div>`;
    const draw = () => {
      const rows = DATA.examples[$("#eegC").value], r = rows[+$("#eegI").value];
      $("#eegL").textContent = `row ${r.row}`;
      lineChart($("#eegChart"), [{ name: `${classNames[$("#eegC").value]}, row ${r.row}`, color: BLUE, points: r.x.map((v, i) => [i + 1, v]) }], { xlabel: "sample index within the row", ylabel: "amplitude (dataset units)", yd: 0 });
    };
    $("#eegC").onchange = draw; $("#eegI").oninput = draw; draw();
  },
  function edge() {
    panel.innerHTML = `<h3>Model size and latency on a general-purpose CPU</h3><p>Measured in the study (no edge hardware was used). Blocked hold-out macro-F1 is shown for each model.</p><div id="edgeT"></div>`;
    table($("#edgeT"), ["Model", "Input", "Parameters", "Size (kB, fp32)", "Latency (ms / sample)", "Blocked test macro-F1"],
      DATA.edge.map(r => [r.model, r.input, r.n_params.toLocaleString(), fmt(r.size_kB_fp32, 1), fmt(r.latency_ms, 2), fmt(r.macro_f1_blocked_test)]), 2);
  },
];
tabs($("#tabs"), ["Leakage vs block size", "Real EEG rows", "Model size and latency"], i => views[i]());
