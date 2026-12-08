import { Brain3DEngine } from "/static/brain3d.js";

const CLASS_COLORS = {
  glioma: "#38bdf8",
  meningioma: "#818cf8",
  notumor: "#34d399",
  pituitary: "#f472b6",
};

const LOBE_VIEWS = {
  frontal: { rotY: 0.18, rotX: 0.25, zoom: 2.65 },
  parietal: { rotY: -0.78, rotX: 0.45, zoom: 2.65 },
  temporal: { rotY: 1.35, rotX: 0.08, zoom: 2.65 },
  occipital: { rotY: 2.95, rotX: 0.22, zoom: 2.65 },
  pituitary: { rotY: 0.14, rotX: -0.28, zoom: 2.55 },
  cerebellum: { rotY: 2.65, rotX: -0.25, zoom: 2.60 },
};

let brainEngine = null;
let projectData = null;
let lastAnalysisData = null;
let activeMapType = "gradcam"; // gradcam | edge | asym
let analysisAbort = null;
let debounceTimer = null;
let toastTimer = null;
const uploadedHistory = [];

function showToast(msg) {
  const el = $("toastMsg");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3600);
}

const activeScan = {
  mode: "sample",
  sampleId: "glioma",
  imageBase64: null,
  filename: null,
  threshold: 0.50,
};

function $(id) {
  return document.getElementById(id);
}

function showError(msg) {
  const banner = $("uploadErrorBanner");
  if (!msg) {
    banner.style.display = "none";
    banner.textContent = "";
    return;
  }
  banner.style.display = "block";
  banner.textContent = msg;
}

function scheduleAnalysis(delayMs = 65) {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => runCurrentAnalysis(), delayMs);
}

// ---------------------------------------------------------------------------
// TAB NAVIGATION
// ---------------------------------------------------------------------------
function initTabs() {
  const tabs = document.querySelectorAll("#navTabs .nav-tab");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabs.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-view").forEach((v) => v.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

// ---------------------------------------------------------------------------
// ANATOMICAL VIEWPORT CONTROLS
// ---------------------------------------------------------------------------
function initBrainViewport() {
  brainEngine = new Brain3DEngine($("brainCanvas"), $("brainOverlay"));

  document.querySelectorAll("#modeChips .hud-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#modeChips .hud-chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      brainEngine.mode = btn.dataset.mode;
    });
  });

  $("revealInsideBtn").addEventListener("click", () => {
    brainEngine.revealInside = !brainEngine.revealInside;
    $("revealInsideBtn").classList.toggle("active", brainEngine.revealInside);
    $("revealInsideBtn").textContent = `Lobe Reveal: ${brainEngine.revealInside ? "ON" : "OFF"}`;
  });

  $("autoRotateBtn").addEventListener("click", () => {
    brainEngine.autoRotate = !brainEngine.autoRotate;
    $("autoRotateBtn").classList.toggle("active", brainEngine.autoRotate);
    $("autoRotateBtn").textContent = `Orbit: ${brainEngine.autoRotate ? "ON" : "OFF"}`;
  });

  $("resetCamBtn").addEventListener("click", () => brainEngine.resetCamera());

  document.querySelectorAll("#lobeFocusBar .hud-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = LOBE_VIEWS[btn.dataset.lobe];
      if (v) brainEngine.focusCamera(v.rotY, v.rotX, v.zoom);
    });
  });

  document.querySelectorAll("#sliceAxisChips .hud-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#sliceAxisChips .hud-chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      brainEngine.sliceAxis = btn.dataset.axis;
    });
  });

  $("cutawayBtn").addEventListener("click", () => {
    brainEngine.cutawayClip = !brainEngine.cutawayClip;
    if (brainEngine.cutawayClip && brainEngine.sliceAxis === "none") {
      brainEngine.sliceAxis = "axial";
      document.querySelectorAll("#sliceAxisChips .hud-chip").forEach((b) => {
        b.classList.toggle("active", b.dataset.axis === "axial");
      });
    }
    $("cutawayBtn").classList.toggle("active", brainEngine.cutawayClip);
    $("cutawayBtn").textContent = `Cutaway: ${brainEngine.cutawayClip ? "ON" : "OFF"}`;
  });

  $("sliceSlider").addEventListener("input", (e) => {
    const val = parseFloat(e.target.value);
    brainEngine.sliceOffset = val;
    $("sliceVal").textContent = val.toFixed(2);
  });
}

// ---------------------------------------------------------------------------
// MRI SCANNER, DRAG-DROP UPLOAD & LIVE ANALYSIS
// ---------------------------------------------------------------------------
async function loadSamples() {
  const res = await fetch("/api/samples");
  const { samples } = await res.json();
  const strip = $("sampleStrip");
  strip.innerHTML = "";

  samples.forEach((s, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-thumb" + (idx === 0 ? " active" : "");
    btn.dataset.id = s.id;
    btn.innerHTML = `
      <img src="${s.image_data}" alt="${s.title}" />
      <span>${s.id === "cross_domain_edge" ? "Border Edge" : s.true_4class.toUpperCase()}</span>
    `;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".sample-thumb").forEach((t) => t.classList.remove("active"));
      btn.classList.add("active");
      activeScan.mode = "sample";
      activeScan.sampleId = s.id;
      activeScan.imageBase64 = null;
      activeScan.filename = null;
      $("uploadedFileName").textContent = `Active scan: ${s.title}`;
      runCurrentAnalysis();
    });
    strip.appendChild(btn);
  });

  await runCurrentAnalysis();
}

function addUploadedThumbnail(name, dataUrl) {
  const strip = $("uploadedStrip");
  const idx = uploadedHistory.push({ name, dataUrl }) - 1;
  strip.classList.add("has-items");

  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "sample-thumb active";
  btn.style.width = "82px";
  btn.innerHTML = `<img src="${dataUrl}" alt="${name}" /><span>${name}</span>`;
  btn.addEventListener("click", () => {
    document.querySelectorAll(".sample-thumb").forEach((t) => t.classList.remove("active"));
    btn.classList.add("active");
    activeScan.mode = "upload";
    activeScan.imageBase64 = uploadedHistory[idx].dataUrl;
    activeScan.filename = uploadedHistory[idx].name;
    $("uploadedFileName").textContent = `Uploaded: ${uploadedHistory[idx].name}`;
    runCurrentAnalysis();
  });

  document.querySelectorAll(".sample-thumb").forEach((t) => t.classList.remove("active"));
  strip.appendChild(btn);
}

function handleUploadedFile(file) {
  showError(null);
  if (!file) return;
  if (!file.type.startsWith("image/") && !/\.(png|jpe?g|bmp|webp|tif?f)$/i.test(file.name)) {
    showError("Please select a valid image file (.jpg, .png, .bmp, .webp).");
    return;
  }

  const reader = new FileReader();
  reader.onload = async (evt) => {
    const dataUrl = evt.target.result;
    $("mriInputImg").src = dataUrl;
    $("scanStateBadge").textContent = "Analyzing...";
    $("uploadedFileName").textContent = `Uploaded: ${file.name}`;

    addUploadedThumbnail(file.name, dataUrl);
    activeScan.mode = "upload";
    activeScan.imageBase64 = dataUrl;
    activeScan.filename = file.name;
    await runCurrentAnalysis();
    showToast(`Analyzed uploaded scan: ${file.name}`);
  };
  reader.onerror = () => showError("Could not read the selected file.");
  reader.readAsDataURL(file);
}

async function runCurrentAnalysis() {
  showError(null);
  $("scanStateBadge").textContent = "Analyzing...";

  if (analysisAbort) analysisAbort.abort();
  analysisAbort = new AbortController();

  const payload = {
    threshold: activeScan.threshold,
    brightness: parseFloat($("stBright").value || 0),
    contrast: parseFloat($("stContrast").value || 1),
    noise: parseFloat($("stNoise").value || 0),
    border_artifact: parseFloat($("stBorder").value || 0),
  };

  if (activeScan.mode === "upload" && activeScan.imageBase64) {
    payload.image_base64 = activeScan.imageBase64;
    payload.filename = activeScan.filename || "Uploaded MRI";
  } else {
    payload.sample_id = activeScan.sampleId || "glioma";
  }

  try {
    const res = await fetch("/api/analyze-mri-json", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: analysisAbort.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Analysis failed");
    }
    const data = await res.json();
    $("scanStateBadge").textContent = "Complete";
    renderAnalysisResult(data);
  } catch (err) {
    if (err.name === "AbortError") return;
    $("scanStateBadge").textContent = "Error";
    showError(`MRI analysis failed: ${err.message}`);
  }
}

function updateActiveFeatureMap() {
  if (!lastAnalysisData) return;
  if (activeMapType === "gradcam") {
    $("mriFeatureImg").src = lastAnalysisData.gradcam_overlay;
    $("featureMapLabel").textContent = "Grad-CAM Attention";
  } else if (activeMapType === "edge") {
    $("mriFeatureImg").src = lastAnalysisData.edge_map;
    $("featureMapLabel").textContent = "Cortical Edge Map";
  } else {
    $("mriFeatureImg").src = lastAnalysisData.asymmetry_map;
    $("featureMapLabel").textContent = "Hemisphere Asymmetry";
  }
}

function renderAnalysisResult(data) {
  lastAnalysisData = data;
  $("scanSourceTitle").textContent = data.source_label || "MRI Analysis";
  $("scanGroundTruth").textContent = data.ground_truth
    ? `Reference: ${data.ground_truth.four_class} (${data.ground_truth.binary})`
    : "Custom Uploaded Scan";

  $("mriInputImg").src = data.input_preview;
  updateActiveFeatureMap();

  $("stressPreviewImg").src = data.input_preview;
  $("stressGradcamImg").src = data.gradcam_overlay;

  const fc = data.four_class;
  const bm = data.binary_model;
  const top4 = fc.predicted_class;
  const top4Pct = (fc.probabilities[top4] * 100).toFixed(1);

  // Update Prominent Diagnosis Banner
  const banner = $("diagnosisBanner");
  const isHealthy = top4 === "notumor";
  banner.classList.remove("tumour", "healthy", "flash");
  void banner.offsetWidth; // trigger smooth pulse on update
  banner.classList.add(isHealthy ? "healthy" : "tumour", "flash");
  $("diagTitle").textContent = isHealthy
    ? `HEALTHY SCAN · NO TUMOUR DETECTED (${top4Pct}%)`
    : `TUMOUR DETECTED · ${top4.toUpperCase()} (${top4Pct}%)`;
  $("diagTitle").style.color = isHealthy ? "var(--accent-mint)" : (CLASS_COLORS[top4] || "var(--accent-coral)");
  $("diagRegionBadge").textContent = data.lesion_3d.region;
  $("diagSummary").textContent = data.clinical_summary || `Localized at ${data.lesion_3d.region}.`;

  $("fourClassPred").textContent = `${top4.toUpperCase()} (${top4Pct}%)`;
  $("fourClassPred").style.color = CLASS_COLORS[top4] || "#38bdf8";
  $("fourClassConverted").textContent = `${fc.converted_binary} (${(fc.converted_tumour_prob * 100).toFixed(1)}%)`;

  const probList = $("fourClassProbList");
  probList.innerHTML = "";
  Object.entries(fc.probabilities).forEach(([cls, p]) => {
    const pct = (p * 100).toFixed(1);
    const col = CLASS_COLORS[cls] || "#38bdf8";
    probList.innerHTML += `
      <div class="prob-row">
        <span>${cls}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${pct}%;background:${col};"></div></div>
        <span style="text-align:right;">${pct}%</span>
      </div>
    `;
  });

  const binPct = (bm.tumour_probability * 100).toFixed(1);
  const noPct = (100 - parseFloat(binPct)).toFixed(1);
  const isTumourBin = bm.predicted_class === "Tumour";
  $("binaryPred").textContent = `${bm.predicted_class} (${isTumourBin ? binPct : noPct}%)`;
  $("binaryPred").style.color = isTumourBin ? "var(--accent-coral)" : "var(--accent-mint)";
  $("binaryScoreTxt").textContent = `${binPct}% Tumour probability`;

  $("binaryProbList").innerHTML = `
    <div class="prob-row">
      <span>Tumour</span>
      <div class="prob-track"><div class="prob-fill" style="width:${binPct}%;background:var(--accent-coral);"></div></div>
      <span style="text-align:right;">${binPct}%</span>
    </div>
    <div class="prob-row">
      <span>No Tumour</span>
      <div class="prob-track"><div class="prob-fill" style="width:${noPct}%;background:var(--accent-mint);"></div></div>
      <span style="text-align:right;">${noPct}%</span>
    </div>
  `;

  if (fc.converted_binary !== bm.predicted_class) {
    $("duelInsight").innerHTML = `<strong style="color:var(--accent-amber);">Divergence:</strong> 4-Class predicts ${fc.converted_binary}, whereas Binary predicts ${bm.predicted_class}.`;
  } else {
    $("duelInsight").textContent = `Consensus: ${bm.predicted_class} · ${data.lesion_3d.region}.`;
  }

  $("stress4Pred").textContent = `${top4.toUpperCase()} → ${fc.converted_binary}`;
  $("stress4Pred").style.color = CLASS_COLORS[top4] || "#38bdf8";
  $("stress4Sub").textContent = `Tumour likelihood (1 - P(no)): ${(fc.converted_tumour_prob * 100).toFixed(1)}%`;

  $("stressBinPred").textContent = bm.predicted_class;
  $("stressBinPred").style.color = isTumourBin ? "var(--accent-coral)" : "var(--accent-mint)";
  $("stressBinSub").textContent = `Direct Sigmoid score: ${binPct}%`;

  const tel = data.image_telemetry;
  $("telRes").textContent = tel.original_resolution;
  $("telMean").textContent = tel.mean_intensity;
  $("telStd").textContent = tel.contrast_std;
  $("telAsym").textContent = tel.hemisphere_asymmetry;

  if (brainEngine) {
    brainEngine.setLesion(data.lesion_3d, top4, parseFloat(top4Pct));
  }
}

// ---------------------------------------------------------------------------
// BENCHMARKS, KPI STRIP & TOPOLOGY
// ---------------------------------------------------------------------------
async function loadProjectData() {
  const res = await fetch("/api/project-data");
  projectData = await res.json();

  const synced = Boolean(projectData.colab_synced);
  $("dataStatusText").textContent = synced
    ? "Live Colab JSON Synced"
    : "Reference Mode";

  $("syncBannerTitle").textContent = synced
    ? `Active Data: Live Colab Results (${projectData.experiment_log.length} Experiments · Saved Permanently)`
    : "Active Data: Baseline Reference";
  $("syncBannerSub").textContent = synced
    ? `Persisted on disk${projectData.synced_at ? ` · Last imported ${projectData.synced_at}` : ""}. All charts, tables, confusion matrix & errors below reflect your Colab run.`
    : "Import colab_results.json from Colab to save your live numbers permanently.";
  $("resetColabBtn").style.display = synced ? "inline-flex" : "none";

  renderKpiStrip();
  renderDatasetBars();
  renderExperimentChart();
  renderExperimentTable();
  renderConfusionMatrix4Class();
  renderComparisonTable();
  renderErrorAnalysis();
  updateArchitectureTopology();
}

function renderKpiStrip() {
  const comp = projectData.comparison_table;
  const kpi = $("kpiGrid");
  kpi.innerHTML = "";
  const colors = ["var(--accent-sky)", "var(--accent-indigo)", "var(--accent-mint)", "var(--accent-coral)"];
  comp.slice(0, 4).forEach((r, idx) => {
    kpi.innerHTML += `
      <div class="kpi-card">
        <div class="kpi-label">${r.model}</div>
        <div class="kpi-value" style="color:${colors[idx]};">${r.accuracy}%</div>
        <div class="kpi-sub">${r.dataset} · F1 ${r.f1}%</div>
      </div>
    `;
  });
}

function renderDatasetBars() {
  const dsMain = projectData.project.main_dataset;
  const dsCross = projectData.project.cross_dataset;
  const el = $("datasetBars");
  el.innerHTML = `<div style="font-size:12.5px;color:var(--accent-sky);font-weight:600;margin-bottom:10px;">Main Dataset (${dsMain.total_images.toLocaleString()} MRIs · 4 Classes)</div>`;

  dsMain.classes.forEach((c) => {
    const pct = ((c.count / 2100) * 100).toFixed(1);
    el.innerHTML += `
      <div class="prob-row" style="grid-template-columns:104px 1fr 56px;margin-bottom:8px;">
        <span>${c.name}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${pct}%;background:${c.color};"></div></div>
        <span style="text-align:right;">${c.count}</span>
      </div>
    `;
  });

  el.innerHTML += `<div style="font-size:12.5px;color:var(--accent-indigo);font-weight:600;margin:16px 0 10px;">Cross-Dataset: Navoneel (${dsCross.total_images} MRIs · Binary Zero-Shot)</div>`;
  dsCross.classes.forEach((c) => {
    const pct = ((c.count / 253) * 100).toFixed(1);
    el.innerHTML += `
      <div class="prob-row" style="grid-template-columns:104px 1fr 56px;margin-bottom:8px;">
        <span>${c.name}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${pct}%;background:${c.color};"></div></div>
        <span style="text-align:right;">${c.count}</span>
      </div>
    `;
  });
}

function renderExperimentChart() {
  const log = projectData.experiment_log;
  const svg = $("expChartSvg");
  const W = 600, H = 240, padL = 46, padR = 24, padT = 26, padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const allVals = log.flatMap((r) => [Number(r.val_acc), Number(r.test_acc)]).filter((n) => !Number.isNaN(n));
  const rawMin = allVals.length ? Math.min(...allVals) : 70;
  const minAcc = Math.max(0, Math.floor((rawMin - 5) / 10) * 10);
  const maxAcc = 100;

  const xPos = (i) => padL + (i / Math.max(1, log.length - 1)) * plotW;
  const yPos = (v) => padT + ((maxAcc - Math.max(minAcc, Math.min(maxAcc, v))) / Math.max(1, maxAcc - minAcc)) * plotH;

  let html = "";
  const steps = 5;
  for (let s = 0; s <= steps; s++) {
    const tick = Math.round(minAcc + (s / steps) * (maxAcc - minAcc));
    const y = yPos(tick);
    html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3,3" />`;
    html += `<text x="${padL - 8}" y="${y + 4}" fill="#94a3b8" font-size="11" text-anchor="end">${tick}%</text>`;
  }

  const valPts = log.map((r, i) => `${xPos(i)},${yPos(r.val_acc)}`).join(" ");
  const testPts = log.map((r, i) => `${xPos(i)},${yPos(r.test_acc)}`).join(" ");

  html += `<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${valPts}" />`;
  html += `<polyline fill="none" stroke="#34d399" stroke-width="2.5" points="${testPts}" />`;

  log.forEach((r, i) => {
    const x = xPos(i);
    const yt = yPos(r.test_acc);
    html += `<circle cx="${x}" cy="${yPos(r.val_acc)}" r="4.5" fill="#38bdf8" />`;
    html += `<circle cx="${x}" cy="${yt}" r="4.5" fill="#34d399" />`;
    html += `<text x="${x}" y="${Math.max(16, yt - 9)}" fill="#a7f3d0" font-size="10" text-anchor="middle">${r.test_acc}%</text>`;
    html += `<text x="${x}" y="${H - 10}" fill="#cbd5e1" font-size="11" text-anchor="middle">Exp ${r.exp}</text>`;
  });

  html += `<circle cx="442" cy="14" r="4" fill="#38bdf8"/><text x="452" y="18" fill="#cbd5e1" font-size="11.5">Val Acc</text>`;
  html += `<circle cx="518" cy="14" r="4" fill="#34d399"/><text x="528" y="18" fill="#cbd5e1" font-size="11.5">Test Acc</text>`;
  svg.innerHTML = html;
}

function renderExperimentTable() {
  const tbody = $("expLogTable").querySelector("tbody");
  tbody.innerHTML = "";
  projectData.experiment_log.forEach((r) => {
    tbody.innerHTML += `
      <tr>
        <td><span class="badge">Exp ${r.exp}</span></td>
        <td><strong>${r.changed}</strong></td>
        <td style="color:var(--text-secondary);">${r.expected}</td>
        <td style="font-family:var(--font-mono);">${Number(r.params).toLocaleString()}</td>
        <td style="font-family:var(--font-mono);color:var(--accent-mint);">${r.val_acc}% / ${r.test_acc}%</td>
        <td style="color:var(--text-secondary);">${r.learned}</td>
      </tr>
    `;
  });
}

function renderConfusionMatrix4Class() {
  const { labels, matrix, note } = projectData.confusion_matrix_4class;
  const maxVal = Math.max(...matrix.flat(), 1);
  const offVals = [];
  matrix.forEach((row, r) => row.forEach((v, c) => { if (r !== c) offVals.push(v); }));
  const maxOff = Math.max(...offVals, 1);
  const container = $("cm4Container");

  let html = `<div class="cm-grid" style="grid-template-columns:92px repeat(4,1fr);">`;
  html += `<div class="cm-head">True \\ Pred</div>`;
  labels.forEach((l) => { html += `<div class="cm-head">${l}</div>`; });

  matrix.forEach((row, rIdx) => {
    html += `<div class="cm-head" style="text-align:right;padding-right:8px;">${labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const intensity = val / maxVal;
      const isDiag = rIdx === cIdx;
      const bg = isDiag
        ? `rgba(56, 189, 248, ${(0.18 + intensity * 0.50).toFixed(2)})`
        : val > 0
        ? `rgba(251, 113, 133, ${(0.12 + (val / maxOff) * 0.48).toFixed(2)})`
        : `rgba(255, 255, 255, 0.03)`;
      html += `<div class="cm-cell" style="background:${bg};">${val}</div>`;
    });
  });
  html += `</div>`;
  container.innerHTML = html;
  $("cm4Note").textContent = note || "";
  if ($("researchConclusionText")) {
    $("researchConclusionText").textContent = projectData.research_conclusion || "";
  }
}

function renderComparisonTable() {
  const tbody = $("comparisonTable").querySelector("tbody");
  tbody.innerHTML = "";
  projectData.comparison_table.forEach((r) => {
    const isCross = r.dataset.toLowerCase().includes("cross");
    tbody.innerHTML += `
      <tr>
        <td><strong>${r.model}</strong></td>
        <td><span class="badge ${isCross ? "badge-rose" : "badge-emerald"}">${r.dataset}</span></td>
        <td style="font-family:var(--font-mono);font-weight:700;">${r.accuracy}%</td>
        <td style="font-family:var(--font-mono);">${r.precision}%</td>
        <td style="font-family:var(--font-mono);">${r.recall}%</td>
        <td style="font-family:var(--font-mono);">${r.f1}%</td>
      </tr>
    `;
  });
}

function renderErrorAnalysis() {
  const grid = $("errorGrid");
  grid.innerHTML = "";
  projectData.error_analysis.forEach((e) => {
    grid.innerHTML += `
      <div class="error-card">
        <div class="error-card-top">
          <span class="badge badge-rose">Case #${e.id}</span>
          <span style="color:var(--text-secondary);">${e.file} · ${e.conf}%</span>
        </div>
        <div style="font-size:12.5px;">
          True: <strong style="color:var(--accent-mint);">${e.true}</strong> →
          Pred: <strong style="color:var(--accent-coral);">${e.pred}</strong>
        </div>
        <p>${e.reason}</p>
      </div>
    `;
  });
}

function updateArchitectureTopology() {
  const blocks = parseInt($("simBlocks").value, 10);
  const drop = parseFloat($("simDrop").value);
  const k = parseInt($("simKernel").value, 10);
  const head = parseInt($("simHead").value, 10);
  const useBN = $("simBN").checked;

  $("simBlocksVal").textContent = blocks;
  $("simDropVal").textContent = drop.toFixed(2);

  const filterChoices = [32, 64, 128, 256].slice(0, blocks);
  const layers = [
    { name: "Input + Rescaling(1./255)", shape: "128×128×3", params: 0, role: "Standardizes MRI pixel intensities to [0, 1]" },
  ];

  let inCh = 3, dim = 128, totalParams = 0;
  filterChoices.forEach((f, idx) => {
    const convParams = (k * k * inCh + 1) * f;
    const bnParams = useBN ? 4 * f : 0;
    const blockParams = convParams + bnParams;
    totalParams += blockParams;
    dim = Math.floor(dim / 2);
    layers.push({
      name: `Block ${idx + 1}: Conv2D(${f}, ${k}×${k}, ReLU)${useBN ? " + BN" : ""} + MaxPool`,
      shape: `${dim}×${dim}×${f}`,
      params: blockParams,
      role: idx === 0 ? "Edges & skull boundaries" : idx === 1 ? "Ventricles & tissue contrast" : "Lesion morphology",
    });
    inCh = f;
  });

  layers.push({ name: "GlobalAveragePooling2D()", shape: `${inCh}`, params: 0, role: "Spatial pooling preventing overfitting" });
  const denseParams = (inCh + 1) * 128;
  totalParams += denseParams;
  layers.push({
    name: `Dense(128, ReLU)${drop > 0 ? ` + Dropout(${drop.toFixed(1)})` : ""}`,
    shape: "128",
    params: denseParams,
    role: drop > 0 ? `${Math.round(drop * 100)}% activation dropout` : "No dropout active",
  });

  const outParams = (128 + 1) * head;
  totalParams += outParams;
  layers.push({
    name: head === 4 ? "Dense(4, activation='softmax')" : "Dense(1, activation='sigmoid')",
    shape: `${head}`,
    params: outParams,
    role: head === 4 ? "4-class subtype probabilities" : "Direct binary tumour probability",
  });

  $("simTotalParams").textContent = `${totalParams.toLocaleString()} params`;
  const pipeEl = $("layerPipeline");
  pipeEl.innerHTML = "";
  layers.forEach((l) => {
    pipeEl.innerHTML += `
      <div class="layer-node">
        <div><strong>${l.name}</strong><small>${l.role}</small></div>
        <div class="layer-meta"><div>${l.shape}</div><div style="color:var(--text-secondary);">${l.params.toLocaleString()} p</div></div>
      </div>
    `;
  });

  $("simCodeBox").textContent =
`model = build_mri_cnn(
    num_classes=${head},
    num_blocks=${blocks},
    kernel_size=(${k}, ${k}),
    use_bn=${useBN ? "True" : "False"},
    use_dropout=${drop > 0 ? "True" : "False"},
    dropout_rate=${drop.toFixed(1)},
    use_augmentation=True
)`;
}

function initListeners() {
  $("uploadMriBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    $("mriFileInput").click();
  });

  $("mriDropzone").addEventListener("click", () => $("mriFileInput").click());

  $("mriFileInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleUploadedFile(file);
    e.target.value = "";
  });

  const dz = $("mriDropzone");
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleUploadedFile(file);
  });

  // Feature map switcher
  document.querySelectorAll("#mapSwitcher .map-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#mapSwitcher .map-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeMapType = btn.dataset.map;
      updateActiveFeatureMap();
    });
  });

  // Debounced Threshold Slider
  $("thresholdSlider").addEventListener("input", (e) => {
    activeScan.threshold = parseFloat(e.target.value);
    $("thresholdVal").textContent = activeScan.threshold.toFixed(2);
    scheduleAnalysis(65);
  });

  // Debounced Domain Stress Sliders
  const updateStressLabels = () => {
    $("stBrightVal").textContent = $("stBright").value;
    $("stContrastVal").textContent = `${parseFloat($("stContrast").value).toFixed(2)}×`;
    $("stNoiseVal").textContent = $("stNoise").value;
    $("stBorderVal").textContent = `${Math.round(parseFloat($("stBorder").value) * 100)}%`;
  };
  ["stBright", "stContrast", "stNoise", "stBorder"].forEach((id) => {
    $(id).addEventListener("input", () => {
      updateStressLabels();
      scheduleAnalysis(65);
    });
  });

  $("resetStressBtn").addEventListener("click", () => {
    $("stBright").value = 0;
    $("stContrast").value = 1;
    $("stNoise").value = 0;
    $("stBorder").value = 0;
    updateStressLabels();
    runCurrentAnalysis();
  });

  $("importColabBtn").addEventListener("click", () => $("colabJsonInput").click());
  $("colabJsonInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/import-colab-results", { method: "POST", body: fd });
    e.target.value = "";
    if (res.ok) {
      const info = await res.json();
      await loadProjectData();
      showToast(`Saved permanently: ${info.experiments} experiments & ${info.error_cases} error cases!`);
      // Switch to Benchmarks tab so user immediately sees their updated charts & tables
      document.querySelectorAll("#navTabs .nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === "benchmarks"));
      document.querySelectorAll(".tab-view").forEach((v) => v.classList.toggle("active", v.id === "tab-benchmarks"));
    } else {
      showError("Invalid colab_results.json file.");
    }
  });

  $("resetColabBtn").addEventListener("click", async () => {
    await fetch("/api/reset-colab-results", { method: "POST" });
    await loadProjectData();
    showToast("Reverted to baseline reference numbers.");
  });

  ["simBlocks", "simDrop", "simKernel", "simHead", "simBN"].forEach((id) => {
    $(id).addEventListener("input", updateArchitectureTopology);
    $(id).addEventListener("change", updateArchitectureTopology);
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  initBrainViewport();
  initListeners();
  await Promise.all([loadSamples(), loadProjectData()]);
});
