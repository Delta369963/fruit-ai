/**
 * Fruit AI – script.js
 * Client-side logic: upload, webcam, inference, rendering, history.
 */

'use strict';

/* ═══════════════════════════════════════════════════
   Constants & State
═══════════════════════════════════════════════════ */
const API_BASE = '';       // same origin
const HISTORY_KEY = 'fruitai_history';
const MAX_HISTORY = 20;

// Vibrant colour palette for charts & count items
const PALETTE = [
  '#a78bfa', '#38bdf8', '#f472b6', '#34d399', '#fbbf24',
  '#fb923c', '#60a5fa', '#e879f9', '#4ade80', '#f87171',
  '#94a3b8', '#2dd4bf', '#c084fc', '#fcd34d', '#86efac',
];

let state = {
  selectedFile: null,
  lastResult: null,
  history: [],
  webcamStream: null,
};

/* ═══════════════════════════════════════════════════
   DOM References
═══════════════════════════════════════════════════ */
const $ = id => document.getElementById(id);

const dropZone        = $('drop-zone');
const fileInput       = $('file-input');
const btnBrowse       = $('btn-browse');
const btnAnalyse      = $('btn-analyse');
const btnAnalyseText  = $('btn-analyse-text');
const btnAnalyseLoad  = $('btn-analyse-loading');
const btnTheme        = $('btn-theme-toggle');
const btnHistory      = $('btn-history');
const btnClearHist    = $('btn-clear-history');
const btnDownload     = $('btn-download');
const btnErrorDismiss = $('btn-error-dismiss');
const btnWebcam       = $('btn-webcam');
const btnCapture      = $('btn-capture');
const btnWebcamClose  = $('btn-webcam-close');

const previewSection = $('preview-section');
const previewImg     = $('preview-img');
const annotatedImg   = $('annotated-img');
const tabOriginal    = $('tab-original');
const tabAnnotated   = $('tab-annotated');
const panelOriginal  = $('panel-original');
const panelAnnotated = $('panel-annotated');

const loadingOverlay = $('loading-overlay');
const stepYolo       = $('step-yolo');
const stepQwen       = $('step-qwen');
const stepMerge      = $('step-merge');

const errorBanner  = $('error-banner');
const errorMessage = $('error-message');

const resultsSection   = $('results-section');
const countsContainer  = $('counts-container');
const totalBadge       = $('total-badge');
const descriptionText  = $('description-text');
const detectionsTbody  = $('detections-tbody');
const chartCanvas      = $('chart-canvas');

const historyPanel = $('history-panel');
const historyList  = $('history-list');

const iconMoon = $('icon-moon');
const iconSun  = $('icon-sun');

const webcamPanel  = $('webcam-panel');
const webcamVideo  = $('webcam-video');
const webcamCanvas = $('webcam-canvas');

/* ═══════════════════════════════════════════════════
   Theme
═══════════════════════════════════════════════════ */
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('fruitai_theme', theme);
  iconMoon.style.display = theme === 'dark' ? 'block' : 'none';
  iconSun.style.display  = theme === 'light' ? 'block' : 'none';
}

btnTheme.addEventListener('click', () => {
  const current = document.documentElement.getAttribute('data-theme');
  applyTheme(current === 'dark' ? 'light' : 'dark');
});

// Restore saved theme
applyTheme(localStorage.getItem('fruitai_theme') || 'dark');

/* ═══════════════════════════════════════════════════
   Particle Animation
═══════════════════════════════════════════════════ */
function initParticles() {
  const container = $('particles-container');
  const emojis = ['🍎', '🍌', '🍊', '🍇', '🍓', '🍋', '🍑', '🥭', '🍍', '🥝'];
  const count = 18;

  for (let i = 0; i < count; i++) {
    const el = document.createElement('span');
    el.className = 'particle';
    const size = Math.random() * 24 + 14;
    el.style.cssText = `
      left: ${Math.random() * 100}%;
      top: ${Math.random() * 100}%;
      font-size: ${size}px;
      --dur: ${Math.random() * 4 + 4}s;
      --delay: ${Math.random() * 4}s;
      --travel: ${Math.random() * 80 + 30}px;
      animation-direction: ${Math.random() > 0.5 ? 'alternate' : 'alternate-reverse'};
    `;
    el.textContent = emojis[i % emojis.length];
    container.appendChild(el);
  }
}

initParticles();

/* ═══════════════════════════════════════════════════
   File Selection
═══════════════════════════════════════════════════ */
function setSelectedFile(file) {
  if (!file) return;
  state.selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    previewSection.hidden = false;
    // Reset annotated tab
    tabAnnotated.disabled = true;
    tabAnnotated.setAttribute('aria-selected', 'false');
    tabOriginal.setAttribute('aria-selected', 'true');
    tabOriginal.classList.add('active');
    tabAnnotated.classList.remove('active');
    panelOriginal.classList.add('active');
    panelOriginal.hidden = false;
    panelAnnotated.classList.remove('active');
    panelAnnotated.hidden = true;
  };
  reader.readAsDataURL(file);

  // Update drop zone UI
  dropZone.classList.add('has-file');
  dropZone.querySelector('.drop-zone__label').textContent = `✅ ${file.name}`;
  dropZone.querySelector('.drop-zone__sublabel').textContent =
    `${(file.size / 1024).toFixed(1)} KB`;

  // Enable analyse button
  btnAnalyse.disabled = false;
  btnAnalyse.removeAttribute('aria-disabled');
}

/* ─── Browse button ─────────────────────────────── */
btnBrowse.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('click', e => {
  if (e.target !== btnBrowse) fileInput.click();
});

dropZone.addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) setSelectedFile(fileInput.files[0]);
});

/* ─── Drag & Drop ────────────────────────────────── */
['dragenter', 'dragover'].forEach(evt =>
  dropZone.addEventListener(evt, e => { e.preventDefault(); dropZone.classList.add('drag-over'); })
);

['dragleave', 'dragend', 'drop'].forEach(evt =>
  dropZone.addEventListener(evt, () => dropZone.classList.remove('drag-over'))
);

dropZone.addEventListener('drop', e => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) setSelectedFile(file);
  else showError('Please drop an image file (JPG, PNG, WebP…)');
});

/* ═══════════════════════════════════════════════════
   Webcam
═══════════════════════════════════════════════════ */
btnWebcam.addEventListener('click', async () => {
  try {
    state.webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    webcamVideo.srcObject = state.webcamStream;
    webcamPanel.hidden = false;
    webcamPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (err) {
    showError('Camera access denied or not available.');
  }
});

btnCapture.addEventListener('click', () => {
  const { videoWidth: w, videoHeight: h } = webcamVideo;
  webcamCanvas.width = w;
  webcamCanvas.height = h;
  webcamCanvas.getContext('2d').drawImage(webcamVideo, 0, 0, w, h);
  webcamCanvas.toBlob(blob => {
    const file = new File([blob], `webcam_${Date.now()}.jpg`, { type: 'image/jpeg' });
    setSelectedFile(file);
    stopWebcam();
  }, 'image/jpeg', 0.9);
});

btnWebcamClose.addEventListener('click', stopWebcam);

function stopWebcam() {
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach(t => t.stop());
    state.webcamStream = null;
  }
  webcamPanel.hidden = true;
}

/* ═══════════════════════════════════════════════════
   Analyse
═══════════════════════════════════════════════════ */
btnAnalyse.addEventListener('click', runAnalysis);

async function runAnalysis() {
  if (!state.selectedFile) return;

  showLoading(true);
  hideError();
  resultsSection.hidden = true;

  try {
    const formData = new FormData();
    formData.append('image', state.selectedFile);

    const response = await fetch(`${API_BASE}/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || `Server error ${response.status}`);
    }

    const result = await response.json();
    state.lastResult = result;

    renderResults(result);
    saveToHistory(result, state.selectedFile);

  } catch (err) {
    showError(err.message || 'An unexpected error occurred.');
  } finally {
    showLoading(false);
  }
}

/* ═══════════════════════════════════════════════════
   Loading Steps Animation
═══════════════════════════════════════════════════ */
let loadingTimers = [];

function showLoading(show) {
  loadingOverlay.hidden = !show;
  btnAnalyseText.hidden = show;
  btnAnalyseLoad.hidden = !show;
  btnAnalyse.disabled = show;

  if (show) {
    // Reset steps
    [stepYolo, stepQwen, stepMerge].forEach(s => {
      s.classList.remove('active', 'done');
    });

    // Staggered step activation
    stepYolo.classList.add('active');
    loadingTimers.push(setTimeout(() => {
      stepYolo.classList.replace('active', 'done');
      stepQwen.classList.add('active');
    }, 1800));
    loadingTimers.push(setTimeout(() => {
      stepQwen.classList.replace('active', 'done');
      stepMerge.classList.add('active');
    }, 3500));
  } else {
    loadingTimers.forEach(clearTimeout);
    loadingTimers = [];
    btnAnalyse.disabled = false;
  }
}

/* ═══════════════════════════════════════════════════
   Render Results
═══════════════════════════════════════════════════ */
function renderResults(data) {
  const { fruit_counts, total_fruits, detections, description,
          original_image_url, annotated_image_url } = data;

  /* ── Annotated image tab ─── */
  if (annotated_image_url) {
    annotatedImg.src = annotated_image_url;
    tabAnnotated.disabled = false;
    tabAnnotated.setAttribute('aria-selected', 'true');
  }

  /* ── Fruit counts ─── */
  totalBadge.textContent = `${total_fruits} Total`;
  countsContainer.innerHTML = '';

  const maxCount = Math.max(...Object.values(fruit_counts), 1);
  const colourAssign = {};
  let colIdx = 0;

  Object.entries(fruit_counts).forEach(([name, count], i) => {
    colourAssign[name] = PALETTE[colIdx++ % PALETTE.length];
    const pct = ((count / maxCount) * 100).toFixed(1);
    const delay = i * 60;

    const item = document.createElement('div');
    item.className = 'count-item';
    item.setAttribute('role', 'listitem');
    item.style.animationDelay = `${delay}ms`;
    item.innerHTML = `
      <span class="count-dot" style="background:${colourAssign[name]}" aria-hidden="true"></span>
      <span class="count-name">${escHtml(name)}</span>
      <div class="count-bar-wrapper" aria-hidden="true">
        <div class="count-bar" style="width:0%;background:${colourAssign[name]}" data-pct="${pct}"></div>
      </div>
      <span class="count-value" aria-label="${count} detected">${count}</span>
    `;
    countsContainer.appendChild(item);
  });

  // Animate bars after a tick
  requestAnimationFrame(() => {
    document.querySelectorAll('.count-bar').forEach(bar => {
      bar.style.width = bar.dataset.pct + '%';
    });
  });

  /* ── Pie chart ─── */
  drawPieChart(fruit_counts, colourAssign);

  /* ── Description ─── */
  descriptionText.textContent = description || 'No description available.';

  /* ── Raw detections table ─── */
  detectionsTbody.innerHTML = '';
  (detections || []).forEach((det, i) => {
    const confClass = det.confidence > 0.75 ? 'conf-high' : det.confidence > 0.5 ? 'conf-med' : 'conf-low';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${i + 1}</td>
      <td style="text-transform:capitalize;font-weight:600">${escHtml(det.class)}</td>
      <td><span class="conf-pill ${confClass}">${(det.confidence * 100).toFixed(1)}%</span></td>
      <td>[${det.bbox.map(v => Math.round(v)).join(', ')}]</td>
    `;
    detectionsTbody.appendChild(tr);
  });

  resultsSection.hidden = false;
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/* ═══════════════════════════════════════════════════
   Pie Chart (Canvas, no library)
═══════════════════════════════════════════════════ */
function drawPieChart(counts, colourMap) {
  const ctx = chartCanvas.getContext('2d');
  const size = 260;
  const cx = size / 2, cy = size / 2, radius = 100;
  ctx.clearRect(0, 0, size, size);

  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  if (total === 0) return;

  let startAngle = -Math.PI / 2;
  Object.entries(counts).forEach(([name, count]) => {
    const slice = (count / total) * Math.PI * 2;

    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, radius, startAngle, startAngle + slice);
    ctx.closePath();
    ctx.fillStyle = colourMap[name] || '#888';
    ctx.fill();

    // Gap between slices
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--bg-card').trim();
    ctx.lineWidth = 2;
    ctx.stroke();

    startAngle += slice;
  });

  // Centre hole (donut)
  ctx.beginPath();
  ctx.arc(cx, cy, radius * 0.55, 0, Math.PI * 2);
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--bg-card').trim();
  ctx.fill();

  // Centre text
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--text-primary').trim();
  ctx.font = `bold 26px Inter, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(total, cx, cy - 8);
  ctx.font = `12px Inter, sans-serif`;
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--text-muted').trim();
  ctx.fillText('fruits', cx, cy + 14);
}

/* ═══════════════════════════════════════════════════
   Preview Tabs
═══════════════════════════════════════════════════ */
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    const target = tab.dataset.tab;
    document.querySelectorAll('.tab').forEach(t => {
      t.classList.toggle('active', t.dataset.tab === target);
      t.setAttribute('aria-selected', t.dataset.tab === target);
    });
    document.querySelectorAll('.preview-panel').forEach(p => {
      const active = p.id === `panel-${target}`;
      p.classList.toggle('active', active);
      p.hidden = !active;
    });
  });
});

/* ═══════════════════════════════════════════════════
   Download JSON
═══════════════════════════════════════════════════ */
btnDownload.addEventListener('click', () => {
  if (!state.lastResult) return;
  const blob = new Blob([JSON.stringify(state.lastResult, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `fruit-ai-result-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

/* ═══════════════════════════════════════════════════
   History
═══════════════════════════════════════════════════ */
function loadHistory() {
  try {
    state.history = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
  } catch { state.history = []; }
}

function saveToHistory(result, file) {
  loadHistory();
  const reader = new FileReader();
  reader.onload = e => {
    const entry = {
      id: Date.now(),
      filename: file.name,
      timestamp: new Date().toLocaleString(),
      thumbnail: e.target.result,
      result,
    };
    state.history.unshift(entry);
    if (state.history.length > MAX_HISTORY) state.history.pop();
    localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history));
    renderHistory();
  };
  reader.readAsDataURL(file);
}

function renderHistory() {
  historyList.innerHTML = '';
  if (state.history.length === 0) {
    historyList.innerHTML = '<p class="empty-state">No analyses yet. Upload an image to get started!</p>';
    return;
  }

  state.history.forEach(entry => {
    const totalFruits = entry.result.total_fruits ?? 0;
    const classes = Object.keys(entry.result.fruit_counts || {}).join(', ') || '—';

    const item = document.createElement('div');
    item.className = 'history-item';
    item.setAttribute('role', 'listitem');
    item.setAttribute('tabindex', '0');
    item.setAttribute('aria-label', `Restore analysis of ${entry.filename}`);
    item.innerHTML = `
      <img class="history-thumb" src="${entry.thumbnail}" alt="${escHtml(entry.filename)}" loading="lazy" />
      <div class="history-info">
        <div class="history-name">${escHtml(entry.filename)}</div>
        <div class="history-meta">${entry.timestamp} · ${totalFruits} fruit${totalFruits !== 1 ? 's' : ''}</div>
        <div class="history-meta">${escHtml(classes)}</div>
      </div>
    `;

    item.addEventListener('click', () => {
      state.lastResult = entry.result;
      renderResults(entry.result);
      previewImg.src = entry.thumbnail;
      previewSection.hidden = false;
      historyPanel.hidden = true;
    });
    item.addEventListener('keydown', e => { if (e.key === 'Enter') item.click(); });

    historyList.appendChild(item);
  });
}

btnHistory.addEventListener('click', () => {
  loadHistory();
  renderHistory();
  historyPanel.hidden = !historyPanel.hidden;
  if (!historyPanel.hidden) historyPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });
});

btnClearHist.addEventListener('click', () => {
  state.history = [];
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});

/* ═══════════════════════════════════════════════════
   Error Handling
═══════════════════════════════════════════════════ */
function showError(msg) {
  errorMessage.textContent = msg;
  errorBanner.hidden = false;
  errorBanner.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function hideError() {
  errorBanner.hidden = true;
  errorMessage.textContent = '';
}

btnErrorDismiss.addEventListener('click', hideError);

/* ═══════════════════════════════════════════════════
   Utilities
═══════════════════════════════════════════════════ */
function escHtml(str) {
  const div = document.createElement('div');
  div.appendChild(document.createTextNode(str || ''));
  return div.innerHTML;
}

/* ═══════════════════════════════════════════════════
   Init
═══════════════════════════════════════════════════ */
loadHistory();

// Redraw chart on theme change (colours may change)
new MutationObserver(() => {
  if (state.lastResult) {
    const colourMap = {};
    let ci = 0;
    Object.keys(state.lastResult.fruit_counts || {}).forEach(k => {
      colourMap[k] = PALETTE[ci++ % PALETTE.length];
    });
    drawPieChart(state.lastResult.fruit_counts || {}, colourMap);
  }
}).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
