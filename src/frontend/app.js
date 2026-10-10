const API = "";

function apiFetch(url, options) {
  return fetch(url, { ...options, cache: "no-store" });
}

const NEURON_R = 16;
const V_GAP = 46;
const COL_GAP = 190;
const MARGIN = 70;
// Labels live inside the zoomed <g>, so they grow as you zoom in. They're sized very
// small in diagram units (see .edge-label) and only appear past this zoom, which is
// roughly where they become legible -- below it they'd be sub-pixel noise anyway.
const WEIGHT_LABEL_MIN_SCALE = 6;

const state = {
  arch: null,
  // null, or {type:"neuron", layerIdx, neuronIdx}, or {type:"edge", layerIdx, out, in}
  // where layerIdx is the edge's *target* layer.
  selected: null,
  contentSize: { width: 800, height: 400 },
  labelsVisible: false,
};

const view = { x: 0, y: 0, scale: 1 };

const el = {
  modelSelect: document.getElementById("modelSelect"),
  modelSummary: document.getElementById("modelSummary"),
  modelError: document.getElementById("modelError"),
  canvasWrap: document.getElementById("canvasWrap"),
  svg: document.getElementById("netSvg"),
  viewport: document.getElementById("viewport"),
  neuronInfo: document.getElementById("neuronInfo"),
};

function layerLabel(li, total) {
  if (li === 0) return "input";
  if (li === total - 1) return "output";
  return `hidden ${li}`;
}

// Light neutral base tinting toward indigo for positive values, rust for negative.
// Used for both synapse weights and neuron biases, so color always means the same
// thing: sign, with intensity relative to the rest of that layer/matrix.
function colorForValue(v, maxAbs) {
  const t = Math.min(1, Math.abs(v) / (maxAbs || 1e-6));
  const base = [230, 232, 236];
  const pos = [52, 84, 209];
  const neg = [181, 80, 46];
  const target = v >= 0 ? pos : neg;
  const rgb = base.map((b, i) => Math.round(b + (target[i] - b) * t));
  return `rgb(${rgb.join(",")})`;
}

function layout() {
  const layers = state.arch.layers;
  const maxN = Math.max(...layers.map((l) => l.n));
  const totalH = (maxN - 1) * V_GAP;
  const positions = [];
  layers.forEach((layer, colIdx) => {
    const x = MARGIN + colIdx * COL_GAP;
    const yStart = MARGIN + (totalH - (layer.n - 1) * V_GAP) / 2;
    const arr = [];
    for (let i = 0; i < layer.n; i++) arr.push({ x, y: yStart + i * V_GAP });
    positions.push(arr);
  });
  return {
    positions,
    width: MARGIN * 2 + (layers.length - 1) * COL_GAP,
    height: MARGIN * 2 + totalH,
  };
}

// Every connection gets a stable number w1..wN across the whole model, walking layer
// by layer and row-major within each weight matrix (i.e. matching weight[out][in]).
function computeWeightIndexing() {
  const layers = state.arch.layers;
  const offsets = [0];
  let total = 0;
  for (let li = 1; li < layers.length; li++) {
    offsets[li] = total;
    total += layers[li].weight.length * layers[li].weight[0].length;
  }
  state.weightOffsets = offsets;
  state.totalWeights = total;
}

function weightNumber(li, o, iN) {
  const prevN = state.arch.layers[li].weight[0].length;
  return state.weightOffsets[li] + o * prevN + iN + 1;
}

// Point at parameter t on the cubic bezier used to draw a connection.
function bezierPoint(t, p0, p1, p2, p3) {
  const mt = 1 - t;
  const a = mt * mt * mt;
  const b = 3 * mt * mt * t;
  const c = 3 * mt * t * t;
  const d = t * t * t;
  return {
    x: a * p0.x + b * p1.x + c * p2.x + d * p3.x,
    y: a * p0.y + b * p1.y + c * p2.y + d * p3.y,
  };
}

// --- pan/zoom -------------------------------------------------------------

function applyView() {
  el.viewport.setAttribute("transform", `translate(${view.x},${view.y}) scale(${view.scale})`);
  const shouldShow = view.scale >= WEIGHT_LABEL_MIN_SCALE;
  if (shouldShow !== state.labelsVisible) {
    state.labelsVisible = shouldShow;
    if (state.arch) renderNetwork();
  }
}

function fitZoom() {
  const { width, height } = state.contentSize;
  const cw = el.canvasWrap.clientWidth || 800;
  const ch = el.canvasWrap.clientHeight || 500;
  view.scale = Math.max(0.1, Math.min(cw / width, ch / height) * 0.92);
  view.x = (cw - width * view.scale) / 2;
  view.y = (ch - height * view.scale) / 2;
  applyView();
}

function zoomBy(factor) {
  const cx = el.canvasWrap.clientWidth / 2;
  const cy = el.canvasWrap.clientHeight / 2;
  const wx = (cx - view.x) / view.scale;
  const wy = (cy - view.y) / view.scale;
  view.scale = Math.max(0.1, Math.min(8, view.scale * factor));
  view.x = cx - wx * view.scale;
  view.y = cy - wy * view.scale;
  applyView();
}

el.svg.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const rect = el.svg.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const wx = (mx - view.x) / view.scale;
    const wy = (my - view.y) / view.scale;
    const factor = Math.exp(-e.deltaY * 0.001);
    view.scale = Math.max(0.1, Math.min(8, view.scale * factor));
    view.x = mx - wx * view.scale;
    view.y = my - wy * view.scale;
    applyView();
  },
  { passive: false }
);

let dragging = false;
let dragMoved = false;
let lastMouse = null;
el.svg.addEventListener("mousedown", (e) => {
  dragging = true;
  dragMoved = false;
  lastMouse = [e.clientX, e.clientY];
  el.svg.classList.add("dragging");
});
window.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastMouse[0];
  const dy = e.clientY - lastMouse[1];
  if (Math.abs(dx) + Math.abs(dy) > 3) dragMoved = true;
  view.x += dx;
  view.y += dy;
  lastMouse = [e.clientX, e.clientY];
  applyView();
});
window.addEventListener("mouseup", () => {
  dragging = false;
  el.svg.classList.remove("dragging");
});

document.getElementById("zoomIn").addEventListener("click", () => zoomBy(1.25));
document.getElementById("zoomOut").addEventListener("click", () => zoomBy(0.8));
document.getElementById("zoomReset").addEventListener("click", fitZoom);
window.addEventListener("resize", () => {
  if (state.arch) fitZoom();
});

// --- model loading ----------------------------------------------------------

function showModelError(msg) {
  el.modelError.textContent = msg;
  el.modelError.hidden = false;
}
function hideModelError() {
  el.modelError.hidden = true;
}

async function loadModelList() {
  const res = await apiFetch(`${API}/api/models`);
  if (!res.ok) {
    throw new Error(
      `GET /api/models returned ${res.status}. The server is probably running older ` +
      `Python code -- close the server console window and re-run start_server.bat.`
    );
  }
  const data = await res.json();
  if (!data.models || !data.models.length) {
    throw new Error("no .pt files found in models_under_test/ -- run scripts/generate_example_models.py");
  }
  el.modelSelect.innerHTML = data.models
    .map((m) => `<option value="${m}" ${m === data.active ? "selected" : ""}>${m}</option>`)
    .join("");
}

el.modelSelect.addEventListener("change", async () => {
  const name = el.modelSelect.value;
  hideModelError();
  const res = await apiFetch(`${API}/api/models/select`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!res.ok) {
    const err = await res.json();
    showModelError(err.detail);
    await loadModelList();
    return;
  }
  state.arch = await res.json();
  onArchitectureLoaded();
});

async function loadArchitecture() {
  const res = await apiFetch(`${API}/api/model/architecture`);
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || `GET /api/model/architecture returned ${res.status}`);
  }
  state.arch = await res.json();
  onArchitectureLoaded();
}

function onArchitectureLoaded() {
  state.selected = null;
  computeWeightIndexing();
  updateModelSummary();
  el.neuronInfo.innerHTML = EMPTY_HINT;

  const { width, height } = layout();
  state.contentSize = { width, height: height + 30 };
  renderNetwork();
  fitZoom();
}

function updateModelSummary() {
  const layers = state.arch.layers;
  const shape = layers.map((l) => l.n).join(" → ");
  const params = layers
    .slice(1)
    .reduce((sum, l) => sum + l.weight.length * l.weight[0].length + l.bias.length, 0);
  el.modelSummary.textContent = `${shape} · ${params.toLocaleString()} params`;
}

// --- selection ------------------------------------------------------------

const EMPTY_HINT = `<p class="hint">Click a neuron to see its bias and incoming weights, or click a connection to see that single weight.</p>`;

function isNeuronSelected(li, ni) {
  const s = state.selected;
  return !!s && s.type === "neuron" && s.layerIdx === li && s.neuronIdx === ni;
}

function isEdgeSelected(li, o, iN) {
  const s = state.selected;
  return !!s && s.type === "edge" && s.layerIdx === li && s.out === o && s.in === iN;
}

// A neuron sitting on either end of the currently selected connection.
function isNeuronRelated(li, ni) {
  const s = state.selected;
  if (!s || s.type !== "edge") return false;
  return (s.layerIdx === li && s.out === ni) || (s.layerIdx - 1 === li && s.in === ni);
}

// With a neuron selected, everything wired to it stays lit -- both the connections
// feeding into it and the ones leaving it. With a connection selected, only that one
// does. With nothing selected, everything renders normally.
// An edge at layer li runs from layer li-1 neuron iN into layer li neuron o.
function isEdgeEmphasized(li, o, iN) {
  const s = state.selected;
  if (!s) return true;
  if (s.type === "neuron") {
    const incoming = s.layerIdx === li && s.neuronIdx === o;
    const outgoing = s.layerIdx === li - 1 && s.neuronIdx === iN;
    return incoming || outgoing;
  }
  return isEdgeSelected(li, o, iN);
}

function clearSelection() {
  if (!state.selected) return;
  state.selected = null;
  renderNetwork();
  el.neuronInfo.innerHTML = EMPTY_HINT;
}

el.svg.addEventListener("click", (e) => {
  if (dragMoved) return; // that was a pan, not a click

  const neuron = e.target.closest(".neuron");
  if (neuron) {
    const li = Number(neuron.dataset.layer);
    const ni = Number(neuron.dataset.neuron);
    state.selected = isNeuronSelected(li, ni) ? null : { type: "neuron", layerIdx: li, neuronIdx: ni };
  } else {
    const edge = e.target.closest("[data-edge]");
    if (edge) {
      const li = Number(edge.dataset.layer);
      const o = Number(edge.dataset.out);
      const iN = Number(edge.dataset.in);
      state.selected = isEdgeSelected(li, o, iN) ? null : { type: "edge", layerIdx: li, out: o, in: iN };
    } else {
      state.selected = null; // clicked empty background
    }
  }

  renderNetwork();
  if (!state.selected) {
    el.neuronInfo.innerHTML = EMPTY_HINT;
  } else if (state.selected.type === "neuron") {
    renderNeuronInfo(state.selected.layerIdx, state.selected.neuronIdx);
  } else {
    renderEdgeInfo(state.selected.layerIdx, state.selected.out, state.selected.in);
  }
});

// --- rendering ------------------------------------------------------------

function renderNetwork() {
  const { positions } = layout();
  const layers = state.arch.layers;
  const showLabels = state.labelsVisible;
  let svg = "";

  for (let li = 1; li < layers.length; li++) {
    const layer = layers[li];
    const prevLayer = layers[li - 1];
    const weight = layer.weight;
    const maxAbsW = Math.max(...weight.flat().map(Math.abs), 1e-6);
    const fromPos = positions[li - 1];
    const toPos = positions[li];

    for (let o = 0; o < layer.n; o++) {
      for (let iN = 0; iN < prevLayer.n; iN++) {
        const w = weight[o][iN];
        const emphasized = isEdgeEmphasized(li, o, iN);
        const selectedEdge = isEdgeSelected(li, o, iN);
        let cls = "edge";
        if (state.selected) cls += emphasized ? " highlighted" : " dimmed";
        if (selectedEdge) cls += " selected";
        const strokeW = 0.6 + 3.2 * (Math.abs(w) / maxAbsW);
        const color = colorForValue(w, maxAbsW);

        const p0 = { x: fromPos[iN].x + NEURON_R, y: fromPos[iN].y };
        const p3 = { x: toPos[o].x - NEURON_R, y: toPos[o].y };
        const midX = (fromPos[iN].x + toPos[o].x) / 2;
        const p1 = { x: midX, y: p0.y };
        const p2 = { x: midX, y: p3.y };
        const d = `M ${p0.x} ${p0.y} C ${p1.x} ${p1.y}, ${p2.x} ${p2.y}, ${p3.x} ${p3.y}`;

        svg += `<path class="${cls}" d="${d}" stroke="${color}" stroke-width="${strokeW}" />`;
        // Invisible fat copy so a hairline connection is still easy to click. Drawn
        // after the visible line but before the neurons, so neurons still win a click.
        svg += `<path class="edge-hit" d="${d}" data-edge="1" data-layer="${li}" data-out="${o}" data-in="${iN}" />`;

        if (showLabels && emphasized) {
          // Spread labels along the curve by source index so they don't all pile up at
          // the same midpoint x (every edge in a gap shares the same midX).
          const t = prevLayer.n > 1 ? 0.3 + 0.4 * (iN / (prevLayer.n - 1)) : 0.5;
          const pt = bezierPoint(t, p0, p1, p2, p3);
          const labelCls = selectedEdge ? "edge-label selected" : "edge-label";
          const x = pt.x.toFixed(1);
          // dy in em so the two lines stay correctly spaced at both the normal and the
          // larger selected font size.
          svg += `<text class="${labelCls}" x="${x}" y="${(pt.y - 3).toFixed(1)}">w${weightNumber(li, o, iN)}<tspan class="val" x="${x}" dy="1.15em">${w.toFixed(3)}</tspan></text>`;
        }
      }
    }
  }

  layers.forEach((_, li) => {
    const x = positions[li][0].x;
    svg += `<text class="col-label" x="${x}" y="24">${layerLabel(li, layers.length)}</text>`;
  });

  const meta = state.arch.metadata;
  layers.forEach((layer, li) => {
    // Neuron fill encodes bias -- the only per-neuron number that actually lives in a
    // weights file. The input layer has no bias, so it stays neutral.
    const biases = li === 0 ? new Array(layer.n).fill(0) : layer.bias;
    const maxAbsB = Math.max(...biases.map(Math.abs), 1e-6);
    positions[li].forEach((pos, ni) => {
      const fill = li === 0 ? "#e6e8ec" : colorForValue(biases[ni], maxAbsB);
      let ncls = "neuron";
      if (isNeuronSelected(li, ni)) ncls += " selected";
      else if (isNeuronRelated(li, ni)) ncls += " related";
      svg += `<circle class="${ncls}" cx="${pos.x}" cy="${pos.y}" r="${NEURON_R}" fill="${fill}" data-layer="${li}" data-neuron="${ni}" />`;
      let label = "";
      if (li === 0 && meta && meta.feature_names) label = meta.feature_names[ni].split(" ")[0];
      if (li === layers.length - 1 && meta && meta.class_names) label = meta.class_names[ni];
      if (label) svg += `<text class="neuron-label" x="${pos.x}" y="${pos.y + NEURON_R + 14}">${label}</text>`;
    });
  });

  el.viewport.innerHTML = svg;
}

function renderEdgeInfo(li, o, iN) {
  const layers = state.arch.layers;
  const layer = layers[li];
  const prevLayer = layers[li - 1];
  const meta = state.arch.metadata;
  const w = layer.weight[o][iN];

  const flat = layer.weight.flat().map(Math.abs);
  const maxAbs = Math.max(...flat, 1e-6);
  const rank = flat.filter((v) => v > Math.abs(w)).length + 1;

  const srcLabel =
    li - 1 === 0 && meta && meta.feature_names ? meta.feature_names[iN] : `${layerLabel(li - 1, layers.length)} #${iN}`;
  const dstLabel =
    li === layers.length - 1 && meta && meta.class_names ? meta.class_names[o] : `${layerLabel(li, layers.length)} #${o}`;

  el.neuronInfo.innerHTML = `
    <div class="weight-id">w${weightNumber(li, o, iN)}<span class="of"> of ${state.totalWeights}</span></div>
    <div class="stat"><span>connection</span><span>${srcLabel} → ${dstLabel}</span></div>
    <div class="weight-value ${w >= 0 ? "pos" : "neg"}">${w >= 0 ? "+" : ""}${w.toFixed(6)}</div>
    <div class="stat"><span>position</span><span>weight[${o}][${iN}] of ${layer.weight.length}×${layer.weight[0].length}</span></div>
    <div class="stat"><span>magnitude</span><span>${((Math.abs(w) / maxAbs) * 100).toFixed(1)}% of layer max</span></div>
    <div class="stat"><span>rank in layer</span><span>${rank} of ${flat.length}</span></div>
  `;
}

function renderNeuronInfo(li, ni) {
  const layers = state.arch.layers;
  const layer = layers[li];
  const meta = state.arch.metadata;

  if (li === 0) {
    const featureName = (meta && meta.feature_names && meta.feature_names[ni]) || `input ${ni}`;
    el.neuronInfo.innerHTML = `
      <div class="stat"><span>layer</span><span>input #${ni}</span></div>
      <div class="stat"><span>feature</span><span>${featureName}</span></div>
      <p class="hint" style="margin-top:10px">Input neurons have no bias or incoming weights &mdash; they're where values enter the network.</p>
    `;
    return;
  }

  const weights = layer.weight[ni];
  const bias = layer.bias[ni];
  const isLast = li === layers.length - 1;
  const classLabel = isLast && meta && meta.class_names ? meta.class_names[ni] : null;
  const sorted = weights
    .map((w, j) => ({ j, w, id: weightNumber(li, ni, j) }))
    .sort((a, b) => Math.abs(b.w) - Math.abs(a.w));

  el.neuronInfo.innerHTML = `
    <div class="stat"><span>layer</span><span>${layerLabel(li, layers.length)}${classLabel ? " · " + classLabel : " #" + ni}</span></div>
    <div class="stat"><span>bias</span><span>${bias.toFixed(4)}</span></div>
    <div class="stat"><span>incoming</span><span>${weights.length} weights</span></div>
    ${layer.activation ? `<div class="stat"><span>activation</span><span>${layer.activation}</span></div>` : ""}
    <p style="margin:10px 0 4px;color:var(--dim)">incoming weights (largest magnitude first)</p>
    ${sorted
      .map(
        (c) =>
          `<div class="src-row"><span><span class="wid">w${c.id}</span> ${layerLabel(li - 1, layers.length)} #${c.j}</span><span>${c.w >= 0 ? "+" : ""}${c.w.toFixed(4)}</span></div>`
      )
      .join("")}
  `;
}

async function init() {
  try {
    await loadModelList();
    await loadArchitecture();
  } catch (e) {
    // Never fail silently into a blank canvas -- put the reason on screen.
    showModelError(e.message);
    el.neuronInfo.innerHTML = `<p class="hint">Startup failed: ${e.message}</p>`;
    console.error(e);
  }
}

init();
