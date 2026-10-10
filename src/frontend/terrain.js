import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const el = Object.fromEntries([
  'fileSelect', 'tensorCount', 'search', 'tensorList', 'tensorName', 'tensorInfo',
  'backButton', 'resetButton', 'error', 'scene', 'regionLabel', 'coverageLabel',
  'loading', 'hoverInfo', 'zoomButton', 'selectionInfo', 'axisRow', 'axisCol', 'readDescription', 'spatialLabel'
].map(id => [id, document.getElementById(id)]));

const state = {
  file: null, manifest: null, tensor: null, region: null, history: [],
  prefix: [], terrain: null, selected: null, request: 0, selectionRequest: 0,
};

const WIDTH = 110;
const DEPTH = 82;
const HEIGHT = 22;
const SINGLE_AXIS_HALF_SPAN = 22;
const fmt = value => Number(value).toLocaleString('en-US');
const fmtValue = value => Number(value).toPrecision(7);
const rangeText = (first, end) => first + 1 === end ? fmt(first) : `${fmt(first)}–${fmt(end - 1)}`;
const api = (route, params) => `${route}?${new URLSearchParams(params)}`;

async function getJson(url) {
  const response = await fetch(url, { cache: 'no-store' });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `${response.status} ${response.statusText}`);
  return data;
}
function showError(message) { el.error.textContent = message; el.error.hidden = false; }
function clearError() { el.error.hidden = true; }

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101d27);
const camera = new THREE.PerspectiveCamera(43, 1, 0.1, 1000);
camera.up.set(0, 0, 1);
camera.position.set(105, 115, 88);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
el.scene.append(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.49;
controls.minDistance = 30;
controls.maxDistance = 360;
controls.target.set(0, 0, 0);
const ambient = new THREE.HemisphereLight(0xc7f5ef, 0x152535, 2.1);
ambient.position.set(0, 0, 100);
scene.add(ambient);
const sunlight = new THREE.DirectionalLight(0xfff0d6, 2.2);
sunlight.position.set(-45, 35, 100);
scene.add(sunlight);
const grid = new THREE.GridHelper(124, 12, 0x5a8081, 0x344d57);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0;
grid.material.depthTest = true;
grid.material.depthWrite = false;
grid.renderOrder = -1;
scene.add(grid);
const material = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.86, metalness: 0.02, transparent: false, opacity: 1, depthWrite: true });
const pickLineMaterial = new THREE.LineBasicMaterial({ visible: false });
const marker = new THREE.Mesh(new THREE.SphereGeometry(1.3, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffefd2 }));
marker.visible = false;
scene.add(marker);
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let terrainMesh = null;
let terrainPick = null;

let compactView = null;
function resizeScene() {
  const width = el.scene.clientWidth;
  const height = el.scene.clientHeight;
  if (!width || !height) return;
  const compact = width < 600;
  if (compact !== compactView) {
    compactView = compact;
    camera.position.set(...(compact ? [165, 180, 140] : [105, 115, 88]));
    controls.target.set(0, 0, 0);
    controls.update();
  }
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
}
new ResizeObserver(resizeScene).observe(el.scene);
resizeScene();
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();

function clearMesh() {
  if (terrainMesh) {
    scene.remove(terrainMesh);
    terrainMesh.geometry.dispose();
    terrainMesh = null;
  }
  if (terrainPick) {
    terrainPick.geometry.dispose();
    terrainPick = null;
  }
  marker.visible = false;
}

function buildSurface(data) {
  clearMesh();
  const [rawRows, rawCols] = data.grid_shape;
  const rows = Math.max(rawRows, 2);
  const cols = Math.max(rawCols, 2);
  const positions = new Float32Array(rows * cols * 3);
  const colors = new Float32Array(rows * cols * 3);
  const indices = new Uint32Array((rows - 1) * (cols - 1) * 6);
  const maxAbs = Math.max(Math.abs(data.summary.mean_min), Math.abs(data.summary.mean_max), 1e-12);
  const neutral = new THREE.Color(0x6d8993);
  const positive = new THREE.Color(0x67f1bc);
  const negative = new THREE.Color(0xf6a06c);
  const tint = new THREE.Color();

  for (let row = 0; row < rows; row++) {
    const sourceRow = Math.min(row, rawRows - 1);
    const rowCenter = (data.row_edges[sourceRow] + data.row_edges[sourceRow + 1]) / 2;
    const y = rawRows === 1 ? (row === 0 ? -SINGLE_AXIS_HALF_SPAN : SINGLE_AXIS_HALF_SPAN)
      : ((rowCenter - data.region[0]) / (data.region[1] - data.region[0]) - 0.5) * DEPTH;
    for (let col = 0; col < cols; col++) {
      const sourceCol = Math.min(col, rawCols - 1);
      const colCenter = (data.col_edges[sourceCol] + data.col_edges[sourceCol + 1]) / 2;
      const x = rawCols === 1 ? (col === 0 ? -SINGLE_AXIS_HALF_SPAN : SINGLE_AXIS_HALF_SPAN)
        : ((colCenter - data.region[2]) / (data.region[3] - data.region[2]) - 0.5) * WIDTH;
      const value = data.values[sourceRow][sourceCol];
      const at = (row * cols + col) * 3;
      positions[at] = x;
      positions[at + 1] = y;
      positions[at + 2] = (value / maxAbs) * HEIGHT;
      tint.copy(neutral).lerp(value < 0 ? negative : positive, Math.min(1, Math.abs(value) / maxAbs));
      colors[at] = tint.r;
      colors[at + 1] = tint.g;
      colors[at + 2] = tint.b;
    }
  }
  let at = 0;
  for (let row = 0; row < rows - 1; row++) {
    for (let col = 0; col < cols - 1; col++) {
      const a = row * cols + col;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      indices.set([a, c, b, b, c, d], at);
      at += 6;
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeVertexNormals();
  terrainMesh = new THREE.Mesh(geometry, material);
  scene.add(terrainMesh);
}

function buildCurve(data) {
  clearMesh();
  const count = data.grid_shape[1];
  const maxAbs = Math.max(Math.abs(data.summary.mean_min), Math.abs(data.summary.mean_max), 1e-12);
  const neutral = new THREE.Color(0x6d8993);
  const positive = new THREE.Color(0x67f1bc);
  const negative = new THREE.Color(0xf6a06c);
  const points = [];
  const pointColors = [];
  for (let col = 0; col < count; col++) {
    const center = (data.col_edges[col] + data.col_edges[col + 1]) / 2;
    const x = ((center - data.region[2]) / (data.region[3] - data.region[2]) - 0.5) * WIDTH;
    const value = data.values[0][col];
    points.push(new THREE.Vector3(x, 0, (value / maxAbs) * HEIGHT));
    pointColors.push(neutral.clone().lerp(value < 0 ? negative : positive, Math.min(1, Math.abs(value) / maxAbs)));
  }

  let geometry;
  if (count === 1) {
    geometry = new THREE.SphereGeometry(1.4, 12, 8);
    geometry.translate(points[0].x, 0, points[0].z);
    const colors = new Float32Array(geometry.attributes.position.count * 3);
    for (let i = 0; i < geometry.attributes.position.count; i++) pointColors[0].toArray(colors, i * 3);
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  } else {
    // The tube centerline connects every sampled value without smoothing it.
    const sides = 8;
    const radius = 0.65;
    const positions = new Float32Array(count * (sides + 1) * 3);
    const colors = new Float32Array(positions.length);
    const indices = new Uint32Array((count - 1) * sides * 6);
    const tangent = new THREE.Vector3();
    const sideways = new THREE.Vector3();
    for (let i = 0; i < count; i++) {
      tangent.subVectors(points[Math.min(i + 1, count - 1)], points[Math.max(i - 1, 0)]).normalize();
      sideways.set(-tangent.z, 0, tangent.x);
      for (let side = 0; side <= sides; side++) {
        const angle = side * Math.PI * 2 / sides;
        const at = (i * (sides + 1) + side) * 3;
        positions[at] = points[i].x + sideways.x * Math.sin(angle) * radius;
        positions[at + 1] = Math.cos(angle) * radius;
        positions[at + 2] = points[i].z + sideways.z * Math.sin(angle) * radius;
        pointColors[i].toArray(colors, at);
      }
    }
    let at = 0;
    for (let i = 0; i < count - 1; i++) {
      for (let side = 0; side < sides; side++) {
        const a = i * (sides + 1) + side;
        const b = a + sides + 1;
        indices.set([a, b, a + 1, a + 1, b, b + 1], at);
        at += 6;
      }
    }
    geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    geometry.computeVertexNormals();
  }
  terrainMesh = new THREE.Mesh(geometry, material);
  if (count > 1) terrainPick = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), pickLineMaterial);
  scene.add(terrainMesh);
}

function renderTensorList() {
  if (!state.manifest) return;
  const term = el.search.value.trim().toLowerCase();
  const tensors = state.manifest.tensors.filter(tensor => tensor.name.toLowerCase().includes(term));
  el.tensorCount.textContent = `${fmt(tensors.length)} / ${fmt(state.manifest.tensors.length)}`;
  const fragment = document.createDocumentFragment();
  for (const tensor of tensors) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = `tensor-item${state.tensor?.name === tensor.name ? ' active' : ''}`;
    button.setAttribute('role', 'option');
    button.setAttribute('aria-selected', state.tensor?.name === tensor.name ? 'true' : 'false');
    const name = document.createElement('span');
    name.className = 'tensor-item-name';
    name.textContent = tensor.name;
    const info = document.createElement('span');
    info.className = 'tensor-item-info';
    info.textContent = `${tensor.dtype} · [${tensor.shape.join(', ')}]`;
    button.append(name, info);
    button.addEventListener('click', () => selectTensor(tensor));
    fragment.append(button);
  }
  if (!tensors.length) {
    const empty = document.createElement('div');
    empty.className = 'empty-list';
    empty.textContent = 'No matching tensors.';
    fragment.append(empty);
  }
  el.tensorList.replaceChildren(fragment);
}

function clearSelection() {
  state.selected = null;
  marker.visible = false;
  el.zoomButton.disabled = true;
  el.selectionInfo.textContent = state.tensor?.shape.length === 1
    ? 'Click the curve to inspect its source indices.'
    : 'Click a point on the terrain to inspect its source rows and columns.';
}

function updateRegionLabels(data) {
  const whole = state.region[0] === 0 && state.region[1] === state.matrixRows &&
    state.region[2] === 0 && state.region[3] === state.matrixCols;
  el.regionLabel.textContent = whole ? 'Whole tensor' : state.tensor.shape.length === 1
    ? `Indices ${rangeText(state.region[2], state.region[3])}`
    : `Rows ${rangeText(state.region[0], state.region[1])} · columns ${rangeText(state.region[2], state.region[3])}`;
  const widestRow = Math.max(...data.row_edges.slice(1).map((edge, i) => edge - data.row_edges[i]));
  const widestCol = Math.max(...data.col_edges.slice(1).map((edge, i) => edge - data.col_edges[i]));
  const binSize = widestRow * widestCol;
  const pointName = state.tensor.shape.length === 1 ? 'curve point' : 'terrain point';
  el.coverageLabel.textContent = binSize === 1
    ? `Each ${pointName} is one exact weight.`
    : `Each ${pointName} averages nearby weights (up to ${fmt(binSize)} per point). All ${fmt(data.covered_values)} values are included.`;
  el.backButton.disabled = state.history.length === 0;
}

async function loadRegion(region) {
  if (!state.tensor) return;
  const request = ++state.request;
  clearSelection();
  el.hoverInfo.hidden = true;
  el.loading.hidden = false;
  clearError();
  try {
    const data = await getJson(api('/api/safetensors/terrain', {
      file: state.file, name: state.tensor.name,
      row_start: region[0], row_end: region[1], col_start: region[2], col_end: region[3],
      grid_rows: 128, grid_cols: state.tensor.shape.length === 1 ? Math.min(state.matrixCols, 4096) : 128,
      prefix: state.prefix.join(',')
    }));
    if (request !== state.request) return;
    state.region = region;
    state.terrain = data;
    if (state.tensor.shape.length === 1) buildCurve(data);
    else buildSurface(data);
    updateRegionLabels(data);
    el.loading.hidden = true;
  } catch (error) {
    if (request !== state.request) return;
    el.loading.hidden = true;
    showError(error.message);
  }
}

function selectTensor(tensor) {
  state.tensor = tensor;
  state.prefix = tensor.shape.slice(0, -2).map(() => 0);
  [state.matrixRows, state.matrixCols] = tensor.shape.length >= 2
    ? tensor.shape.slice(-2) : [1, tensor.shape[0] || 1];
  state.history = [];
  state.region = [0, state.matrixRows, 0, state.matrixCols];
  el.tensorName.textContent = tensor.name;
  el.tensorInfo.textContent = `${tensor.dtype} · shape [${tensor.shape.join(', ')}] · ${fmt(tensor.elements)} weights`;
  const isCurve = tensor.shape.length === 1;
  el.spatialLabel.textContent = isCurve ? 'SPATIAL VIEW / INDEX × VALUE' : 'SPATIAL VIEW / ROW × COLUMN × VALUE';
  el.axisRow.hidden = isCurve;
  el.axisCol.textContent = isCurve ? 'INDEX POSITION →' : 'COLUMN POSITION →';
  el.readDescription.textContent = isCurve
    ? 'Index sets X position and signed weight sets Z height above or below the fixed Z = 0 grid. The curve includes every value. Click it, then zoom into an area to resolve individual weights.'
    : 'Columns and rows set X and Y position. Mean signed weight sets Z height above or below the fixed Z = 0 grid; color shows its sign. The overview includes every value. Click the surface, then zoom into that area to resolve individual weights.';
  renderTensorList();
  loadRegion(state.region);
}

async function loadFile(path) {
  const request = ++state.request;
  state.file = path;
  state.tensor = null;
  clearMesh();
  clearError();
  try {
    const manifest = await getJson(api('/api/safetensors/manifest', { file: path }));
    if (request !== state.request) return;
    state.manifest = manifest;
    el.search.value = '';
    renderTensorList();
    const preferredTensor = new URLSearchParams(location.search).get('tensor');
    if (manifest.tensors.length) selectTensor(manifest.tensors.find(t => t.name === preferredTensor) || manifest.tensors[0]);
  } catch (error) { showError(error.message); }
}

function surfacePoint(event) {
  if (!terrainMesh || !state.terrain) return null;
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  raycaster.params.Line.threshold = 2.4;
  const hit = raycaster.intersectObject(terrainPick || terrainMesh, false)[0];
  if (!hit) return null;
  const [rows, cols] = state.terrain.grid_shape;
  const data = state.terrain;
  const sourceCol = data.region[2] + ((hit.point.x / WIDTH) + 0.5) * (data.region[3] - data.region[2]);
  const sourceRow = data.region[0] + ((hit.point.y / DEPTH) + 0.5) * (data.region[1] - data.region[0]);
  const nearestBin = (edges, position, count) => {
    if (count === 1) return 0;
    let closest = 0;
    let distance = Infinity;
    for (let i = 0; i < count; i++) {
      const delta = Math.abs((edges[i] + edges[i + 1]) / 2 - position);
      if (delta < distance) { distance = delta; closest = i; }
    }
    return closest;
  };
  const col = nearestBin(data.col_edges, sourceCol, cols);
  const row = nearestBin(data.row_edges, sourceRow, rows);
  return {
    row, col,
    bounds: [data.row_edges[row], data.row_edges[row + 1], data.col_edges[col], data.col_edges[col + 1]],
    mean: data.values[row][col], min: data.minimums[row][col], max: data.maximums[row][col],
    position: hit.point.clone()
  };
}

function describeSelection(point) {
  const [rowStart, rowEnd, colStart, colEnd] = point.bounds;
  const count = (rowEnd - rowStart) * (colEnd - colStart);
  const grid = document.createElement('div');
  grid.className = 'selection-grid';
  let valueField;
  for (const [label, value] of [
    ...(state.tensor.shape.length === 1 ? [] : [['Rows', rangeText(rowStart, rowEnd)]]),
    [state.tensor.shape.length === 1 ? 'Indices' : 'Columns', rangeText(colStart, colEnd)],
    [count === 1 ? 'Value' : 'Mean value', count === 1 ? String(point.mean) : fmtValue(point.mean)],
    ['Range', count === 1 ? String(point.mean) : `${fmtValue(point.min)} to ${fmtValue(point.max)}`],
    ['Weights here', fmt(count)],
  ]) {
    const key = document.createElement('span');
    key.textContent = label;
    const detail = document.createElement('strong');
    detail.textContent = value;
    if (label === 'Value') valueField = detail;
    grid.append(key, detail);
  }
  el.selectionInfo.replaceChildren(grid);
  el.zoomButton.disabled = count === 1 || point.bounds.every((value, index) => value === state.region[index]);
  if (count === 1) {
    const request = ++state.selectionRequest;
    getJson(api('/api/safetensors/matrix', {
      file: state.file, name: state.tensor.name,
      row: rowStart, col: colStart, rows: 1, cols: 1, prefix: state.prefix.join(',')
    })).then(data => {
      if (request !== state.selectionRequest || state.selected !== point) return;
      const raw = data.cells[0][0];
      valueField.textContent = raw.value;
      for (const [label, value] of [['Raw bytes', raw.hex], ['File offset', fmt(raw.file_offset)]]) {
        const key = document.createElement('span');
        key.textContent = label;
        const detail = document.createElement('strong');
        detail.textContent = value;
        grid.append(key, detail);
      }
    }).catch(showError);
  }
}

let pointerDown = null;
renderer.domElement.addEventListener('pointerdown', event => { pointerDown = [event.clientX, event.clientY]; });
renderer.domElement.addEventListener('pointerup', event => {
  const start = pointerDown;
  pointerDown = null;
  if (!start || Math.hypot(event.clientX - start[0], event.clientY - start[1]) > 5) return;
  const point = surfacePoint(event);
  if (!point) return;
  state.selected = point;
  marker.position.copy(point.position);
  marker.position.z += 1.8;
  marker.visible = true;
  describeSelection(point);
});
renderer.domElement.addEventListener('pointermove', event => {
  if (event.buttons) { el.hoverInfo.hidden = true; return; }
  const point = surfacePoint(event);
  if (!point) { el.hoverInfo.hidden = true; return; }
  const [r0, r1, c0, c1] = point.bounds;
  el.hoverInfo.replaceChildren();
  const title = document.createElement('strong');
  title.textContent = state.tensor.shape.length === 1
    ? `Indices ${rangeText(c0, c1)}`
    : `Rows ${rangeText(r0, r1)} · columns ${rangeText(c0, c1)}`;
  const value = document.createElement('span');
  value.textContent = `Mean weight: ${fmtValue(point.mean)}`;
  el.hoverInfo.append(title, value);
  el.hoverInfo.hidden = false;
  const rect = el.scene.getBoundingClientRect();
  const left = Math.min(event.clientX - rect.left + 15, rect.width - el.hoverInfo.offsetWidth - 10);
  const top = Math.min(event.clientY - rect.top + 15, rect.height - el.hoverInfo.offsetHeight - 10);
  el.hoverInfo.style.left = `${Math.max(10, left)}px`;
  el.hoverInfo.style.top = `${Math.max(10, top)}px`;
});
renderer.domElement.addEventListener('pointerleave', () => { el.hoverInfo.hidden = true; });

el.zoomButton.addEventListener('click', () => {
  if (!state.selected || el.zoomButton.disabled) return;
  state.history.push(state.region);
  loadRegion(state.selected.bounds);
});
el.backButton.addEventListener('click', () => {
  if (state.history.length) loadRegion(state.history.pop());
});
el.resetButton.addEventListener('click', () => {
  if (!state.tensor) return;
  state.history = [];
  loadRegion([0, state.matrixRows, 0, state.matrixCols]);
});
el.search.addEventListener('input', renderTensorList);
el.fileSelect.addEventListener('change', () => loadFile(el.fileSelect.value));

(async () => {
  try {
    const data = await getJson('/api/safetensors/files');
    if (!data.files.length) throw new Error('No Safetensors files found under models_under_test/.');
    for (const file of data.files) {
      const option = document.createElement('option');
      option.value = file.path;
      option.textContent = file.path;
      el.fileSelect.append(option);
    }
    const preferred = new URLSearchParams(location.search).get('file');
    if (preferred && data.files.some(file => file.path === preferred)) el.fileSelect.value = preferred;
    await loadFile(el.fileSelect.value);
  } catch (error) { showError(error.message); }
})();
