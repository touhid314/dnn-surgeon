import { WeightLinePlot } from './weight-line-plot.js';
import { TerrainAxes } from './terrain-axes.js';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const el = Object.fromEntries([
  'fileSelect', 'tensorCount', 'search', 'tensorList', 'tensorName', 'tensorInfo',
  'backButton', 'resetButton', 'error', 'scene', 'regionLabel', 'coverageLabel',
  'loading', 'hoverInfo', 'zoomButton', 'selectionInfo', 'axisRow', 'axisCol', 'readDescription', 'selectionPanel'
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
scene.background = new THREE.Color(0x202020);
const camera = new THREE.PerspectiveCamera(43, 1, 0.1, 1000);
camera.up.set(0, 0, 1);
camera.position.set(105, 115, 88);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.localClippingEnabled = true;
el.scene.append(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.49;
controls.minDistance = 30;
controls.maxDistance = 360;
controls.target.set(0, 0, 0);
const ambient = new THREE.HemisphereLight(0xeeeeee, 0x282828, 2.1);
ambient.position.set(0, 0, 100);
scene.add(ambient);
const sunlight = new THREE.DirectionalLight(0xfff0d6, 2.2);
sunlight.position.set(-45, 35, 100);
scene.add(sunlight);
const grid = new THREE.GridHelper(124, 12, 0x777777, 0x454545);
grid.rotation.x = Math.PI / 2;
grid.position.z = 0;
grid.material.depthTest = true;
grid.material.depthWrite = false;
grid.renderOrder = -1;
scene.add(grid);
const terrainAxes = new TerrainAxes(scene);
const material = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.86, metalness: 0.02, transparent: false, opacity: 1, depthWrite: true });
material.clippingPlanes = [new THREE.Plane(new THREE.Vector3(0, 0, 1), HEIGHT), new THREE.Plane(new THREE.Vector3(0, 0, -1), HEIGHT)];
const pickLineMaterial = new THREE.LineBasicMaterial({ visible: false });
const marker = new THREE.Mesh(new THREE.SphereGeometry(1.3, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffefd2 }));
marker.visible = false;
scene.add(marker);
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let terrainMesh = null;
let terrainPick = null;

let compactView = null;
function resetCamera() {
  const damping = controls.enableDamping;
  controls.enableDamping = false;
  camera.position.set(...(el.scene.clientWidth < 600 ? [165, 180, 140] : [105, 115, 88]));
  controls.target.set(0, 0, 0);
  controls.update();
  // Drain any orbit motion before fixing the comparison viewpoint.
  camera.position.set(...(el.scene.clientWidth < 600 ? [165, 180, 140] : [105, 115, 88]));
  controls.update();
  controls.enableDamping = damping;
}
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
  if (state.tensor?.shape.length !== 1) { terrainAxes.updateLabels(camera, el.scene.clientHeight); renderer.render(scene, camera); }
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
  terrainAxes.group.visible = true;
  const ticks = terrainAxes.update(state.surfaceScale, WIDTH, DEPTH, HEIGHT, data.region);
  el.scene.dataset.zRange = JSON.stringify([state.surfaceScale.z_min, state.surfaceScale.z_max]);
  el.scene.dataset.zTicks = JSON.stringify(ticks);
  el.scene.setAttribute('aria-label', `3D weight terrain. X: columns; Y: rows; Z: weight value. Z ticks: ${ticks.join(', ')}.`);
  const [rawRows, rawCols] = data.grid_shape;
  const rows = Math.max(rawRows, 2);
  const cols = Math.max(rawCols, 2);
  const positions = new Float32Array(rows * cols * 3);
  const colors = new Float32Array(rows * cols * 3);
  const indices = new Uint32Array((rows - 1) * (cols - 1) * 6);
  const maxAbs = Math.max(Math.abs(state.surfaceScale.z_min), Math.abs(state.surfaceScale.z_max), 1e-12);
  const valueZ = value => -HEIGHT + 2 * HEIGHT * (value-state.surfaceScale.z_min) / (state.surfaceScale.z_max-state.surfaceScale.z_min);
  grid.position.z = valueZ(0);
  grid.visible = state.surfaceScale.z_min <= 0 && state.surfaceScale.z_max >= 0;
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
      positions[at + 2] = valueZ(value);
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

const linePlot = new WeightLinePlot(el.scene, {
  hover: showPointHover,
  select: point => { state.selected = point; describeSelection(point); },
  zoom: region => { state.history.push(state.region); loadRegion(region); }
});
function setValueRange(range) {
  state.valueRange=[...range];
  state.plotScale={y_min:range[0],y_max:range[1]};
  state.surfaceScale={z_min:range[0],z_max:range[1]};
  document.getElementById('valueMin').value=range[0];
  document.getElementById('valueMax').value=range[1];
}
function redrawValueRange(range) {
  if(!state.terrain)return;
  setValueRange(range);clearSelection();clearError();
  if(state.tensor.shape.length===1)buildCurve(state.terrain);else buildSurface(state.terrain);
}
document.getElementById('valueRangeForm').addEventListener('submit',event=>{
  event.preventDefault();
  const minimum=Number(document.getElementById('valueMin').value),maximum=Number(document.getElementById('valueMax').value);
  if(!Number.isFinite(minimum)||!Number.isFinite(maximum)||minimum>=maximum){showError('Minimum value must be less than maximum value.');return;}
  redrawValueRange([minimum,maximum]);
});
document.getElementById('valueRangeAuto').addEventListener('click',()=>{if(state.defaultRange)redrawValueRange(state.defaultRange);});
function buildCurve(data) {
  clearMesh();
  terrainAxes.group.visible = false;
  linePlot.setData(data, state.matrixCols, state.plotScale);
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
  el.selectionPanel.hidden = true;
  el.selectionPanel.open = false;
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
  el.coverageLabel.textContent = 'Every plotted point is one exact weight.';
  document.getElementById('plotRowStart').value = state.region[0];
  document.getElementById('plotColStart').value = state.region[2];
  document.getElementById('plotRegionInfo').textContent = state.tensor.shape.length === 1
    ? `Exact indices ${state.region[2]}-${state.region[3]-1} / ${fmt(state.matrixCols)}`
    : `Exact rows ${state.region[0]}-${state.region[1]-1}, columns ${state.region[2]}-${state.region[3]-1} / ${fmt(state.matrixRows)} x ${fmt(state.matrixCols)}`;
  if (state.tensor.shape.length > 2) document.getElementById('plotRegionInfo').textContent += `; rows combine [${state.tensor.shape.slice(0, -1).join(' x ')}], columns = last dimension`;
  for(const button of document.querySelectorAll('[data-tile-direction]')){
    const direction=button.dataset.tileDirection;
    button.disabled=direction==='row-prev'?state.region[0]===0:direction==='row-next'?state.region[1]===state.matrixRows:direction==='col-prev'?state.region[2]===0:state.region[3]===state.matrixCols;
  }
  el.backButton.disabled = state.history.length === 0;
}

function initialPlotRegion(){return [0,Math.min(state.matrixRows,192),0,Math.min(state.matrixCols,state.tensor.shape.length===1?262144:192)];}
function goToPlotTile(row,col){
  if(!state.tensor)return;
  if(!Number.isSafeInteger(row)||!Number.isSafeInteger(col)||row<0||col<0||row>=state.matrixRows||col>=state.matrixCols){showError('Enter row and column indices within this tensor.');return;}
  state.history.push(state.region);linePlot.xView=null;
  loadRegion([row,Math.min(state.matrixRows,row+192),col,Math.min(state.matrixCols,col+(state.tensor.shape.length===1?262144:192))]);
}
document.getElementById('plotRegionForm').addEventListener('submit',event=>{event.preventDefault();goToPlotTile(Number(document.getElementById('plotRowStart').value),Number(document.getElementById('plotColStart').value));});
for(const button of document.querySelectorAll('[data-tile-direction]'))button.addEventListener('click',()=>{
  const direction=button.dataset.tileDirection;
  let row=state.region[0],col=state.region[2];
  const rowSpan=state.region[1]-state.region[0],colSpan=state.region[3]-state.region[2];
  if(direction==='row-prev')row=Math.max(0,row-rowSpan);
  if(direction==='row-next')row=state.region[1];
  if(direction==='col-prev')col=Math.max(0,col-colSpan);
  if(direction==='col-next')col=state.region[3];
  goToPlotTile(row,col);
});
async function loadRegion(region) {
  if (!state.tensor) return;
  const request = ++state.request;
  clearSelection();
  el.hoverInfo.hidden = true;
  el.loading.hidden = false;
  clearError();
  try {
    const data = await getJson(api('/api/safetensors/plot-values', {
      file: state.file, name: state.tensor.name,
      row_start: region[0], row_end: region[1], col_start: region[2], col_end: region[3],
      prefix: state.prefix.join(','), flatten: true
    }));
    if (request !== state.request) return;
    state.region = region;
    state.terrain = data;
    if (!state.defaultRange) {
      const minimum=data.tensor_summary.raw_min,maximum=data.tensor_summary.raw_max;
      state.defaultRange=[2*minimum,2*maximum];
      if(state.defaultRange[0]===state.defaultRange[1]){
        const padding=Math.max(Math.abs(state.defaultRange[0])*0.05,1e-6);
        state.defaultRange=[state.defaultRange[0]-padding,state.defaultRange[1]+padding];
      }
    }
    setValueRange(state.valueRange || state.defaultRange);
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
  state.defaultRange = null;
  state.valueRange = null;
  linePlot.xView = null;
  state.prefix = [];
  [state.matrixRows, state.matrixCols] = tensor.shape.length >= 2
    ? [tensor.shape.slice(0, -1).reduce((a, b) => a * b, 1), tensor.shape.at(-1)] : [1, tensor.shape[0] || 1];
  state.history = [];
  state.region = initialPlotRegion();
  el.tensorName.textContent = tensor.name;
  document.getElementById('positionLabel').textContent = `${state.manifest.tensors.indexOf(tensor) + 1} / ${state.manifest.tensors.length}`;
  document.getElementById('terrainType').textContent = `Type ${tensor.dtype}`;
  document.getElementById('terrainShape').textContent = `Shape [${tensor.shape.join(', ')}]`;
  const sizeDivisor = tensor.bytes >= 1024 ** 3 ? 1024 ** 3 : tensor.bytes >= 1024 ** 2 ? 1024 ** 2 : tensor.bytes >= 1024 ? 1024 : 1;
  const sizeUnit = {1: 'B', 1024: 'KiB', 1048576: 'MiB', 1073741824: 'GiB'}[sizeDivisor];
  document.getElementById('terrainSize').textContent = `Size ${sizeDivisor === 1 ? tensor.bytes : (tensor.bytes / sizeDivisor).toFixed(2)} ${sizeUnit}`;

  const isCurve = tensor.shape.length === 1;
  el.scene.classList.toggle('flat-plot', isCurve);
  renderer.domElement.hidden = isCurve;
  linePlot.canvas.hidden = !isCurve;
  controls.enabled = !isCurve;
  if (!isCurve) resetCamera();
  el.axisRow.hidden = isCurve;
  el.axisCol.textContent = isCurve ? 'Index' : 'Columns';
  el.readDescription.textContent = isCurve
    ? 'Index is horizontal; weight value is vertical. Every point is an exact weight.'
    : 'Columns and rows set X and Y position. Each vertex height is one exact weight; navigate tiles to inspect any part of the tensor.';
  renderTensorList();
  loadRegion(state.region);
}

async function loadFile(path) {
  const request = ++state.request;
  state.file = path;
  state.plotScale = null;
  state.surfaceScale = null;
  state.tensor = null;
  clearMesh();
  clearError();
  try {
    const manifest = await getJson(api('/api/safetensors/manifest', { file: path }));
    if (request !== state.request) return;
    state.manifest = manifest;
    const totalTensorBytes = manifest.tensors.reduce((sum, tensor) => sum + tensor.bytes, 0);
    const unit = totalTensorBytes >= 1024 ** 3 ? 'GiB' : totalTensorBytes >= 1024 ** 2 ? 'MiB' : totalTensorBytes >= 1024 ? 'KiB' : 'B';
    const divisor = {GiB: 1024 ** 3, MiB: 1024 ** 2, KiB: 1024, B: 1}[unit];
    document.getElementById('totalTensorSize').textContent = `${divisor === 1 ? totalTensorBytes : (totalTensorBytes / divisor).toFixed(2)} ${unit}`;
    document.getElementById('totalTensorSize').title = `Total tensor data: ${fmt(totalTensorBytes)} bytes`;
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
  el.selectionPanel.hidden = false;
  el.selectionPanel.open = true;
  el.zoomButton.disabled = count === 1 || point.bounds.every((value, index) => value === state.region[index]);
  if (count === 1) {
    const request = ++state.selectionRequest;
    getJson(api('/api/safetensors/matrix', {
      file: state.file, name: state.tensor.name,
      row: rowStart, col: colStart, rows: 1, cols: 1, prefix: state.prefix.join(','), flatten: true
    })).then(data => {
      if (request !== state.selectionRequest || state.selected !== point) return;
      const raw = data.cells[0][0];
      valueField.textContent = raw.value;
      for (const [label, value] of [['Coordinates', `[${raw.coordinates.join(', ')}]`], ['Raw bytes', raw.hex], ['File offset', fmt(raw.file_offset)]]) {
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
function showPointHover(point, event) {
  if (!point) { el.hoverInfo.hidden = true; return; }
  const [r0, r1, c0, c1] = point.bounds;
  el.hoverInfo.replaceChildren();
  const title = document.createElement('strong');
  title.textContent = state.tensor.shape.length === 1
    ? `Index ${rangeText(c0, c1)}`
    : `Rows ${rangeText(r0, r1)} / columns ${rangeText(c0, c1)}`;
  const value = document.createElement('span');
  value.textContent = `${(r1-r0)*(c1-c0) === 1 ? 'Weight' : 'Mean weight'}: ${point.mean}`;
  el.hoverInfo.append(title, value);
  el.hoverInfo.hidden = false;
  const rect = el.scene.getBoundingClientRect();
  const left = Math.min(event.clientX - rect.left + 15, rect.width - el.hoverInfo.offsetWidth - 10);
  const top = Math.min(event.clientY - rect.top + 15, rect.height - el.hoverInfo.offsetHeight - 10);
  el.hoverInfo.style.left = `${Math.max(10, left)}px`;
  el.hoverInfo.style.top = `${Math.max(10, top)}px`;
}
renderer.domElement.addEventListener('pointermove', event => {
  if (event.buttons) { el.hoverInfo.hidden = true; return; }
  showPointHover(surfacePoint(event), event);
});
renderer.domElement.addEventListener('pointerleave', () => { el.hoverInfo.hidden = true; });

el.zoomButton.addEventListener('click', () => {
  if (!state.selected || el.zoomButton.disabled) return;
  state.history.push(state.region);
  linePlot.xView = null;
  loadRegion(state.selected.bounds);
});
el.backButton.addEventListener('click', () => {
  if (state.history.length) { linePlot.xView = null; loadRegion(state.history.pop()); }
});
el.resetButton.addEventListener('click', () => {
  if (!state.tensor) return;
  state.history = [];
  linePlot.xView = null;
  if (state.tensor.shape.length >= 2) resetCamera();
  loadRegion(initialPlotRegion());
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
