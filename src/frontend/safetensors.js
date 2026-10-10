const el = Object.fromEntries([
  'fileSelect','fileSize','tensorCount','elementCount','originalDownload','error',
  'filteredCount','search','tensorList','positionLabel','tensorName','tensorDownload',
  'tensorMeta','rawHeader','headerStats','headerFormat','matrixPrefix','prefixLabel',
  'matrixJump','matrixGo','matrixMessage','matrixScroll','matrixSpacer','matrixCells',
  'matrixColumnHeaders','matrixRowHeaders','matrixStatus','cellTooltip'
].map(id => [id, document.getElementById(id)]));

const state = {
  file: null, manifest: null, tensor: null, request: 0,
  formattedHeader: false, matrixPrefix: [], tooltipPinned: false,
  loadedRange: null, loadingRange: null
};
const ROW_HEIGHT = 36;
const COLUMN_WIDTH = 200;
const ROW_HEADER_WIDTH = 96;
const COLUMN_HEADER_HEIGHT = 36;
const number = value => Number(value).toLocaleString('en-US');
const bytes = value => value >= 1024 ** 3 ? `${(value / 1024 ** 3).toFixed(2)} GiB`
  : value >= 1024 ** 2 ? `${(value / 1024 ** 2).toFixed(2)} MiB`
  : value >= 1024 ? `${(value / 1024).toFixed(1)} KiB` : `${value} B`;

function showError(message) { el.error.textContent = message; el.error.hidden = false; }
function clearError() { el.error.hidden = true; }
async function json(url) {
  const response = await fetch(url, { cache: 'no-store' });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `${response.status} ${response.statusText}`);
  return data;
}
function query(endpoint, pairs) { return `${endpoint}?${new URLSearchParams(pairs)}`; }

function metaCell(label, value) {
  const cell = document.createElement('div');
  cell.className = 'meta-cell';
  const title = document.createElement('span');
  title.textContent = label;
  const content = document.createElement('strong');
  content.textContent = value;
  cell.append(title, content);
  return cell;
}

function renderList() {
  const term = el.search.value.trim().toLowerCase();
  const tensors = state.manifest.tensors.filter(t => t.name.toLowerCase().includes(term));
  el.filteredCount.textContent = `${number(tensors.length)} / ${number(state.manifest.tensors.length)}`;
  el.tensorList.replaceChildren();
  if (!tensors.length) {
    const empty = document.createElement('div');
    empty.className = 'empty-list';
    empty.textContent = 'No tensor names match your search.';
    el.tensorList.append(empty);
    return;
  }
  const fragment = document.createDocumentFragment();
  for (const tensor of tensors) {
    const button = document.createElement('button');
    button.className = `tensor-item${state.tensor?.name === tensor.name ? ' active' : ''}`;
    button.type = 'button';
    button.setAttribute('role', 'option');
    button.setAttribute('aria-selected', state.tensor?.name === tensor.name ? 'true' : 'false');
    const name = document.createElement('span');
    name.className = 'tensor-item-name';
    name.textContent = tensor.name;
    const detail = document.createElement('span');
    detail.className = 'tensor-item-meta';
    detail.textContent = `${tensor.dtype} · [${tensor.shape.join(', ')}] · ${bytes(tensor.bytes)}`;
    button.append(name, detail);
    button.addEventListener('click', () => selectTensor(tensor));
    fragment.append(button);
  }
  el.tensorList.append(fragment);
}

function tooltipLine(label, value) {
  const line = document.createElement('div');
  line.className = 'tooltip-line';
  const key = document.createElement('span');
  key.textContent = label;
  const text = document.createElement('strong');
  text.textContent = value;
  line.append(key, text);
  return line;
}

function placeTooltip(x, y) {
  const box = el.cellTooltip.getBoundingClientRect();
  el.cellTooltip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - box.width - 8))}px`;
  el.cellTooltip.style.top = `${Math.max(8, Math.min(y + 14, innerHeight - box.height - 8))}px`;
}

function showCellDetails(entry, target, event, pin = false) {
  if (pin) state.tooltipPinned = true;
  if (state.tooltipPinned && !pin) return;
  const title = document.createElement('div');
  title.className = 'tooltip-title';
  title.textContent = state.tensor.name;
  el.cellTooltip.replaceChildren(
    title,
    tooltipLine('Coordinate', `[${entry.coordinates.join(', ')}]`),
    tooltipLine('Flat index', number(entry.index)),
    tooltipLine('Value', entry.value),
    tooltipLine('Data type', state.tensor.dtype),
    tooltipLine('Raw bytes', entry.hex),
    tooltipLine('File byte offset', number(entry.file_offset)),
    tooltipLine('Tensor byte offset', number(entry.file_offset - state.tensor.file_offsets[0]))
  );
  el.cellTooltip.hidden = false;
  const rect = target.getBoundingClientRect();
  placeTooltip(event?.clientX ?? rect.right, event?.clientY ?? rect.bottom);
}

function hideCellDetails() {
  if (!state.tooltipPinned) el.cellTooltip.hidden = true;
}

function visibleRange() {
  const viewport = el.matrixScroll;
  const row = Math.max(0, Math.floor((viewport.scrollTop - COLUMN_HEADER_HEIGHT) / ROW_HEIGHT));
  const col = Math.max(0, Math.floor((viewport.scrollLeft - ROW_HEADER_WIDTH) / COLUMN_WIDTH));
  return {
    row, col,
    rowEnd: Math.min(state.matrixRows, Math.ceil((viewport.scrollTop + viewport.clientHeight - COLUMN_HEADER_HEIGHT) / ROW_HEIGHT)),
    colEnd: Math.min(state.matrixCols, Math.ceil((viewport.scrollLeft + viewport.clientWidth - ROW_HEADER_WIDTH) / COLUMN_WIDTH))
  };
}

function renderAxisHeaders(visible) {
  const viewport = el.matrixScroll;
  const rowFragment = document.createDocumentFragment();
  for (let row = visible.row; row < visible.rowEnd; row++) {
    const header = document.createElement('div');
    header.className = 'matrix-row-header';
    header.style.top = `${row * ROW_HEIGHT - viewport.scrollTop}px`;
    header.textContent = number(row);
    rowFragment.append(header);
  }
  el.matrixRowHeaders.replaceChildren(rowFragment);
  const colFragment = document.createDocumentFragment();
  for (let col = visible.col; col < visible.colEnd; col++) {
    const header = document.createElement('div');
    header.className = 'matrix-column-header';
    header.style.left = `${col * COLUMN_WIDTH - viewport.scrollLeft}px`;
    header.textContent = number(col);
    colFragment.append(header);
  }
  el.matrixColumnHeaders.replaceChildren(colFragment);
  el.matrixStatus.textContent = `${number(state.matrixRows)} rows × ${number(state.matrixCols)} columns`;
}

function rangeContains(outer, inner) {
  return outer && outer.row <= inner.row && outer.col <= inner.col &&
    outer.rowEnd >= inner.rowEnd && outer.colEnd >= inner.colEnd;
}

function renderCells(data) {
  const fragment = document.createDocumentFragment();
  for (let i = 0; i < data.cells.length; i++) {
    for (let j = 0; j < data.cells[i].length; j++) {
      const entry = data.cells[i][j];
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `matrix-cell${(data.row + i) % 2 ? ' shaded' : ''}${Number(entry.value) < 0 ? ' negative' : ''}`;
      button.textContent = entry.value;
      button.style.top = `${COLUMN_HEADER_HEIGHT + (data.row + i) * ROW_HEIGHT}px`;
      button.style.left = `${ROW_HEADER_WIDTH + (data.col + j) * COLUMN_WIDTH}px`;
      button.dataset.row = data.row + i;
      button.dataset.col = data.col + j;
      button.dataset.flatIndex = entry.index;
      button.setAttribute('aria-label', `Value ${entry.value} at coordinate [${entry.coordinates.join(', ')}]`);
      button.addEventListener('pointerenter', event => showCellDetails(entry, button, event));
      button.addEventListener('pointermove', event => {
        if (!state.tooltipPinned && !el.cellTooltip.hidden) placeTooltip(event.clientX, event.clientY);
      });
      button.addEventListener('pointerleave', hideCellDetails);
      button.addEventListener('focus', () => showCellDetails(entry, button));
      button.addEventListener('blur', hideCellDetails);
      button.addEventListener('click', event => showCellDetails(entry, button, event, true));
      fragment.append(button);
    }
  }
  el.matrixCells.replaceChildren(fragment);
}

async function updateMatrixViewport() {
  if (!state.tensor) return;
  const visible = visibleRange();
  renderAxisHeaders(visible);
  if (rangeContains(state.loadedRange, visible) || rangeContains(state.loadingRange, visible)) return;
  const range = {
    row: Math.max(0, visible.row - 6),
    col: Math.max(0, visible.col - 3),
    rowEnd: Math.min(state.matrixRows, visible.rowEnd + 6),
    colEnd: Math.min(state.matrixCols, visible.colEnd + 3)
  };
  state.loadingRange = range;
  const request = ++state.request;
  el.matrixMessage.textContent = 'Loading values…';
  el.matrixMessage.hidden = false;
  try {
    const data = await json(query('/api/safetensors/matrix', {
      file: state.file, name: state.tensor.name,
      row: range.row, col: range.col,
      rows: range.rowEnd - range.row, cols: range.colEnd - range.col,
      prefix: state.matrixPrefix.join(',')
    }));
    if (request !== state.request) return;
    renderCells(data);
    state.loadedRange = range;
    state.loadingRange = null;
    el.matrixMessage.hidden = true;
    clearError();
  } catch (error) {
    if (request !== state.request) return;
    state.loadingRange = null;
    el.matrixMessage.textContent = error.message;
    showError(error.message);
  }
}

let scrollFrame = 0;
el.matrixScroll.addEventListener('scroll', () => {
  if (scrollFrame) return;
  scrollFrame = requestAnimationFrame(() => {
    scrollFrame = 0;
    state.tooltipPinned = false;
    el.cellTooltip.hidden = true;
    updateMatrixViewport();
  });
});

function selectTensor(tensor) {
  state.tensor = tensor;
  state.matrixPrefix = tensor.shape.slice(0, -2).map(() => 0);
  [state.matrixRows, state.matrixCols] = tensor.shape.length >= 2
    ? tensor.shape.slice(-2) : [1, tensor.shape[0] || 1];
  state.loadedRange = null;
  state.loadingRange = null;
  ++state.request;
  state.tooltipPinned = false;
  el.cellTooltip.hidden = true;
  el.tensorName.textContent = tensor.name;
  el.positionLabel.textContent = `${number(state.manifest.tensors.indexOf(tensor) + 1)} / ${number(state.manifest.tensors.length)}`;
  el.tensorMeta.replaceChildren(
    metaCell('DATA TYPE', tensor.dtype),
    metaCell('SHAPE', tensor.shape.length ? `[${tensor.shape.join(', ')}]` : '[] scalar'),
    metaCell('ELEMENTS', number(tensor.elements)),
    metaCell('DATA SIZE', `${bytes(tensor.bytes)} · ${number(tensor.bytes)} bytes`),
    metaCell('DATA OFFSETS', `[${number(tensor.data_offsets[0])}, ${number(tensor.data_offsets[1])})`),
    metaCell('FILE BYTE RANGE', `[${number(tensor.file_offsets[0])}, ${number(tensor.file_offsets[1])})`)
  );
  el.tensorDownload.href = query('/api/safetensors/tensor.bin', {file: state.file, name: tensor.name});
  el.tensorDownload.hidden = false;
  el.matrixJump.value = '';
  el.matrixPrefix.value = state.matrixPrefix.join(', ');
  el.prefixLabel.hidden = tensor.shape.length <= 2;
  el.matrixCells.replaceChildren();
  el.matrixSpacer.style.width = `${ROW_HEADER_WIDTH + state.matrixCols * COLUMN_WIDTH}px`;
  el.matrixSpacer.style.height = `${COLUMN_HEADER_HEIGHT + state.matrixRows * ROW_HEIGHT}px`;
  el.matrixScroll.scrollTo(0, 0);
  renderList();
  updateMatrixViewport();
}

async function loadFile(path) {
  const request = ++state.request;
  clearError();
  state.file = path;
  state.tensor = null;
  try {
    const manifest = await json(query('/api/safetensors/manifest', {file: path}));
    if (request !== state.request) return;
    state.manifest = manifest;
    el.fileSize.textContent = bytes(manifest.file_size);
    el.tensorCount.textContent = number(manifest.tensors.length);
    el.elementCount.textContent = number(manifest.tensors.reduce((sum, tensor) => sum + tensor.elements, 0));
    el.originalDownload.href = query('/api/safetensors/original', {file: path});
    el.headerStats.textContent = `${number(manifest.header_size)} JSON bytes; tensor data begins at file byte ${number(manifest.data_start)}.`;
    renderHeader();
    el.search.value = '';
    renderList();
    const preferredTensor = new URLSearchParams(location.search).get('tensor');
    if (manifest.tensors.length) selectTensor(manifest.tensors.find(tensor => tensor.name === preferredTensor) || manifest.tensors[0]);
  } catch (error) { showError(error.message); }
}

el.search.addEventListener('input', () => { if (state.manifest) renderList(); });
el.matrixGo.addEventListener('click', () => {
  if (!state.tensor) return;
  const shape = state.tensor.shape;
  const leadingShape = shape.slice(0, -2);
  const rawPrefix = el.matrixPrefix.value.trim();
  const parts = rawPrefix ? rawPrefix.split(',').map(part => part.trim()) : [];
  const prefix = parts.map(Number);
  const rawJump = el.matrixJump.value.trim();
  const jump = rawJump ? rawJump.split(',').map(part => part.trim()) : ['0', '0'];
  const row = Number(jump[0]);
  const col = Number(jump[1]);
  if (jump.length !== 2 || !jump.every(part => /^\d+$/.test(part)) ||
      !Number.isSafeInteger(row) || row >= state.matrixRows ||
      !Number.isSafeInteger(col) || col >= state.matrixCols ||
      prefix.length !== leadingShape.length || prefix.some((value, i) => !Number.isSafeInteger(value) || value < 0 || value >= leadingShape[i])) {
    showError(`Enter a row from 0 to ${number(state.matrixRows - 1)} and a column from 0 to ${number(state.matrixCols - 1)}.`);
    return;
  }
  clearError();
  if (prefix.some((value, index) => value !== state.matrixPrefix[index])) {
    state.matrixPrefix = prefix;
    state.loadedRange = null;
    state.loadingRange = null;
    ++state.request;
  }
  el.matrixScroll.scrollTo(COLUMN_WIDTH * col + ROW_HEADER_WIDTH, ROW_HEIGHT * row + COLUMN_HEADER_HEIGHT);
  updateMatrixViewport();
});
for (const input of [el.matrixJump, el.matrixPrefix]) {
  input.addEventListener('keydown', event => { if (event.key === 'Enter') el.matrixGo.click(); });
}
document.addEventListener('pointerdown', event => {
  if (state.tooltipPinned && !event.target.closest('.matrix-cell, .cell-tooltip')) {
    state.tooltipPinned = false;
    el.cellTooltip.hidden = true;
  }
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') { state.tooltipPinned = false; el.cellTooltip.hidden = true; }
});
function renderHeader() {
  if (!state.manifest) return;
  el.rawHeader.textContent = state.formattedHeader
    ? JSON.stringify(JSON.parse(state.manifest.raw_header), null, 2)
    : state.manifest.raw_header;
  el.headerFormat.textContent = state.formattedHeader ? 'Show exact original JSON' : 'Pretty-print JSON';
}
el.headerFormat.addEventListener('click', () => { state.formattedHeader = !state.formattedHeader; renderHeader(); });
el.fileSelect.addEventListener('change', () => loadFile(el.fileSelect.value));

(async () => {
  try {
    const data = await json('/api/safetensors/files');
    if (!data.files.length) throw new Error('No .safetensors files found under models_under_test/.');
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
