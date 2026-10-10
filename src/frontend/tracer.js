const el = Object.fromEntries([
  'fileSelect', 'inputMode', 'inputText', 'inputIds', 'startButton', 'resetButton',
  'stepButton', 'runAllButton', 'continueButton', 'error', 'activity', 'progressText',
  'progressBar', 'deviceLabel', 'tokenCount', 'tokenList', 'historyCount', 'history',
  'stageTitle', 'stageSubtitle', 'stageCount', 'shapeValue', 'dtypeValue', 'minValue',
  'maxValue', 'meanValue', 'jumpRow', 'jumpCol', 'jumpButton', 'matrixStatus',
  'matrixScroll', 'matrixSpacer', 'matrixCells', 'matrixColumnHeaders',
  'matrixRowHeaders', 'matrixMessage', 'predictions', 'predictionList', 'cellTooltip'
].map(id => [id, document.getElementById(id)]));

const ROW_HEIGHT = 34, COLUMN_WIDTH = 150, ROW_HEADER_WIDTH = 82, COLUMN_HEADER_HEIGHT = 34;
const state = {
  snapshot: null, viewedCycle: 0, viewedStage: 0, rows: 0, cols: 0,
  loadedRange: null, loadingRange: null, request: 0, busy: false,
  runAll: false, tooltipPinned: false,
};
const fmt = value => Number(value).toLocaleString('en-US');
const fmtValue = value => Number(value).toPrecision(7);
const api = (path, params) => `${path}?${new URLSearchParams(params)}`;

async function json(url, options = {}) {
  const response = await fetch(url, { cache: 'no-store', ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `${response.status} ${response.statusText}`);
  return data;
}
function showError(message) { el.error.textContent = message; el.error.hidden = false; }
function clearError() { el.error.hidden = true; }
function currentCycle() { return state.snapshot?.cycles[state.viewedCycle]; }
function currentStage() { return currentCycle()?.stages[state.viewedStage]; }
function activeCycle() { return state.snapshot?.cycles[state.snapshot.active_cycle]; }

function updateButtons() {
  const snapshot = state.snapshot;
  el.startButton.disabled = state.busy;
  el.resetButton.disabled = !snapshot || state.busy;
  el.stepButton.disabled = !snapshot || snapshot.done || state.busy;
  el.stepButton.textContent = snapshot?.next_name ? `Run: ${snapshot.next_name}` : 'Pass complete';
  el.runAllButton.disabled = !snapshot || (snapshot.done && !state.runAll) || (state.busy && !state.runAll);
  el.runAllButton.textContent = state.runAll ? 'Stop after this step' : 'Run all';
  const canContinue = snapshot?.done && snapshot.cycles.length - 1 < snapshot.max_generated_tokens &&
    activeCycle().tokens.length < snapshot.max_tokens;
  el.continueButton.disabled = !canContinue || state.busy;
  const prediction = activeCycle()?.predictions[0];
  el.continueButton.textContent = prediction ? `Continue with ${JSON.stringify(prediction.text)} · ID ${prediction.id}` : 'Continue with predicted token';
}

function renderTokens() {
  const cycle = currentCycle();
  if (!cycle) return;
  el.tokenCount.textContent = `${fmt(cycle.tokens.length)} tokens`;
  const fragment = document.createDocumentFragment();
  for (const token of cycle.tokens) {
    const chip = document.createElement('div'); chip.className = 'token-chip';
    const id = document.createElement('b'); id.textContent = `${token.index}: ${token.id}`;
    const piece = document.createElement('span'); piece.textContent = JSON.stringify(token.piece);
    chip.append(id, piece); fragment.append(chip);
  }
  el.tokenList.replaceChildren(fragment);
}

function renderHistory() {
  if (!state.snapshot) return;
  const fragment = document.createDocumentFragment();
  let total = 0;
  for (const cycle of state.snapshot.cycles) {
    const heading = document.createElement('div'); heading.className = 'cycle-heading';
    heading.textContent = cycle.index === 0 ? 'PASS 1 · YOUR INPUT' : `PASS ${cycle.index + 1} · + TOKEN ${cycle.generated_id}`;
    fragment.append(heading);
    for (const stage of cycle.stages) {
      total++;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `stage-item${state.viewedCycle === cycle.index && state.viewedStage === stage.index ? ' active' : ''}`;
      const title = document.createElement('span'); title.textContent = `${String(stage.index).padStart(2, '0')}  ${stage.name}`;
      const shape = document.createElement('small'); shape.textContent = `${stage.matrix_shape[0]}×${fmt(stage.matrix_shape[1])}`;
      button.append(title, shape);
      button.addEventListener('click', () => selectStage(cycle.index, stage.index));
      fragment.append(button);
    }
  }
  el.historyCount.textContent = `${fmt(total)} outputs`;
  el.history.replaceChildren(fragment);
}

function renderPredictions() {
  const cycle = currentCycle(), stage = currentStage();
  if (stage?.kind !== 'logits' || !cycle.predictions.length) { el.predictions.hidden = true; return; }
  el.predictions.hidden = false;
  const list = document.createElement('div'); list.className = 'prediction-list';
  for (const item of cycle.predictions) {
    const row = document.createElement('div'); row.className = 'prediction-item';
    const name = document.createElement('strong'); name.textContent = `${JSON.stringify(item.text)} · ID ${item.id}`;
    const probability = document.createElement('span'); probability.textContent = `${(item.probability * 100).toFixed(4)}%`;
    row.append(name, probability); list.append(row);
  }
  el.predictionList.replaceChildren(list);
}

function selectStage(cycleIndex, stageIndex) {
  state.viewedCycle = cycleIndex;
  state.viewedStage = stageIndex;
  state.loadedRange = state.loadingRange = null;
  state.request++;
  state.tooltipPinned = false;
  el.cellTooltip.hidden = true;
  const cycle = currentCycle(), stage = currentStage();
  state.rows = stage.matrix_shape[0]; state.cols = stage.matrix_shape[1];
  el.stageTitle.textContent = stage.name;
  el.stageSubtitle.textContent = `Pass ${cycleIndex + 1} · ${cycle.tokens.length} tokens · batch size 1`;
  el.stageCount.textContent = `${stageIndex} / ${state.snapshot.total_steps}`;
  el.shapeValue.textContent = `[${stage.shape.map(fmt).join(', ')}]`;
  el.dtypeValue.textContent = stage.dtype;
  el.minValue.textContent = fmtValue(stage.min);
  el.maxValue.textContent = fmtValue(stage.max);
  el.meanValue.textContent = fmtValue(stage.mean);
  el.matrixStatus.textContent = `${fmt(state.rows)} rows × ${fmt(state.cols)} columns`;
  el.jumpRow.max = String(state.rows - 1);
  el.jumpCol.max = String(state.cols - 1);
  el.matrixSpacer.style.width = `${ROW_HEADER_WIDTH + state.cols * COLUMN_WIDTH}px`;
  el.matrixSpacer.style.height = `${COLUMN_HEADER_HEIGHT + state.rows * ROW_HEIGHT}px`;
  el.matrixScroll.scrollTo(0, 0);
  el.matrixCells.replaceChildren();
  renderTokens();
  renderPredictions();
  renderHistory();
  updateViewport();
}

function renderSnapshot(snapshot) {
  state.snapshot = snapshot;
  el.progressText.textContent = snapshot.done
    ? `Pass ${snapshot.active_cycle + 1} complete`
    : `Step ${activeCycle().stages.length - 1} of ${snapshot.total_steps}`;
  el.progressBar.style.width = `${(activeCycle().stages.length - 1) / snapshot.total_steps * 100}%`;
  el.deviceLabel.textContent = `${snapshot.device.toUpperCase()} · ${activeCycle().tokens.length} tokens · ${snapshot.total_steps} execution steps`;
  el.activity.textContent = snapshot.done
    ? 'Pass complete. Inspect any stored output, or continue with the top predicted token.'
    : `Next computation: ${snapshot.next_name}.`;
  selectStage(snapshot.active_cycle, activeCycle().stages.length - 1);
  updateButtons();
}

function visibleRange() {
  const viewport = el.matrixScroll;
  const row = Math.max(0, Math.floor((viewport.scrollTop - COLUMN_HEADER_HEIGHT) / ROW_HEIGHT));
  const col = Math.max(0, Math.floor((viewport.scrollLeft - ROW_HEADER_WIDTH) / COLUMN_WIDTH));
  return {
    row, col,
    rowEnd: Math.min(state.rows, Math.max(row + 1, Math.ceil((viewport.scrollTop + viewport.clientHeight - COLUMN_HEADER_HEIGHT) / ROW_HEIGHT))),
    colEnd: Math.min(state.cols, Math.max(col + 1, Math.ceil((viewport.scrollLeft + viewport.clientWidth - ROW_HEADER_WIDTH) / COLUMN_WIDTH))),
  };
}

function renderHeaders(visible) {
  const viewport = el.matrixScroll;
  const rows = document.createDocumentFragment();
  for (let row = visible.row; row < visible.rowEnd; row++) {
    const header = document.createElement('div'); header.className = 'matrix-row-header';
    header.style.top = `${row * ROW_HEIGHT - viewport.scrollTop}px`;
    header.textContent = fmt(row);
    rows.append(header);
  }
  el.matrixRowHeaders.replaceChildren(rows);
  const cols = document.createDocumentFragment();
  for (let col = visible.col; col < visible.colEnd; col++) {
    const header = document.createElement('div'); header.className = 'matrix-column-header';
    header.style.left = `${col * COLUMN_WIDTH - viewport.scrollLeft}px`;
    header.textContent = fmt(col);
    cols.append(header);
  }
  el.matrixColumnHeaders.replaceChildren(cols);
}

function rangeContains(outer, inner) {
  return outer && outer.row <= inner.row && outer.col <= inner.col &&
    outer.rowEnd >= inner.rowEnd && outer.colEnd >= inner.colEnd;
}

function tooltipLine(label, value) {
  const line = document.createElement('div');
  const key = document.createElement('span'); key.textContent = label;
  const text = document.createElement('b'); text.textContent = value;
  line.append(key, text);
  return line;
}
function placeTooltip(x, y) {
  const box = el.cellTooltip.getBoundingClientRect();
  el.cellTooltip.style.left = `${Math.max(7, Math.min(x + 13, innerWidth - box.width - 7))}px`;
  el.cellTooltip.style.top = `${Math.max(7, Math.min(y + 13, innerHeight - box.height - 7))}px`;
}
function showCell(entry, row, col, colLabel, target, event, pin = false) {
  if (pin) state.tooltipPinned = true;
  if (state.tooltipPinned && !pin) return;
  const title = document.createElement('strong'); title.textContent = currentStage().name;
  const token = currentCycle().tokens[row];
  el.cellTooltip.replaceChildren(
    title,
    tooltipLine('Coordinate', `[${row}, ${col}]`),
    tooltipLine('Input token', `${token.id} ${JSON.stringify(token.piece)}`),
    tooltipLine(currentStage().kind === 'logits' ? 'Vocab token' : 'Feature', colLabel ? `${col} ${JSON.stringify(colLabel)}` : String(col)),
    tooltipLine('Exact value', entry.value),
    tooltipLine('Data type', currentStage().dtype),
    tooltipLine('Raw bytes', entry.hex),
  );
  el.cellTooltip.hidden = false;
  const rect = target.getBoundingClientRect();
  placeTooltip(event?.clientX ?? rect.right, event?.clientY ?? rect.bottom);
}

function renderCells(data) {
  const fragment = document.createDocumentFragment();
  for (let i = 0; i < data.cells.length; i++) {
    for (let j = 0; j < data.cells[i].length; j++) {
      const entry = data.cells[i][j];
      const row = data.row + i, col = data.col + j;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `matrix-cell${row % 2 ? ' shaded' : ''}${Number(entry.value) < 0 ? ' negative' : ''}`;
      button.textContent = entry.value;
      button.style.top = `${COLUMN_HEADER_HEIGHT + row * ROW_HEIGHT}px`;
      button.style.left = `${ROW_HEADER_WIDTH + col * COLUMN_WIDTH}px`;
      button.setAttribute('aria-label', `Value ${entry.value} at token ${row}, column ${col}`);
      const colLabel = data.column_labels[j] || '';
      button.addEventListener('pointerenter', event => showCell(entry, row, col, colLabel, button, event));
      button.addEventListener('pointermove', event => { if (!state.tooltipPinned && !el.cellTooltip.hidden) placeTooltip(event.clientX, event.clientY); });
      button.addEventListener('pointerleave', () => { if (!state.tooltipPinned) el.cellTooltip.hidden = true; });
      button.addEventListener('focus', () => showCell(entry, row, col, colLabel, button));
      button.addEventListener('blur', () => { if (!state.tooltipPinned) el.cellTooltip.hidden = true; });
      button.addEventListener('click', event => showCell(entry, row, col, colLabel, button, event, true));
      fragment.append(button);
    }
  }
  el.matrixCells.replaceChildren(fragment);
}

async function updateViewport() {
  if (!state.snapshot) return;
  const visible = visibleRange();
  renderHeaders(visible);
  if (rangeContains(state.loadedRange, visible) || rangeContains(state.loadingRange, visible)) return;
  const range = {
    row: Math.max(0, visible.row - 4), col: Math.max(0, visible.col - 2),
    rowEnd: Math.min(state.rows, visible.rowEnd + 4), colEnd: Math.min(state.cols, visible.colEnd + 2),
  };
  state.loadingRange = range;
  const request = ++state.request;
  el.matrixMessage.textContent = 'Loading values…'; el.matrixMessage.hidden = false;
  try {
    const data = await json(api(`/api/trace/${state.snapshot.session_id}/window`, {
      cycle: state.viewedCycle, stage: state.viewedStage,
      row: range.row, col: range.col, rows: range.rowEnd - range.row, cols: range.colEnd - range.col,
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
  scrollFrame = requestAnimationFrame(() => { scrollFrame = 0; updateViewport(); });
});
el.jumpButton.addEventListener('click', () => {
  if (!state.snapshot) return;
  const row = Number(el.jumpRow.value || 0), col = Number(el.jumpCol.value || 0);
  if (!Number.isSafeInteger(row) || !Number.isSafeInteger(col) || row < 0 || col < 0 || row >= state.rows || col >= state.cols) {
    showError(`Enter row 0–${state.rows - 1} and column 0–${state.cols - 1}.`);
    return;
  }
  clearError();
  el.matrixScroll.scrollTo(COLUMN_WIDTH * col + ROW_HEADER_WIDTH, ROW_HEIGHT * row + COLUMN_HEADER_HEIGHT);
  updateViewport();
});
for (const input of [el.jumpRow, el.jumpCol]) input.addEventListener('keydown', event => { if (event.key === 'Enter') el.jumpButton.click(); });
document.addEventListener('pointerdown', event => {
  if (state.tooltipPinned && !event.target.closest('.matrix-cell, .cell-tooltip')) {
    state.tooltipPinned = false; el.cellTooltip.hidden = true;
  }
});
document.addEventListener('keydown', event => { if (event.key === 'Escape') { state.tooltipPinned = false; el.cellTooltip.hidden = true; } });

el.inputMode.addEventListener('change', () => {
  const tokens = el.inputMode.value === 'tokens';
  el.inputText.hidden = tokens; el.inputIds.hidden = !tokens;
});

el.startButton.addEventListener('click', async () => {
  state.runAll = false;
  state.busy = true; updateButtons(); clearError();
  el.activity.textContent = 'Loading model and tokenizing input…';
  try {
    const payload = { file: el.fileSelect.value };
    if (el.inputMode.value === 'text') payload.text = el.inputText.value;
    else {
      const parts = el.inputIds.value.split(/[\s,]+/).filter(Boolean);
      if (!parts.length || parts.some(part => !/^\d+$/.test(part))) throw new Error('Enter comma-separated nonnegative integer token IDs.');
      payload.token_ids = parts.map(Number);
    }
    const snapshot = await json('/api/trace/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    renderSnapshot(snapshot);
  } catch (error) { showError(error.message); el.activity.textContent = 'Trace could not start.'; }
  finally { state.busy = false; updateButtons(); }
});

async function advance() {
  const snapshot = await json(`/api/trace/${state.snapshot.session_id}/step`, { method: 'POST' });
  renderSnapshot(snapshot);
}
el.stepButton.addEventListener('click', async () => {
  state.busy = true; updateButtons(); clearError();
  el.activity.textContent = `Running ${state.snapshot.next_name}…`;
  try { await advance(); }
  catch (error) { showError(error.message); }
  finally { state.busy = false; updateButtons(); }
});
el.runAllButton.addEventListener('click', async () => {
  if (state.runAll) { state.runAll = false; el.activity.textContent = 'Stopping after the current step…'; return; }
  state.runAll = true; state.busy = true; updateButtons(); clearError();
  try {
    while (state.runAll && state.snapshot && !state.snapshot.done) {
      el.activity.textContent = `Running ${state.snapshot.next_name}…`;
      await advance();
      await new Promise(requestAnimationFrame);
    }
  } catch (error) { showError(error.message); }
  finally { state.runAll = false; state.busy = false; updateButtons(); }
});
el.continueButton.addEventListener('click', async () => {
  state.busy = true; updateButtons(); clearError();
  try {
    const snapshot = await json(`/api/trace/${state.snapshot.session_id}/continue`, { method: 'POST' });
    renderSnapshot(snapshot);
  } catch (error) { showError(error.message); }
  finally { state.busy = false; updateButtons(); }
});
el.resetButton.addEventListener('click', async () => {
  state.runAll = false; state.busy = true; updateButtons();
  try { await json(`/api/trace/${state.snapshot.session_id}`, { method: 'DELETE' }); }
  catch (error) { showError(error.message); }
  state.snapshot = null; state.request++; state.busy = false;
  el.history.replaceChildren(); el.tokenList.replaceChildren(); el.matrixCells.replaceChildren();
  el.historyCount.textContent = '0 outputs'; el.tokenCount.textContent = '0 tokens';
  el.stageTitle.textContent = 'Run a trace to inspect activations';
  el.stageSubtitle.textContent = 'Each stage retains its full output matrix.';
  el.stageCount.textContent = '—'; el.matrixStatus.textContent = 'No output yet';
  for (const field of [el.shapeValue, el.dtypeValue, el.minValue, el.maxValue, el.meanValue]) field.textContent = '—';
  el.progressText.textContent = 'Ready to start'; el.progressBar.style.width = '0';
  el.deviceLabel.textContent = 'No model loaded'; el.activity.textContent = 'Each click executes the next stage on the model.';
  el.predictions.hidden = true; el.matrixMessage.hidden = true; el.cellTooltip.hidden = true;
  updateButtons();
});

(async () => {
  try {
    const data = await json('/api/safetensors/files');
    if (!data.files.length) throw new Error('No local Safetensors model found.');
    for (const file of data.files) {
      const option = document.createElement('option'); option.value = file.path; option.textContent = file.path;
      el.fileSelect.append(option);
    }
    const preferred = new URLSearchParams(location.search).get('file');
    if (preferred && data.files.some(file => file.path === preferred)) el.fileSelect.value = preferred;
  } catch (error) { showError(error.message); }
})();
