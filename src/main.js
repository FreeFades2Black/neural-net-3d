import { NeuralNetwork, ACTIVATIONS } from './network_math.js';
import { NeuralScene } from './scene.js';

const PRESETS = {
  compact: { inputNodes: 3, hiddenLayers: 1, hiddenNodes: 4, outputNodes: 2 },
  classic: { inputNodes: 4, hiddenLayers: 2, hiddenNodes: 6, outputNodes: 3 },
  deep: { inputNodes: 4, hiddenLayers: 4, hiddenNodes: 5, outputNodes: 3 },
  wide: { inputNodes: 6, hiddenLayers: 2, hiddenNodes: 10, outputNodes: 4 },
};

const FALLBACK_FORMULAS = {
  relu: 'f(x) = max(0, x)',
  sigmoid: 'f(x) = 1 / (1 + e^-x)',
  tanh: 'f(x) = tanh(x)',
};

const BASE_PULSE_INTERVAL_MS = 1400;

const state = {
  inputNodes: 4,
  hiddenLayers: 2,
  hiddenNodes: 6,
  outputNodes: 3,
  activation: 'relu',
  inputMode: 'wave',
  pulseSpeed: 1.0,
  continuous: true,
  liveTraining: false,
  autoRotate: true,
  bloomEnabled: true,
  hudHidden: false,
  hoveredNode: null,
  selectedNode: null,
  lastResult: null,
  pointerX: 0,
  pointerY: 0,
};

// DOM References
const el = {
  viewport: document.getElementById('viewport'),
  hudRestoreBtn: document.getElementById('hud-restore-btn'),
  archBadge: document.getElementById('arch-badge'),
  kpiNeurons: document.getElementById('kpi-neurons'),
  kpiSynapses: document.getElementById('kpi-synapses'),
  kpiPulses: document.getElementById('kpi-pulses'),
  kpiLoss: document.getElementById('kpi-loss'),
  kpiFps: document.getElementById('kpi-fps'),

  btnAutoRotate: document.getElementById('btn-autorotate'),
  btnBloom: document.getElementById('btn-bloom'),
  btnResetView: document.getElementById('btn-reset-view'),
  btnHideHud: document.getElementById('btn-hide-hud'),

  pulseStatusPill: document.getElementById('pulse-status-pill'),
  btnStepPulse: document.getElementById('btn-step-pulse'),
  btnContinuous: document.getElementById('btn-continuous'),
  toggleTraining: document.getElementById('toggle-training'),
  inputModeGroup: document.getElementById('input-mode-group'),
  sliderPulseSpeed: document.getElementById('slider-pulse-speed'),
  valPulseSpeed: document.getElementById('val-pulse-speed'),

  activationGroup: document.getElementById('activation-group'),
  activationFormula: document.getElementById('activation-formula'),

  presetGroup: document.getElementById('preset-group'),
  sliderInputNodes: document.getElementById('slider-input-nodes'),
  valInputNodes: document.getElementById('val-input-nodes'),
  sliderHiddenLayers: document.getElementById('slider-hidden-layers'),
  valHiddenLayers: document.getElementById('val-hidden-layers'),
  sliderHiddenNodes: document.getElementById('slider-hidden-nodes'),
  valHiddenNodes: document.getElementById('val-hidden-nodes'),
  sliderOutputNodes: document.getElementById('slider-output-nodes'),
  valOutputNodes: document.getElementById('val-output-nodes'),
  btnRandomize: document.getElementById('btn-randomize'),

  inspectorModeBadge: document.getElementById('inspector-mode-badge'),
  btnUnpin: document.getElementById('btn-unpin'),
  inspectorEmpty: document.getElementById('inspector-empty'),
  inspectorDetail: document.getElementById('inspector-detail'),
  outputActLabel: document.getElementById('output-act-label'),
  outputBarsList: document.getElementById('output-bars-list'),

  nodeLayerPill: document.getElementById('node-layer-pill'),
  nodeCoord: document.getElementById('node-coord'),
  metricActivation: document.getElementById('metric-activation'),
  metricPreact: document.getElementById('metric-preact'),
  metricBias: document.getElementById('metric-bias'),
  meterPct: document.getElementById('meter-pct'),
  meterFill: document.getElementById('meter-fill'),
  incomingCount: document.getElementById('incoming-count'),
  incomingList: document.getElementById('incoming-list'),
  outgoingCount: document.getElementById('outgoing-count'),
  outgoingList: document.getElementById('outgoing-list'),

  hoverTooltip: document.getElementById('hover-tooltip'),
};

function buildLayerSizes() {
  const sizes = [state.inputNodes];
  for (let i = 0; i < state.hiddenLayers; i += 1) {
    sizes.push(state.hiddenNodes);
  }
  sizes.push(state.outputNodes);
  return sizes;
}

function formatNum(value, decimals = 3) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return value.toFixed(decimals);
}

function formatSigned(value, decimals = 3) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return `${value >= 0 ? '+' : ''}${value.toFixed(decimals)}`;
}

function isValidNodeRef(nodeRef) {
  return (
    nodeRef !== null &&
    typeof nodeRef === 'object' &&
    typeof nodeRef.layerIndex === 'number' &&
    typeof nodeRef.nodeIndex === 'number'
  );
}

function normalizeActivationRatio(value, activationKey) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 0;
  if (activationKey === 'tanh') {
    return Math.min(1, Math.abs(value));
  }
  if (activationKey === 'sigmoid') {
    return Math.max(0, Math.min(1, value));
  }
  // ReLU or unbounded positive
  return Math.max(0, Math.min(1, Math.tanh(Math.abs(value) * 0.85)));
}

function getLayerDisplayInfo(layerIndex, totalLayers) {
  if (layerIndex === 0) {
    return { label: 'Input Layer', typeClass: 'type-input' };
  }
  if (layerIndex === totalLayers - 1) {
    return { label: 'Output Layer', typeClass: 'type-output' };
  }
  return { label: `Hidden ${layerIndex}`, typeClass: 'type-hidden' };
}

// Instantiate core neural network & 3D scene
const network = new NeuralNetwork(buildLayerSizes(), {
  activation: state.activation,
  seed: 42,
});

const scene = new NeuralScene(el.viewport, {
  onNodeHover: handleNodeHover,
  onNodeSelect: handleNodeSelect,
});

let continuousTimerId = null;
let statsTimerId = null;
let renderedInspectorKey = null;

function syncSceneOptions() {
  if (typeof scene.setAutoRotate === 'function') {
    scene.setAutoRotate(state.autoRotate);
  }
  if (typeof scene.setBloomEnabled === 'function') {
    scene.setBloomEnabled(state.bloomEnabled);
  }
  if (typeof scene.setPulseSpeed === 'function') {
    scene.setPulseSpeed(state.pulseSpeed);
  }
}

function updateTopBarStats() {
  const stats = network.getStats();
  const layers = Array.isArray(stats.layers) ? stats.layers : buildLayerSizes();
  el.archBadge.textContent = layers.join(' → ');
  el.kpiNeurons.textContent = String(stats.totalNodes ?? layers.reduce((a, b) => a + b, 0));
  el.kpiSynapses.textContent = String(stats.totalSynapses ?? 0);
  el.kpiPulses.textContent = String(stats.pulseCount ?? 0);

  const lossVal =
    typeof state.lastResult?.loss === 'number' && Number.isFinite(state.lastResult.loss)
      ? state.lastResult.loss
      : stats.loss;
  el.kpiLoss.textContent =
    typeof lossVal === 'number' && Number.isFinite(lossVal) ? lossVal.toFixed(4) : '—';
}

function updateActivationUI() {
  const buttons = el.activationGroup.querySelectorAll('.seg-btn');
  buttons.forEach((btn) => {
    const active = btn.dataset.activation === state.activation;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });

  const info = ACTIVATIONS?.[state.activation];
  const formula = info?.formula || FALLBACK_FORMULAS[state.activation] || '';
  el.activationFormula.textContent = formula;
  el.outputActLabel.textContent = info?.label || state.activation.toUpperCase();
}

function syncPresetHighlight() {
  const buttons = el.presetGroup.querySelectorAll('.preset-btn');
  buttons.forEach((btn) => {
    const preset = PRESETS[btn.dataset.preset];
    const matches =
      preset &&
      preset.inputNodes === state.inputNodes &&
      preset.hiddenLayers === state.hiddenLayers &&
      preset.hiddenNodes === state.hiddenNodes &&
      preset.outputNodes === state.outputNodes;
    btn.classList.toggle('active', Boolean(matches));
  });
}

function syncTopologySliders() {
  el.sliderInputNodes.value = String(state.inputNodes);
  el.valInputNodes.textContent = String(state.inputNodes);
  el.sliderHiddenLayers.value = String(state.hiddenLayers);
  el.valHiddenLayers.textContent = String(state.hiddenLayers);
  el.sliderHiddenNodes.value = String(state.hiddenNodes);
  el.valHiddenNodes.textContent = String(state.hiddenNodes);
  el.sliderOutputNodes.value = String(state.outputNodes);
  el.valOutputNodes.textContent = String(state.outputNodes);
  syncPresetHighlight();
}

function positionTooltip(clientX, clientY) {
  const tooltip = el.hoverTooltip;
  if (tooltip.classList.contains('hidden')) return;

  const offset = 16;
  const rect = tooltip.getBoundingClientRect();
  const maxX = window.innerWidth - rect.width - 12;
  const maxY = window.innerHeight - rect.height - 12;

  let x = clientX + offset;
  let y = clientY + offset;
  if (x > maxX) x = Math.max(12, clientX - rect.width - offset);
  if (y > maxY) y = Math.max(12, clientY - rect.height - offset);

  tooltip.style.transform = `translate3d(${Math.round(x)}px, ${Math.round(y)}px, 0)`;
}

function updateHoverTooltip() {
  if (!state.hoveredNode || state.hudHidden) {
    el.hoverTooltip.classList.add('hidden');
    return;
  }

  let details;
  try {
    details = network.getNodeDetails(state.hoveredNode.layerIndex, state.hoveredNode.nodeIndex);
  } catch {
    el.hoverTooltip.classList.add('hidden');
    return;
  }
  if (!details) {
    el.hoverTooltip.classList.add('hidden');
    return;
  }

  const idText = `L${details.layerIndex}·N${details.nodeIndex}`;
  const actText = formatNum(details.activation, 2);
  const biasText = details.layerIndex === 0 ? '—' : formatSigned(details.bias, 2);

  el.hoverTooltip.innerHTML =
    `<span class="tt-id">${idText}</span>` +
    `<span class="tt-sep">|</span>` +
    `<span class="tt-label">act:</span> ${actText}` +
    `<span class="tt-sep">|</span>` +
    `<span class="tt-label">bias:</span> ${biasText}`;

  el.hoverTooltip.classList.remove('hidden');
  positionTooltip(state.pointerX, state.pointerY);
}

function renderOutputOverview() {
  const stats = network.getStats();
  const layers = Array.isArray(stats.layers) ? stats.layers : buildLayerSizes();
  const outputLayerIdx = layers.length - 1;
  const outputCount = layers[outputLayerIdx] || 0;

  if (renderedInspectorKey !== `overview:${outputLayerIdx}:${outputCount}`) {
    el.outputBarsList.innerHTML = '';
    for (let i = 0; i < outputCount; i += 1) {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'output-bar-row';
      row.dataset.layerIndex = String(outputLayerIdx);
      row.dataset.nodeIndex = String(i);
      row.innerHTML =
        `<div class="output-bar-head">` +
        `<span class="output-bar-name">Out N${i}</span>` +
        `<span class="output-bar-val">0.000</span>` +
        `</div>` +
        `<div class="output-bar-track"><div class="output-bar-fill"></div></div>`;
      row.addEventListener('click', () => {
        pinNode({ layerIndex: outputLayerIdx, nodeIndex: i });
      });
      el.outputBarsList.appendChild(row);
    }
    renderedInspectorKey = `overview:${outputLayerIdx}:${outputCount}`;
  }

  const rows = el.outputBarsList.children;
  for (let i = 0; i < rows.length; i += 1) {
    const details = network.getNodeDetails(outputLayerIdx, i);
    const val = details?.activation ?? 0;
    const ratio = normalizeActivationRatio(val, state.activation);
    const valEl = rows[i].querySelector('.output-bar-val');
    const fillEl = rows[i].querySelector('.output-bar-fill');
    if (valEl) valEl.textContent = formatNum(val, 3);
    if (fillEl) {
      fillEl.style.width = `${Math.round(ratio * 100)}%`;
      fillEl.classList.toggle('negative', val < 0);
    }
  }
}

function createSynapseRowElement(targetLayer, targetIndex, labelPrefix, weight) {
  const row = document.createElement('button');
  row.type = 'button';
  row.className = 'synapse-row';
  row.setAttribute('role', 'listitem');
  row.title = `Inspect L${targetLayer} · N${targetIndex}`;

  const isPos = weight >= 0;
  const widthPct = Math.min(100, Math.max(4, Math.round((Math.abs(weight) / 2.0) * 100)));

  row.innerHTML =
    `<div class="synapse-row-top">` +
    `<span class="synapse-node-ref">${labelPrefix} L${targetLayer}·N${targetIndex}</span>` +
    `<span class="synapse-weight ${isPos ? 'pos' : 'neg'}">${formatSigned(weight, 3)}</span>` +
    `</div>` +
    `<div class="synapse-bar-track">` +
    `<div class="synapse-bar-fill ${isPos ? 'pos' : 'neg'}" style="width:${widthPct}%"></div>` +
    `</div>`;

  row.addEventListener('click', () => {
    pinNode({ layerIndex: targetLayer, nodeIndex: targetIndex });
  });

  return row;
}

function updateSynapseList(containerEl, synapses, direction, rebuild) {
  if (!Array.isArray(synapses) || synapses.length === 0) {
    if (rebuild || containerEl.children.length === 0) {
      containerEl.innerHTML =
        `<div class="synapse-empty">${direction === 'in' ? 'Input layer (no incoming)' : 'Output layer (no outgoing)'}</div>`;
    }
    return;
  }

  const maxAbsWeight = Math.max(
    1.2,
    ...synapses.map((s) => Math.abs(typeof s.weight === 'number' ? s.weight : 0))
  );

  if (rebuild || containerEl.children.length !== synapses.length) {
    containerEl.innerHTML = '';
    const fragment = document.createDocumentFragment();
    for (const s of synapses) {
      const targetLayer = direction === 'in' ? s.fromLayer : s.toLayer;
      const targetIndex = direction === 'in' ? s.fromIndex : s.toIndex;
      const arrow = direction === 'in' ? '←' : '→';
      const row = createSynapseRowElement(targetLayer, targetIndex, arrow, s.weight ?? 0);
      const fill = row.querySelector('.synapse-bar-fill');
      if (fill) {
        const pct = Math.min(100, Math.max(4, Math.round((Math.abs(s.weight ?? 0) / maxAbsWeight) * 100)));
        fill.style.width = `${pct}%`;
      }
      fragment.appendChild(row);
    }
    containerEl.appendChild(fragment);
    return;
  }

  // Update existing rows in-place to preserve scroll position during live pulses/training
  const rows = containerEl.children;
  for (let i = 0; i < synapses.length; i += 1) {
    const w = synapses[i].weight ?? 0;
    const isPos = w >= 0;
    const pct = Math.min(100, Math.max(4, Math.round((Math.abs(w) / maxAbsWeight) * 100)));
    const weightEl = rows[i].querySelector('.synapse-weight');
    const fillEl = rows[i].querySelector('.synapse-bar-fill');
    if (weightEl) {
      weightEl.textContent = formatSigned(w, 3);
      weightEl.classList.toggle('pos', isPos);
      weightEl.classList.toggle('neg', !isPos);
    }
    if (fillEl) {
      fillEl.style.width = `${pct}%`;
      fillEl.classList.toggle('pos', isPos);
      fillEl.classList.toggle('neg', !isPos);
    }
  }
}

function updateInspector() {
  const activeRef = state.selectedNode || state.hoveredNode;

  if (!activeRef) {
    el.inspectorEmpty.classList.remove('hidden');
    el.inspectorDetail.classList.add('hidden');
    el.btnUnpin.classList.add('hidden');
    el.inspectorModeBadge.textContent = 'Overview';
    el.inspectorModeBadge.className = 'status-pill muted';
    renderOutputOverview();
    return;
  }

  let details;
  try {
    details = network.getNodeDetails(activeRef.layerIndex, activeRef.nodeIndex);
  } catch {
    details = null;
  }

  if (!details) {
    state.selectedNode = null;
    state.hoveredNode = null;
    updateInspector();
    return;
  }

  const isPinned = Boolean(state.selectedNode);
  el.inspectorEmpty.classList.add('hidden');
  el.inspectorDetail.classList.remove('hidden');
  el.btnUnpin.classList.toggle('hidden', !isPinned);
  el.inspectorModeBadge.textContent = isPinned ? 'Pinned' : 'Preview';
  el.inspectorModeBadge.className = `status-pill ${isPinned ? 'pinned' : 'preview'}`;

  const stats = network.getStats();
  const totalLayers = Array.isArray(stats.layers) ? stats.layers.length : buildLayerSizes().length;
  const layerInfo = getLayerDisplayInfo(details.layerIndex, totalLayers);

  el.nodeLayerPill.textContent = layerInfo.label;
  el.nodeLayerPill.className = `layer-pill ${layerInfo.typeClass}`;
  el.nodeCoord.textContent = `L${details.layerIndex} · N${details.nodeIndex}`;

  const actVal = details.activation ?? 0;
  el.metricActivation.textContent = formatNum(actVal, 3);
  el.metricActivation.classList.toggle('cyan', actVal >= 0);
  el.metricActivation.classList.toggle('magenta', actVal < 0);

  el.metricPreact.textContent = details.layerIndex === 0 ? '—' : formatNum(details.preActivation, 3);
  el.metricBias.textContent = details.layerIndex === 0 ? '—' : formatSigned(details.bias, 3);

  const ratio = normalizeActivationRatio(actVal, state.activation);
  const pct = Math.round(ratio * 100);
  el.meterPct.textContent = `${pct}%`;
  el.meterFill.style.width = `${pct}%`;
  el.meterFill.classList.toggle('negative', actVal < 0);

  const incoming = Array.isArray(details.incoming) ? details.incoming : [];
  const outgoing = Array.isArray(details.outgoing) ? details.outgoing : [];
  el.incomingCount.textContent = String(incoming.length);
  el.outgoingCount.textContent = String(outgoing.length);

  const nodeKey = `node:${details.layerIndex}:${details.nodeIndex}:${incoming.length}:${outgoing.length}`;
  const shouldRebuild = renderedInspectorKey !== nodeKey;
  updateSynapseList(el.incomingList, incoming, 'in', shouldRebuild);
  updateSynapseList(el.outgoingList, outgoing, 'out', shouldRebuild);
  renderedInspectorKey = nodeKey;
}

function pinNode(nodeRef) {
  if (isValidNodeRef(nodeRef)) {
    state.selectedNode = { layerIndex: nodeRef.layerIndex, nodeIndex: nodeRef.nodeIndex };
  } else {
    state.selectedNode = null;
  }
  if (typeof scene.setSelectedNode === 'function') {
    scene.setSelectedNode(state.selectedNode);
  }
  updateInspector();
}

function handleNodeHover(nodeRef, screenPos) {
  if (screenPos && typeof screenPos === 'object') {
    if (typeof screenPos.x === 'number' && typeof screenPos.y === 'number') {
      state.pointerX = screenPos.x;
      state.pointerY = screenPos.y;
    } else if (typeof screenPos.clientX === 'number' && typeof screenPos.clientY === 'number') {
      state.pointerX = screenPos.clientX;
      state.pointerY = screenPos.clientY;
    }
  }

  state.hoveredNode = isValidNodeRef(nodeRef)
    ? { layerIndex: nodeRef.layerIndex, nodeIndex: nodeRef.nodeIndex }
    : null;

  updateHoverTooltip();

  // Only refresh right inspector on hover when nothing is pinned
  if (!state.selectedNode) {
    updateInspector();
  }
}

function handleNodeSelect(nodeRef) {
  if (isValidNodeRef(nodeRef)) {
    pinNode(nodeRef);
  } else {
    pinNode(null);
  }
}

function stepPulse() {
  const result = network.simulateStep({
    train: state.liveTraining,
    mode: state.inputMode,
  });
  state.lastResult = result;

  if (typeof scene.updateWeightsAndActivations === 'function') {
    scene.updateWeightsAndActivations(network);
  }
  if (typeof scene.triggerPulse === 'function') {
    scene.triggerPulse(result);
  }

  updateTopBarStats();
  updateInspector();
  updateHoverTooltip();
  return result;
}

function syncContinuousTimer() {
  if (continuousTimerId !== null) {
    clearInterval(continuousTimerId);
    continuousTimerId = null;
  }

  el.btnContinuous.classList.toggle('active', state.continuous);
  el.btnContinuous.setAttribute('aria-pressed', String(state.continuous));
  el.pulseStatusPill.textContent = state.continuous ? 'Streaming' : 'Manual';
  el.pulseStatusPill.className = `status-pill ${state.continuous ? 'live' : 'paused'}`;

  if (state.continuous) {
    const intervalMs = Math.max(420, Math.round(BASE_PULSE_INTERVAL_MS / state.pulseSpeed));
    continuousTimerId = window.setInterval(() => {
      if (!document.hidden) {
        stepPulse();
      }
    }, intervalMs);
  }
}

function rebuildTopology() {
  const layerSizes = buildLayerSizes();
  network.reconfigure(layerSizes, { activation: state.activation });

  state.selectedNode = null;
  state.hoveredNode = null;
  renderedInspectorKey = null;
  el.hoverTooltip.classList.add('hidden');

  if (typeof scene.setSelectedNode === 'function') {
    scene.setSelectedNode(null);
  }
  scene.buildNetwork(network);
  syncTopologySliders();
  stepPulse();
}

function toggleHudVisibility(forceValue) {
  state.hudHidden = typeof forceValue === 'boolean' ? forceValue : !state.hudHidden;
  document.body.classList.toggle('hud-hidden', state.hudHidden);
  if (state.hudHidden) {
    el.hoverTooltip.classList.add('hidden');
  }
}

function bindEvents() {
  // Pointer position tracking for floating hover tooltip
  window.addEventListener(
    'pointermove',
    (e) => {
      state.pointerX = e.clientX;
      state.pointerY = e.clientY;
      if (state.hoveredNode && !state.hudHidden) {
        positionTooltip(e.clientX, e.clientY);
      }
    },
    { passive: true }
  );

  // Top bar quick controls
  el.btnAutoRotate.addEventListener('click', () => {
    state.autoRotate = !state.autoRotate;
    el.btnAutoRotate.classList.toggle('active', state.autoRotate);
    el.btnAutoRotate.setAttribute('aria-pressed', String(state.autoRotate));
    if (typeof scene.setAutoRotate === 'function') {
      scene.setAutoRotate(state.autoRotate);
    }
  });

  el.btnBloom.addEventListener('click', () => {
    state.bloomEnabled = !state.bloomEnabled;
    el.btnBloom.classList.toggle('active', state.bloomEnabled);
    el.btnBloom.setAttribute('aria-pressed', String(state.bloomEnabled));
    if (typeof scene.setBloomEnabled === 'function') {
      scene.setBloomEnabled(state.bloomEnabled);
    }
  });

  el.btnResetView.addEventListener('click', () => {
    if (typeof scene.resetCamera === 'function') {
      scene.resetCamera();
    }
  });

  el.btnHideHud.addEventListener('click', () => toggleHudVisibility(true));
  el.hudRestoreBtn.addEventListener('click', () => toggleHudVisibility(false));

  // Inference Pulse controls
  el.btnStepPulse.addEventListener('click', () => {
    stepPulse();
  });

  el.btnContinuous.addEventListener('click', () => {
    state.continuous = !state.continuous;
    syncContinuousTimer();
  });

  el.toggleTraining.addEventListener('change', (e) => {
    state.liveTraining = e.target.checked;
  });

  el.inputModeGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('.seg-btn');
    if (!btn || !btn.dataset.mode) return;
    state.inputMode = btn.dataset.mode;
    el.inputModeGroup.querySelectorAll('.seg-btn').forEach((b) => {
      const active = b.dataset.mode === state.inputMode;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    });
    stepPulse();
  });

  el.sliderPulseSpeed.addEventListener('input', (e) => {
    const speed = parseFloat(e.target.value);
    if (!Number.isFinite(speed)) return;
    state.pulseSpeed = speed;
    el.valPulseSpeed.textContent = `${speed.toFixed(1)}x`;
    if (typeof scene.setPulseSpeed === 'function') {
      scene.setPulseSpeed(speed);
    }
    syncContinuousTimer();
  });

  // Activation Function controls
  el.activationGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('.seg-btn');
    if (!btn || !btn.dataset.activation) return;
    const nextAct = btn.dataset.activation;
    if (nextAct === state.activation) return;
    state.activation = nextAct;
    network.setActivation(nextAct);
    updateActivationUI();
    stepPulse();
  });

  // Topology Presets
  el.presetGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('.preset-btn');
    if (!btn) return;
    const preset = PRESETS[btn.dataset.preset];
    if (!preset) return;
    state.inputNodes = preset.inputNodes;
    state.hiddenLayers = preset.hiddenLayers;
    state.hiddenNodes = preset.hiddenNodes;
    state.outputNodes = preset.outputNodes;
    rebuildTopology();
  });

  // Topology Sliders
  const bindTopologySlider = (sliderEl, valEl, stateKey) => {
    sliderEl.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      if (!Number.isFinite(val)) return;
      valEl.textContent = String(val);
      state[stateKey] = val;
      rebuildTopology();
    });
  };

  bindTopologySlider(el.sliderInputNodes, el.valInputNodes, 'inputNodes');
  bindTopologySlider(el.sliderHiddenLayers, el.valHiddenLayers, 'hiddenLayers');
  bindTopologySlider(el.sliderHiddenNodes, el.valHiddenNodes, 'hiddenNodes');
  bindTopologySlider(el.sliderOutputNodes, el.valOutputNodes, 'outputNodes');

  // Randomize Weights
  el.btnRandomize.addEventListener('click', () => {
    network.randomizeWeights();
    if (typeof scene.updateWeightsAndActivations === 'function') {
      scene.updateWeightsAndActivations(network);
    }
    stepPulse();
  });

  // Unpin button in Node Inspector
  el.btnUnpin.addEventListener('click', () => {
    pinNode(null);
  });

  // Keyboard Shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const target = e.target;
    const tag = target && target.tagName ? target.tagName.toUpperCase() : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target?.isContentEditable) {
      return;
    }

    if (e.code === 'Space') {
      if (tag === 'BUTTON') return;
      e.preventDefault();
      stepPulse();
      return;
    }

    const key = e.key.toLowerCase();
    if (key === 'r') {
      e.preventDefault();
      if (typeof scene.resetCamera === 'function') {
        scene.resetCamera();
      }
    } else if (key === 'h') {
      e.preventDefault();
      toggleHudVisibility();
    } else if (e.key === 'Escape' && state.selectedNode) {
      pinNode(null);
    }
  });

  // Cleanup on unload
  window.addEventListener('beforeunload', () => {
    if (continuousTimerId !== null) clearInterval(continuousTimerId);
    if (statsTimerId !== null) clearInterval(statsTimerId);
    if (typeof scene.dispose === 'function') {
      scene.dispose();
    }
  });
}

function startRenderStatsLoop() {
  statsTimerId = window.setInterval(() => {
    if (typeof scene.getRenderStats !== 'function') return;
    const renderStats = scene.getRenderStats();
    if (renderStats && typeof renderStats.fps === 'number' && Number.isFinite(renderStats.fps)) {
      el.kpiFps.textContent = String(Math.round(renderStats.fps));
    }
  }, 350);
}

// Initialize App
function init() {
  bindEvents();
  syncTopologySliders();
  updateActivationUI();
  syncSceneOptions();

  scene.buildNetwork(network);
  stepPulse();
  syncContinuousTimer();
  startRenderStatsLoop();
}

window.__neuralPulse = {
  network,
  scene,
  stepPulse,
};

init();
