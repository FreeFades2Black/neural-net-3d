/**
 * NeuralPulse 3D — Core Neural Network Math Engine
 * Pure ES module with zero external dependencies.
 * Compatible with modern browsers and Node.js 24+.
 */

function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

/**
 * Supported activation functions with metadata, value function, derivative (w.r.t. pre-activation x),
 * and mathematical output range.
 */
export const ACTIVATIONS = {
  relu: {
    name: 'relu',
    label: 'ReLU',
    formula: 'f(x) = max(0, x)',
    fn(x) {
      return x > 0 ? x : 0;
    },
    derivative(x) {
      return x > 0 ? 1 : 0;
    },
    range: [0, Infinity],
  },
  sigmoid: {
    name: 'sigmoid',
    label: 'Sigmoid',
    formula: 'f(x) = 1 / (1 + e^-x)',
    fn(x) {
      const clamped = clamp(x, -60, 60);
      return 1 / (1 + Math.exp(-clamped));
    },
    derivative(x) {
      const clamped = clamp(x, -60, 60);
      const s = 1 / (1 + Math.exp(-clamped));
      return s * (1 - s);
    },
    range: [0, 1],
  },
  tanh: {
    name: 'tanh',
    label: 'Tanh',
    formula: 'f(x) = tanh(x)',
    fn(x) {
      return Math.tanh(x);
    },
    derivative(x) {
      const t = Math.tanh(x);
      return 1 - t * t;
    },
    range: [-1, 1],
  },
};

/**
 * Creates a deterministic Mulberry32 PRNG returning floats in [0, 1).
 * @param {number} [seed=42]
 * @returns {() => number}
 */
export function createSeededRandom(seed = 42) {
  let state = seed >>> 0;
  return function nextRandom() {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function validateLayerSizes(layerSizes) {
  if (!Array.isArray(layerSizes) || layerSizes.length < 2) {
    throw new Error(
      'Invalid layerSizes: expected an array with at least 2 layers (input and output).'
    );
  }
  for (let i = 0; i < layerSizes.length; i++) {
    const size = layerSizes[i];
    if (!Number.isInteger(size) || size < 1) {
      throw new Error(
        `Invalid layer size at index ${i}: expected a positive integer >= 1, received ${size}.`
      );
    }
  }
}

function validateActivationName(name) {
  if (typeof name !== 'string' || !Object.prototype.hasOwnProperty.call(ACTIVATIONS, name)) {
    const valid = Object.keys(ACTIVATIONS).join(', ');
    throw new Error(`Unknown activation function "${name}". Expected one of: ${valid}.`);
  }
}

export class NeuralNetwork {
  /**
   * @param {number[]} [layerSizes=[4, 6, 6, 3]]
   * @param {{ activation?: string, seed?: number | null, learningRate?: number }} [options={}]
   */
  constructor(layerSizes = [4, 6, 6, 3], options = {}) {
    validateLayerSizes(layerSizes);

    const { activation = 'relu', seed = null, learningRate = 0.08 } = options;
    validateActivationName(activation);

    if (typeof learningRate !== 'number' || !Number.isFinite(learningRate) || learningRate <= 0) {
      throw new Error(
        `Invalid learningRate: expected a positive finite number, received ${learningRate}.`
      );
    }

    this.layerSizes = [...layerSizes];
    this.activationName = activation;
    this.learningRate = learningRate;
    this.weights = [];
    this.biases = [];
    this.activations = [];
    this.preActivations = [];
    this.pulseCount = 0;
    this.loss = 0;
    this.lastInput = null;
    this.lastOutput = null;

    this._initStateBuffers();
    this._initParameters(seed);
  }

  _initStateBuffers() {
    this.activations = this.layerSizes.map((size) => new Array(size).fill(0));
    this.preActivations = this.layerSizes.map((size) => new Array(size).fill(0));
  }

  _initParameters(seed = null) {
    const rng = seed !== null && seed !== undefined ? createSeededRandom(seed) : Math.random;
    const numLayers = this.layerSizes.length;
    const isHe = this.activationName === 'relu';

    this.weights = [];
    for (let l = 0; l < numLayers - 1; l++) {
      const fanIn = this.layerSizes[l];
      const fanOut = this.layerSizes[l + 1];
      const limit = isHe
        ? Math.sqrt(6 / fanIn)
        : Math.sqrt(6 / (fanIn + fanOut));

      const layerWeights = new Array(fanOut);
      for (let to = 0; to < fanOut; to++) {
        const row = new Array(fanIn);
        for (let from = 0; from < fanIn; from++) {
          row[from] = clamp((rng() * 2 - 1) * limit, -3, 3);
        }
        layerWeights[to] = row;
      }
      this.weights.push(layerWeights);
    }

    this.biases = new Array(numLayers);
    this.biases[0] = new Array(this.layerSizes[0]).fill(0);
    for (let l = 1; l < numLayers; l++) {
      const size = this.layerSizes[l];
      const layerBiases = new Array(size);
      for (let j = 0; j < size; j++) {
        layerBiases[j] = (rng() * 2 - 1) * 0.4;
      }
      this.biases[l] = layerBiases;
    }
  }

  /**
   * Changes the active activation function and refreshes activations if an input was previously propagated.
   * @param {string} name
   */
  setActivation(name) {
    validateActivationName(name);
    this.activationName = name;
    if (this.lastInput !== null) {
      this.forward(this.lastInput, { countPulse: false });
    }
  }

  /**
   * Rebuilds the network topology with new layer sizes, resetting pulse/loss/input history.
   * Preserves activationName and learningRate unless overridden in options.
   * @param {number[]} layerSizes
   * @param {{ activation?: string, seed?: number | null, learningRate?: number }} [options={}]
   */
  reconfigure(layerSizes, options = {}) {
    validateLayerSizes(layerSizes);

    const nextActivation = options.activation !== undefined ? options.activation : this.activationName;
    const nextLearningRate = options.learningRate !== undefined ? options.learningRate : this.learningRate;
    const seed = options.seed !== undefined ? options.seed : null;

    validateActivationName(nextActivation);
    if (
      typeof nextLearningRate !== 'number' ||
      !Number.isFinite(nextLearningRate) ||
      nextLearningRate <= 0
    ) {
      throw new Error(
        `Invalid learningRate: expected a positive finite number, received ${nextLearningRate}.`
      );
    }

    this.layerSizes = [...layerSizes];
    this.activationName = nextActivation;
    this.learningRate = nextLearningRate;
    this.pulseCount = 0;
    this.loss = 0;
    this.lastInput = null;
    this.lastOutput = null;

    this._initStateBuffers();
    this._initParameters(seed);
  }

  /**
   * Re-initializes all weights and biases. Recomputes forward pass if lastInput exists.
   * @param {number | null} [seed=null]
   */
  randomizeWeights(seed = null) {
    this._initParameters(seed);
    if (this.lastInput !== null) {
      this.forward(this.lastInput, { countPulse: false });
    }
  }

  /**
   * Runs forward propagation through all layers.
   * @param {number[]} inputVector
   * @param {{ countPulse?: boolean }} [options={}]
   */
  forward(inputVector, { countPulse = true } = {}) {
    const isArrayLike = Array.isArray(inputVector) || ArrayBuffer.isView(inputVector);
    if (!isArrayLike) {
      throw new Error('Invalid inputVector: expected an array of numbers.');
    }
    if (inputVector.length !== this.layerSizes[0]) {
      throw new Error(
        `Input dimension mismatch: expected length ${this.layerSizes[0]}, received ${inputVector.length}.`
      );
    }

    const inputSize = this.layerSizes[0];
    const inputCopy = new Array(inputSize);
    for (let i = 0; i < inputSize; i++) {
      const val = Number(inputVector[i]);
      if (!Number.isFinite(val)) {
        throw new Error(`Invalid input value at index ${i}: expected a finite number.`);
      }
      inputCopy[i] = val;
    }

    const numLayers = this.layerSizes.length;
    const actFn = ACTIVATIONS[this.activationName].fn;

    this.activations[0] = [...inputCopy];
    this.preActivations[0] = [...inputCopy];

    for (let l = 1; l < numLayers; l++) {
      const prevActivations = this.activations[l - 1];
      const layerWeights = this.weights[l - 1];
      const layerBiases = this.biases[l];
      const currSize = this.layerSizes[l];
      const prevSize = this.layerSizes[l - 1];

      for (let j = 0; j < currSize; j++) {
        let z = layerBiases[j];
        const wRow = layerWeights[j];
        for (let i = 0; i < prevSize; i++) {
          z += wRow[i] * prevActivations[i];
        }
        this.preActivations[l][j] = z;
        this.activations[l][j] = actFn(z);
      }
    }

    this.lastInput = [...this.activations[0]];
    this.lastOutput = [...this.activations[numLayers - 1]];

    if (countPulse) {
      this.pulseCount += 1;
    }

    const edgeSignals = [];
    for (let l = 0; l < numLayers - 1; l++) {
      const srcActivations = this.activations[l];
      const layerWeights = this.weights[l];
      const fromSize = this.layerSizes[l];
      const toSize = this.layerSizes[l + 1];

      for (let from = 0; from < fromSize; from++) {
        const sourceActivation = srcActivations[from];
        for (let to = 0; to < toSize; to++) {
          const weight = layerWeights[to][from];
          const signal = sourceActivation * weight;
          const strength = Math.min(1, Math.abs(signal));
          edgeSignals.push({
            layerIndex: l,
            from,
            to,
            weight,
            sourceActivation,
            signal,
            strength,
          });
        }
      }
    }

    return {
      input: [...this.activations[0]],
      activations: this.activations.map((layer) => [...layer]),
      preActivations: this.preActivations.map((layer) => [...layer]),
      output: [...this.activations[numLayers - 1]],
      edgeSignals,
      pulseId: this.pulseCount,
    };
  }

  /**
   * Generates a sample input vector matching the input layer size.
   * @param {'wave' | 'spike' | 'random'} [mode='wave']
   * @param {number} [step=this.pulseCount]
   * @returns {number[]}
   */
  generateSampleInput(mode = 'wave', step = this.pulseCount) {
    const n = this.layerSizes[0];
    const vec = new Array(n);

    if (mode === 'spike') {
      const activeIdx = ((Math.floor(step) % n) + n) % n;
      for (let i = 0; i < n; i++) {
        vec[i] = i === activeIdx ? 0.95 : 0.1;
      }
      return vec;
    }

    if (mode === 'random') {
      for (let i = 0; i < n; i++) {
        vec[i] = Math.random() * 2 - 1;
      }
      return vec;
    }

    // Default: 'wave'
    for (let i = 0; i < n; i++) {
      const phase = step * 0.45 + i * ((2 * Math.PI) / Math.max(n, 1));
      const harmonic = step * 0.2 - i * 0.5;
      vec[i] = clamp(Math.sin(phase) * 0.8 + Math.cos(harmonic) * 0.2, -1, 1);
    }
    return vec;
  }

  /**
   * Computes a smooth deterministic synthetic target bounded to the current activation's range.
   * @param {number[]} inputVec
   * @returns {number[]}
   */
  _computeSyntheticTarget(inputVec) {
    const nIn = inputVec.length;
    const nOut = this.layerSizes[this.layerSizes.length - 1];
    const scale = Math.sqrt(Math.max(nIn, 1));
    const [rangeMin, rangeMax] = ACTIVATIONS[this.activationName].range;
    const target = new Array(nOut);

    for (let k = 0; k < nOut; k++) {
      let projection = 0;
      for (let i = 0; i < nIn; i++) {
        projection += inputVec[i] * Math.cos((k + 1) * 1.25 + (i + 1) * 0.85);
      }
      const smooth = Math.tanh(projection / scale); // in (-1, 1)

      let val;
      if (rangeMin === -1 && rangeMax === 1) {
        // tanh: [-0.85, 0.85]
        val = smooth * 0.85;
      } else if (rangeMin === 0 && rangeMax === 1) {
        // sigmoid: [0.1, 0.9]
        val = 0.5 + smooth * 0.4;
      } else {
        // relu or general bounded positive range: [0.05, 0.95]
        const upper = Number.isFinite(rangeMax) ? rangeMax : 1;
        const lower = Number.isFinite(rangeMin) ? rangeMin : 0;
        const span = Math.max(upper - lower, 0);
        val = lower + (0.5 + smooth * 0.45) * span;
      }

      target[k] = clamp(val, rangeMin, rangeMax);
    }

    return target;
  }

  /**
   * Runs one simulation step: forward pass, synthetic target & MSE loss, and optional backprop update.
   * @param {{ input?: number[] | null, train?: boolean, mode?: 'wave' | 'spike' | 'random' }} [options={}]
   */
  simulateStep({ input = null, train = false, mode = 'wave' } = {}) {
    const vec =
      input !== null && input !== undefined
        ? input
        : this.generateSampleInput(mode, this.pulseCount);

    const result = this.forward(vec);
    const target = this._computeSyntheticTarget(result.input);
    const output = result.output;
    const nOut = output.length;

    let squaredErrorSum = 0;
    for (let k = 0; k < nOut; k++) {
      const diff = output[k] - target[k];
      squaredErrorSum += diff * diff;
    }
    this.loss = squaredErrorSum / nOut;

    if (train) {
      this._backpropagate(target);
      return {
        ...result,
        target,
        loss: this.loss,
        trained: true,
      };
    }

    return {
      ...result,
      target,
      loss: this.loss,
      trained: false,
    };
  }

  /**
   * Stable single-step backpropagation with gradient clipping [-1, 1] and weight decay/clamping [-3, 3].
   * @param {number[]} target
   */
  _backpropagate(target) {
    const numLayers = this.layerSizes.length;
    const lastLayer = numLayers - 1;
    const nOut = this.layerSizes[lastLayer];
    const derivFn = ACTIVATIONS[this.activationName].derivative;
    const lr = this.learningRate;
    const weightDecay = 1e-4;

    const deltas = new Array(numLayers);
    deltas[0] = null;

    // Output layer deltas
    const outDeltas = new Array(nOut);
    for (let k = 0; k < nOut; k++) {
      const dLoss_dAct = (2 / nOut) * (this.activations[lastLayer][k] - target[k]);
      const dAct_dPre = derivFn(this.preActivations[lastLayer][k]);
      outDeltas[k] = clamp(dLoss_dAct * dAct_dPre, -1, 1);
    }
    deltas[lastLayer] = outDeltas;

    // Hidden layer deltas
    for (let l = lastLayer - 1; l >= 1; l--) {
      const currSize = this.layerSizes[l];
      const nextSize = this.layerSizes[l + 1];
      const nextWeights = this.weights[l];
      const nextDeltas = deltas[l + 1];
      const currDeltas = new Array(currSize);

      for (let i = 0; i < currSize; i++) {
        let weightedDeltaSum = 0;
        for (let j = 0; j < nextSize; j++) {
          weightedDeltaSum += nextWeights[j][i] * nextDeltas[j];
        }
        const dAct_dPre = derivFn(this.preActivations[l][i]);
        currDeltas[i] = clamp(weightedDeltaSum * dAct_dPre, -1, 1);
      }
      deltas[l] = currDeltas;
    }

    // Update weights and biases
    for (let l = 0; l < lastLayer; l++) {
      const fromSize = this.layerSizes[l];
      const toSize = this.layerSizes[l + 1];
      const prevActivations = this.activations[l];
      const nextDeltas = deltas[l + 1];
      const layerWeights = this.weights[l];
      const nextBiases = this.biases[l + 1];

      for (let to = 0; to < toSize; to++) {
        const delta = nextDeltas[to];
        const gradB = clamp(delta, -1, 1);
        nextBiases[to] = clamp(nextBiases[to] - lr * gradB, -3, 3);

        const wRow = layerWeights[to];
        for (let from = 0; from < fromSize; from++) {
          const gradW = clamp(delta * prevActivations[from], -1, 1);
          const decayed = wRow[from] * (1 - weightDecay * lr);
          wRow[from] = clamp(decayed - lr * gradW, -3, 3);
        }
      }
    }
  }

  /**
   * Returns detailed inspection data for a single neuron.
   * @param {number} layerIndex
   * @param {number} nodeIndex
   */
  getNodeDetails(layerIndex, nodeIndex) {
    if (!Number.isInteger(layerIndex) || layerIndex < 0 || layerIndex >= this.layerSizes.length) {
      throw new Error(
        `Layer index ${layerIndex} is out of bounds [0, ${this.layerSizes.length - 1}].`
      );
    }
    const layerSize = this.layerSizes[layerIndex];
    if (!Number.isInteger(nodeIndex) || nodeIndex < 0 || nodeIndex >= layerSize) {
      throw new Error(
        `Node index ${nodeIndex} is out of bounds [0, ${layerSize - 1}] for layer ${layerIndex}.`
      );
    }

    const lastLayer = this.layerSizes.length - 1;
    let layerType;
    if (layerIndex === 0) {
      layerType = 'Input';
    } else if (layerIndex === lastLayer) {
      layerType = 'Output';
    } else {
      layerType = `Hidden ${layerIndex}`;
    }

    const activation = this.activations[layerIndex][nodeIndex];
    const preActivation = this.preActivations[layerIndex][nodeIndex];
    const bias = this.biases[layerIndex][nodeIndex];

    const incoming = [];
    if (layerIndex > 0) {
      const prevLayer = layerIndex - 1;
      const prevSize = this.layerSizes[prevLayer];
      const wRow = this.weights[prevLayer][nodeIndex];
      const prevActs = this.activations[prevLayer];
      for (let fromIndex = 0; fromIndex < prevSize; fromIndex++) {
        const weight = wRow[fromIndex];
        const sourceActivation = prevActs[fromIndex];
        incoming.push({
          fromLayer: prevLayer,
          fromIndex,
          weight,
          sourceActivation,
          contribution: sourceActivation * weight,
        });
      }
    }

    const outgoing = [];
    if (layerIndex < lastLayer) {
      const nextLayer = layerIndex + 1;
      const nextSize = this.layerSizes[nextLayer];
      const nextWeights = this.weights[layerIndex];
      for (let toIndex = 0; toIndex < nextSize; toIndex++) {
        const weight = nextWeights[toIndex][nodeIndex];
        outgoing.push({
          toLayer: nextLayer,
          toIndex,
          weight,
          contribution: activation * weight,
        });
      }
    }

    return {
      layerIndex,
      nodeIndex,
      layerType,
      activation,
      preActivation,
      bias,
      activationFn: this.activationName,
      incoming,
      outgoing,
    };
  }

  /**
   * Returns summary statistics for the network.
   */
  getStats() {
    let totalNodes = 0;
    for (let l = 0; l < this.layerSizes.length; l++) {
      totalNodes += this.layerSizes[l];
    }

    let totalSynapses = 0;
    for (let l = 0; l < this.layerSizes.length - 1; l++) {
      totalSynapses += this.layerSizes[l] * this.layerSizes[l + 1];
    }

    return {
      layers: [...this.layerSizes],
      totalNodes,
      totalSynapses,
      activationFn: this.activationName,
      pulseCount: this.pulseCount,
      loss: this.loss,
    };
  }
}
