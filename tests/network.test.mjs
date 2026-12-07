import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  ACTIVATIONS,
  createSeededRandom,
  NeuralNetwork,
} from '../src/network_math.js';

const EPS = 1e-10;

function assertClose(actual, expected, eps = EPS, message) {
  assert.equal(
    typeof actual,
    'number',
    message ?? `Expected finite number, got ${typeof actual}`
  );
  assert.ok(
    Number.isFinite(actual),
    message ?? `Expected finite number, got ${actual}`
  );
  assert.ok(
    Math.abs(actual - expected) <= eps,
    message ?? `Expected ${actual} to be within ${eps} of ${expected}`
  );
}

function cloneWeights(weights) {
  return weights.map((layer) => layer.map((row) => [...row]));
}

function buildManualNetwork(activation) {
  const net = new NeuralNetwork([2, 2, 1], { activation, seed: 42 });
  // weights[l][to][from]
  net.weights = [
    [
      [0.5, -0.8],
      [-0.6, 2.0],
    ],
    [[1.5, -0.75]],
  ];
  net.biases = [
    [0, 0],
    [0.3, -0.4],
    [0.2],
  ];
  return net;
}

describe('1. Activation math (relu, sigmoid, tanh)', () => {
  it('exposes complete metadata for relu, sigmoid, and tanh', () => {
    for (const key of ['relu', 'sigmoid', 'tanh']) {
      const act = ACTIVATIONS[key];
      assert.ok(act, `Missing activation "${key}"`);
      assert.equal(act.name, key);
      assert.equal(typeof act.label, 'string');
      assert.ok(act.label.length > 0);
      assert.equal(typeof act.formula, 'string');
      assert.ok(act.formula.length > 0);
      assert.equal(typeof act.fn, 'function');
      assert.equal(typeof act.derivative, 'function');
      assert.ok(Array.isArray(act.range) && act.range.length === 2);
    }
  });

  it('computes exact values at -2, 0, and 2', () => {
    // ReLU
    assert.equal(ACTIVATIONS.relu.fn(-2), 0);
    assert.equal(ACTIVATIONS.relu.fn(0), 0);
    assert.equal(ACTIVATIONS.relu.fn(2), 2);

    // Sigmoid
    assertClose(ACTIVATIONS.sigmoid.fn(-2), 1 / (1 + Math.exp(2)));
    assertClose(ACTIVATIONS.sigmoid.fn(0), 0.5);
    assertClose(ACTIVATIONS.sigmoid.fn(2), 1 / (1 + Math.exp(-2)));

    // Tanh
    assertClose(ACTIVATIONS.tanh.fn(-2), Math.tanh(-2));
    assertClose(ACTIVATIONS.tanh.fn(0), 0);
    assertClose(ACTIVATIONS.tanh.fn(2), Math.tanh(2));
  });

  it('remains numerically stable (no NaN/Infinity) at extreme values -1000 and 1000', () => {
    for (const key of ['relu', 'sigmoid', 'tanh']) {
      const { fn, derivative } = ACTIVATIONS[key];
      for (const x of [-1000, 1000]) {
        const y = fn(x);
        const dy = derivative(x);
        assert.ok(
          Number.isFinite(y),
          `${key}.fn(${x}) must be finite, got ${y}`
        );
        assert.ok(
          Number.isFinite(dy),
          `${key}.derivative(${x}) must be finite, got ${dy}`
        );
      }
    }

    assert.equal(ACTIVATIONS.relu.fn(-1000), 0);
    assert.equal(ACTIVATIONS.relu.fn(1000), 1000);
    assert.ok(ACTIVATIONS.sigmoid.fn(-1000) >= 0 && ACTIVATIONS.sigmoid.fn(-1000) < 1e-12);
    assert.ok(ACTIVATIONS.sigmoid.fn(1000) <= 1 && ACTIVATIONS.sigmoid.fn(1000) > 1 - 1e-12);
    assertClose(ACTIVATIONS.tanh.fn(-1000), -1, 1e-12);
    assertClose(ACTIVATIONS.tanh.fn(1000), 1, 1e-12);
  });

  it('computes exact derivatives at -2, 0, and 2', () => {
    // ReLU
    assert.equal(ACTIVATIONS.relu.derivative(-2), 0);
    assert.equal(ACTIVATIONS.relu.derivative(0), 0);
    assert.equal(ACTIVATIONS.relu.derivative(2), 1);

    // Sigmoid: s(x) * (1 - s(x))
    for (const x of [-2, 0, 2]) {
      const s = 1 / (1 + Math.exp(-x));
      assertClose(ACTIVATIONS.sigmoid.derivative(x), s * (1 - s));
    }
    assertClose(ACTIVATIONS.sigmoid.derivative(0), 0.25);

    // Tanh: 1 - tanh(x)^2
    for (const x of [-2, 0, 2]) {
      const t = Math.tanh(x);
      assertClose(ACTIVATIONS.tanh.derivative(x), 1 - t * t);
    }
    assertClose(ACTIVATIONS.tanh.derivative(0), 1);
  });
});

describe('2. Constructor & validation', () => {
  it('initializes default architecture [4, 6, 6, 3] with valid weight and bias shapes', () => {
    const net = new NeuralNetwork();
    assert.deepEqual(net.layerSizes, [4, 6, 6, 3]);

    // Weight matrix shapes: weights[l][to][from]
    assert.equal(net.weights.length, 3);
    for (let l = 0; l < net.layerSizes.length - 1; l++) {
      const fromSize = net.layerSizes[l];
      const toSize = net.layerSizes[l + 1];
      assert.equal(net.weights[l].length, toSize);
      for (let to = 0; to < toSize; to++) {
        assert.equal(net.weights[l][to].length, fromSize);
        for (let from = 0; from < fromSize; from++) {
          assert.ok(Number.isFinite(net.weights[l][to][from]));
        }
      }
    }

    // Bias shapes: biases[0] all 0
    assert.equal(net.biases.length, 4);
    assert.deepEqual(net.biases[0], [0, 0, 0, 0]);
    for (let l = 0; l < net.layerSizes.length; l++) {
      assert.equal(net.biases[l].length, net.layerSizes[l]);
      for (const b of net.biases[l]) {
        assert.ok(Number.isFinite(b));
      }
    }

    const stats = net.getStats();
    assert.deepEqual(stats, {
      layers: [4, 6, 6, 3],
      totalNodes: 19,
      totalSynapses: 78,
      activationFn: 'relu',
      pulseCount: 0,
      loss: 0,
    });
  });

  it('rejects invalid layer configurations and options', () => {
    assert.throws(() => new NeuralNetwork([4]));
    assert.throws(() => new NeuralNetwork([]));
    assert.throws(() => new NeuralNetwork([3, 0, 2]));
    assert.throws(() => new NeuralNetwork([3, -2, 2]));
    assert.throws(() => new NeuralNetwork([3, 2.5, 2]));
    assert.throws(() => new NeuralNetwork('not-an-array'));
    assert.throws(() => new NeuralNetwork([2, 2], { activation: 'swish' }));
    assert.throws(() => new NeuralNetwork([2, 2], { learningRate: 0 }));
    assert.throws(() => new NeuralNetwork([2, 2], { learningRate: -0.1 }));
  });
});

describe('3. Deterministic forward-pass propagation math', () => {
  const input = [1, -0.5];

  for (const actName of ['relu', 'sigmoid', 'tanh']) {
    it(`propagates exact preActivations, activations, output, and edgeSignals for ${actName}`, () => {
      const net = buildManualNetwork(actName);
      const actFn = ACTIVATIONS[actName].fn;

      const res = net.forward(input);

      // Layer 1 pre-activations:
      // z1_0 = 0.5 * 1 + (-0.8) * (-0.5) + 0.3 = 0.5 + 0.4 + 0.3 = 1.2
      // z1_1 = (-0.6) * 1 + 2.0 * (-0.5) + (-0.4) = -0.6 - 1.0 - 0.4 = -2.0
      const z1_0 = 1.2;
      const z1_1 = -2.0;
      const a1_0 = actFn(z1_0);
      const a1_1 = actFn(z1_1);

      // Layer 2 pre-activation:
      // z2_0 = 1.5 * a1_0 + (-0.75) * a1_1 + 0.2
      const z2_0 = 1.5 * a1_0 + -0.75 * a1_1 + 0.2;
      const a2_0 = actFn(z2_0);

      assert.deepEqual(res.input, input);
      assert.equal(res.pulseId, 1);

      // preActivations
      assert.equal(res.preActivations.length, 3);
      assert.deepEqual(res.preActivations[0], [1, -0.5]);
      assertClose(res.preActivations[1][0], z1_0);
      assertClose(res.preActivations[1][1], z1_1);
      assertClose(res.preActivations[2][0], z2_0);

      // activations
      assert.equal(res.activations.length, 3);
      assert.deepEqual(res.activations[0], [1, -0.5]);
      assertClose(res.activations[1][0], a1_0);
      assertClose(res.activations[1][1], a1_1);
      assertClose(res.activations[2][0], a2_0);

      // output
      assert.equal(res.output.length, 1);
      assertClose(res.output[0], a2_0);

      // edgeSignals: total synapses = 2*2 + 2*1 = 6
      assert.equal(res.edgeSignals.length, 6);
      const expectedActs = [
        [1, -0.5],
        [a1_0, a1_1],
        [a2_0],
      ];

      for (const edge of res.edgeSignals) {
        const expectedWeight = net.weights[edge.layerIndex][edge.to][edge.from];
        const expectedSrc = expectedActs[edge.layerIndex][edge.from];
        const expectedSignal = expectedSrc * expectedWeight;
        assertClose(edge.weight, expectedWeight);
        assertClose(edge.sourceActivation, expectedSrc);
        assertClose(edge.signal, expectedSignal);
      }

      // Verify exact set of 6 edge signal values
      const actualSignals = res.edgeSignals.map((e) => e.signal).sort((a, b) => a - b);
      const expectedSignals = [
        1 * 0.5,
        -0.5 * -0.8,
        1 * -0.6,
        -0.5 * 2.0,
        a1_0 * 1.5,
        a1_1 * -0.75,
      ].sort((a, b) => a - b);
      for (let i = 0; i < expectedSignals.length; i++) {
        assertClose(actualSignals[i], expectedSignals[i]);
      }
    });
  }

  it('respects countPulse: false and rejects mismatched input dimensions', () => {
    const net = buildManualNetwork('relu');
    const r1 = net.forward([1, -0.5], { countPulse: false });
    assert.equal(r1.pulseId, 0);
    assert.equal(net.getStats().pulseCount, 0);

    const r2 = net.forward([1, -0.5], { countPulse: true });
    assert.equal(r2.pulseId, 1);
    assert.equal(net.getStats().pulseCount, 1);

    assert.throws(() => net.forward([1]));
    assert.throws(() => net.forward([1, 2, 3]));
    assert.throws(() => net.forward([1, Number.NaN]));
  });
});

describe('4. setActivation', () => {
  it('switches activation, updates outputs accurately, and throws on unknown names', () => {
    const net = buildManualNetwork('relu');
    const reluRes = net.forward([1, -0.5]);
    assertClose(reluRes.output[0], 2.0);
    assert.equal(net.getStats().pulseCount, 1);

    // Switch to sigmoid
    net.setActivation('sigmoid');
    assert.equal(net.getStats().activationFn, 'sigmoid');
    // Recomputing cached forward pass on switch should not increment pulseCount
    assert.equal(net.getStats().pulseCount, 1);

    const sigRes = net.forward([1, -0.5]);
    const expectedSigH0 = ACTIVATIONS.sigmoid.fn(1.2);
    const expectedSigH1 = ACTIVATIONS.sigmoid.fn(-2.0);
    const expectedSigOut = ACTIVATIONS.sigmoid.fn(
      1.5 * expectedSigH0 - 0.75 * expectedSigH1 + 0.2
    );
    assertClose(sigRes.output[0], expectedSigOut);
    assert.notEqual(sigRes.output[0], reluRes.output[0]);

    // Switch to tanh
    net.setActivation('tanh');
    assert.equal(net.getStats().activationFn, 'tanh');
    const tanhRes = net.forward([1, -0.5]);
    const expectedTanhH0 = ACTIVATIONS.tanh.fn(1.2);
    const expectedTanhH1 = ACTIVATIONS.tanh.fn(-2.0);
    const expectedTanhOut = ACTIVATIONS.tanh.fn(
      1.5 * expectedTanhH0 - 0.75 * expectedTanhH1 + 0.2
    );
    assertClose(tanhRes.output[0], expectedTanhOut);

    // Reject unknown activation names
    assert.throws(() => net.setActivation('gelu'));
    assert.throws(() => net.setActivation(''));
    assert.throws(() => net.setActivation(null));
    // Activation remains unchanged after failed attempts
    assert.equal(net.getStats().activationFn, 'tanh');
  });
});

describe('5. reconfigure', () => {
  it('updates layerSizes, weights, biases, and getStats() accurately', () => {
    const net = new NeuralNetwork([4, 6, 6, 3], { activation: 'relu', seed: 10 });
    net.forward([0.1, 0.2, 0.3, 0.4]);
    assert.equal(net.getStats().pulseCount, 1);

    net.reconfigure([3, 5, 4, 2], { activation: 'tanh', seed: 99 });

    assert.deepEqual(net.layerSizes, [3, 5, 4, 2]);
    assert.equal(net.weights.length, 3);
    assert.equal(net.weights[0].length, 5);
    assert.equal(net.weights[0][0].length, 3);
    assert.equal(net.weights[1].length, 4);
    assert.equal(net.weights[1][0].length, 5);
    assert.equal(net.weights[2].length, 2);
    assert.equal(net.weights[2][0].length, 4);

    assert.equal(net.biases.length, 4);
    assert.deepEqual(net.biases[0], [0, 0, 0]);
    assert.equal(net.biases[1].length, 5);
    assert.equal(net.biases[2].length, 4);
    assert.equal(net.biases[3].length, 2);

    const stats = net.getStats();
    assert.deepEqual(stats, {
      layers: [3, 5, 4, 2],
      totalNodes: 3 + 5 + 4 + 2,
      totalSynapses: 3 * 5 + 5 * 4 + 4 * 2,
      activationFn: 'tanh',
      pulseCount: 0,
      loss: 0,
    });

    const out = net.forward([0.5, -0.25, 0.75]);
    assert.equal(out.output.length, 2);
    assert.equal(out.edgeSignals.length, 43);

    assert.throws(() => net.reconfigure([5]));
    assert.throws(() => net.reconfigure([3, 0, 2]));
  });
});

describe('6. simulateStep', () => {
  it('in inference mode (train: false), increments pulseCount, preserves weights, and returns valid signals', () => {
    const net = new NeuralNetwork([4, 6, 6, 3], { activation: 'tanh', seed: 77 });
    const weightsBefore = cloneWeights(net.weights);
    const biasesBefore = net.biases.map((b) => [...b]);
    const statsBefore = net.getStats();

    const stepRes = net.simulateStep({ train: false, mode: 'wave' });

    assert.equal(stepRes.trained, false);
    assert.equal(net.getStats().pulseCount, statsBefore.pulseCount + 1);
    assert.equal(stepRes.pulseId, statsBefore.pulseCount + 1);
    assert.deepEqual(net.weights, weightsBefore);
    assert.deepEqual(net.biases, biasesBefore);

    assert.equal(stepRes.input.length, 4);
    assert.equal(stepRes.output.length, 3);
    assert.equal(stepRes.target.length, 3);
    assert.equal(stepRes.edgeSignals.length, statsBefore.totalSynapses);

    for (const v of stepRes.output) {
      assert.ok(Number.isFinite(v));
    }
    for (const e of stepRes.edgeSignals) {
      assert.ok(Number.isFinite(e.signal));
    }
    assert.ok(Number.isFinite(stepRes.loss) && stepRes.loss >= 0);
  });

  it('in training mode (train: true), updates weights, computes exact MSE loss, and stays stable over 25 steps', () => {
    for (const activation of ['relu', 'sigmoid', 'tanh']) {
      const net = new NeuralNetwork([4, 6, 6, 3], {
        activation,
        seed: 2026,
        learningRate: 0.08,
      });
      const initialWeights = cloneWeights(net.weights);

      for (let step = 0; step < 25; step++) {
        const res = net.simulateStep({ train: true, mode: 'wave' });
        assert.equal(res.trained, true);
        assert.equal(res.pulseId, step + 1);
        assert.equal(res.output.length, 3);
        assert.equal(res.target.length, 3);
        assert.equal(res.edgeSignals.length, 78);

        // Verify exact MSE loss
        const expectedMse =
          res.output.reduce((sum, val, i) => sum + (val - res.target[i]) ** 2, 0) /
          res.output.length;
        assert.ok(Number.isFinite(res.loss) && res.loss >= 0);
        assertClose(res.loss, expectedMse, 1e-12);
        assertClose(net.getStats().loss, res.loss, 1e-12);

        // Verify no NaN/Infinity anywhere in activations, outputs, signals, weights, or biases
        for (const layer of res.activations) {
          for (const a of layer) assert.ok(Number.isFinite(a));
        }
        for (const layer of res.preActivations) {
          for (const z of layer) assert.ok(Number.isFinite(z));
        }
        for (const e of res.edgeSignals) {
          assert.ok(Number.isFinite(e.signal));
        }
        for (const layer of net.weights) {
          for (const row of layer) {
            for (const w of row) assert.ok(Number.isFinite(w));
          }
        }
        for (const layer of net.biases) {
          for (const b of layer) assert.ok(Number.isFinite(b));
        }
      }

      // Weights must have updated during training
      assert.notDeepEqual(
        net.weights,
        initialWeights,
        `Expected weights to update after 25 training steps (${activation})`
      );
    }
  });

  it('generateSampleInput returns finite vectors matching input layer size across modes', () => {
    const net = new NeuralNetwork([4, 5, 2], { seed: 12 });
    for (const mode of ['wave', 'spike', 'random']) {
      const sample = net.generateSampleInput(mode, 3);
      assert.equal(sample.length, 4);
      for (const v of sample) {
        assert.ok(Number.isFinite(v));
      }
    }
  });
});

describe('7. getNodeDetails', () => {
  it('returns exact details for Input, Hidden, and Output neurons and validates bounds', () => {
    const net = buildManualNetwork('relu');
    net.forward([1, -0.5]);

    // Input node (layer 0, node 0)
    const inputNode = net.getNodeDetails(0, 0);
    assert.equal(inputNode.layerIndex, 0);
    assert.equal(inputNode.nodeIndex, 0);
    assert.match(inputNode.layerType, /input/i);
    assertClose(inputNode.activation, 1);
    assertClose(inputNode.preActivation, 1);
    assertClose(inputNode.bias, 0);
    assert.equal(inputNode.activationFn, 'relu');
    assert.equal(inputNode.incoming.length, 0);
    assert.equal(inputNode.outgoing.length, 2); // next layer size = 2
    assertClose(inputNode.outgoing[0].weight, 0.5);
    assertClose(inputNode.outgoing[0].contribution, 1 * 0.5);
    assertClose(inputNode.outgoing[1].weight, -0.6);
    assertClose(inputNode.outgoing[1].contribution, 1 * -0.6);

    // Hidden node (layer 1, node 0)
    const hiddenNode = net.getNodeDetails(1, 0);
    assert.equal(hiddenNode.layerIndex, 1);
    assert.equal(hiddenNode.nodeIndex, 0);
    assert.match(hiddenNode.layerType, /hidden/i);
    assertClose(hiddenNode.preActivation, 1.2);
    assertClose(hiddenNode.activation, 1.2);
    assertClose(hiddenNode.bias, 0.3);
    assert.equal(hiddenNode.activationFn, 'relu');
    assert.equal(hiddenNode.incoming.length, 2);
    assert.equal(hiddenNode.outgoing.length, 1);

    // Verify exact incoming contributions = sourceActivation * weight
    assertClose(hiddenNode.incoming[0].sourceActivation, 1);
    assertClose(hiddenNode.incoming[0].weight, 0.5);
    assertClose(hiddenNode.incoming[0].contribution, 1 * 0.5);
    assertClose(hiddenNode.incoming[1].sourceActivation, -0.5);
    assertClose(hiddenNode.incoming[1].weight, -0.8);
    assertClose(hiddenNode.incoming[1].contribution, -0.5 * -0.8);

    // Verify outgoing from hidden node
    assertClose(hiddenNode.outgoing[0].weight, 1.5);
    assertClose(hiddenNode.outgoing[0].contribution, 1.2 * 1.5);

    // Output node (layer 2, node 0)
    const outputNode = net.getNodeDetails(2, 0);
    assert.equal(outputNode.layerIndex, 2);
    assert.equal(outputNode.nodeIndex, 0);
    assert.match(outputNode.layerType, /output/i);
    assertClose(outputNode.preActivation, 2.0);
    assertClose(outputNode.activation, 2.0);
    assertClose(outputNode.bias, 0.2);
    assert.equal(outputNode.incoming.length, 2);
    assert.equal(outputNode.outgoing.length, 0);
    assertClose(outputNode.incoming[0].contribution, 1.2 * 1.5);
    assertClose(outputNode.incoming[1].contribution, 0 * -0.75);

    // Out-of-bounds error handling
    assert.throws(() => net.getNodeDetails(-1, 0));
    assert.throws(() => net.getNodeDetails(3, 0));
    assert.throws(() => net.getNodeDetails(0, -1));
    assert.throws(() => net.getNodeDetails(0, 2));
    assert.throws(() => net.getNodeDetails(2, 1));
    assert.throws(() => net.getNodeDetails(1.5, 0));
    assert.throws(() => net.getNodeDetails(1, 0.5));
  });
});

describe('8. Seeded reproducibility', () => {
  it('createSeededRandom generates deterministic sequences in [0, 1)', () => {
    const rngA = createSeededRandom(1337);
    const rngB = createSeededRandom(1337);
    const rngC = createSeededRandom(1338);

    const seqA = Array.from({ length: 20 }, () => rngA());
    const seqB = Array.from({ length: 20 }, () => rngB());
    const seqC = Array.from({ length: 20 }, () => rngC());

    assert.deepEqual(seqA, seqB);
    assert.notDeepEqual(seqA, seqC);
    for (const v of seqA) {
      assert.ok(v >= 0 && v < 1);
    }
  });

  it('produces identical weights, biases, and forward-pass outputs for the same seed', () => {
    const netA = new NeuralNetwork([4, 6, 6, 3], { activation: 'tanh', seed: 4242 });
    const netB = new NeuralNetwork([4, 6, 6, 3], { activation: 'tanh', seed: 4242 });
    const netC = new NeuralNetwork([4, 6, 6, 3], { activation: 'tanh', seed: 9999 });

    assert.deepEqual(netA.weights, netB.weights);
    assert.deepEqual(netA.biases, netB.biases);
    assert.notDeepEqual(netA.weights, netC.weights);

    const input = [0.25, -0.75, 0.5, -0.1];
    const outA = netA.forward(input);
    const outB = netB.forward(input);

    assert.deepEqual(outA, outB);

    // randomizeWeights with same seed stays reproducible
    netA.randomizeWeights(555);
    netB.randomizeWeights(555);
    assert.deepEqual(netA.weights, netB.weights);
    assert.deepEqual(netA.biases, netB.biases);
    assert.deepEqual(netA.forward(input), netB.forward(input));
  });
});
