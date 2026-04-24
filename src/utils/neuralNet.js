// ─── Activation ──────────────────────────────────────────────────────────────
export const sigmoid = (x) => {
  // Clamp x to avoid overflow/underflow in Math.exp
  if (x > 20) return 0.99999;
  if (x < -20) return 0.00001;
  return 1 / (1 + Math.exp(-x));
};
export const sigmoidDeriv = (x) => {
  const s = sigmoid(x);
  return s * (1 - s);
};

// ─── Network Initialization ───────────────────────────────────────────────────
/**
 * layers: array of neuron counts, e.g. [2, 4, 3, 1]
 * Returns: { weights: [...], biases: [...] }
 *   weights[l] is a (layers[l+1] x layers[l]) matrix
 *   biases[l]  is a (layers[l+1]) vector
 */
export function initNetwork(layers) {
  const weights = [];
  const biases  = [];

  for (let l = 0; l < layers.length - 1; l++) {
    const rows = layers[l + 1];
    const cols = layers[l];

    // Xavier initialization: random in [-1/sqrt(in), 1/sqrt(in)]
    const scale = 1 / Math.sqrt(cols);
    weights.push(
      Array.from({ length: rows }, () =>
        Array.from({ length: cols }, () => (Math.random() * 2 - 1) * scale)
      )
    );
    biases.push(Array.from({ length: rows }, () => 0));
  }

  return { weights, biases, layers };
}

// ─── Forward Pass ─────────────────────────────────────────────────────────────
/**
 * Returns { activations, zs }
 *   activations[0] = input vector
 *   activations[l] = sigmoid output of layer l
 *   zs[l]          = pre-activation of layer l+1
 */
export function forwardPass(network, input) {
  const { weights, biases } = network;
  const activations = [input.slice()];
  const zs          = [];

  for (let l = 0; l < weights.length; l++) {
    const W  = weights[l];
    const b  = biases[l];
    const a  = activations[l];
    const z  = W.map((row, i) => row.reduce((sum, w, j) => sum + w * a[j], 0) + b[i]);
    zs.push(z);
    activations.push(z.map(sigmoid));
  }

  return { activations, zs };
}

// ─── Backpropagation ──────────────────────────────────────────────────────────
/**
 * Returns { dW, db }
 *   dW[l]: gradient of weights for layer l
 *   db[l]: gradient of biases  for layer l
 */
export function backprop(network, activations, zs, target) {
  const { weights } = network;
  const L = weights.length; // number of weight matrices

  const dW = Array(L);
  const db = Array(L);

  // Output layer delta: (output - target) * sigmoid'(z)
  const output = activations[L];
  let delta = output.map((o, i) => (o - target[i]) * sigmoidDeriv(zs[L - 1][i]));

  for (let l = L - 1; l >= 0; l--) {
    const aPrev = activations[l];

    // Gradient: delta (col) · aPrev (row) = outer product
    dW[l] = delta.map((d) => aPrev.map((a) => d * a));
    db[l] = delta.slice();

    if (l > 0) {
      // Propagate delta backward: W^T · delta * sigmoid'(z[l-1])
      const Wl = weights[l];
      delta = Wl[0].map((_, j) =>
        Wl.reduce((sum, row, i) => sum + row[j] * delta[i], 0) * sigmoidDeriv(zs[l - 1][j])
      );
    }
  }

  return { dW, db };
}

// ─── Weight Update ────────────────────────────────────────────────────────────
/**
 * Returns a NEW network object with updated weights & biases (immutable update).
 */
export function updateWeights(network, dW, db, lr) {
  const learningRate = isNaN(lr) ? 0.1 : lr;
  
  const newWeights = network.weights.map((W, l) =>
    W.map((row, i) => row.map((w, j) => {
      const grad = dW[l][i][j];
      const nextW = w - learningRate * grad;
      return isNaN(nextW) ? w : nextW; // Fallback to current weight if update is NaN
    }))
  );
  const newBiases = network.biases.map((b, l) =>
    b.map((bVal, i) => {
      const grad = db[l][i];
      const nextB = bVal - learningRate * grad;
      return isNaN(nextB) ? bVal : nextB;
    })
  );
  return { ...network, weights: newWeights, biases: newBiases };
}

// ─── Error ────────────────────────────────────────────────────────────────────
export function calcMSE(output, target) {
  const n = output.length;
  return output.reduce((sum, o, i) => sum + (o - target[i]) ** 2, 0) / n;
}
