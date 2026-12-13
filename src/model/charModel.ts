import { Rng } from './rng';

export type CharActivation = 'tanh' | 'relu' | 'gelu' | 'linear';

/**
 * Hidden-weight initialization scheme.
 * - `scaled`: gain 5/3 over sqrt(fan-in), tuned for tanh (baseline)
 * - `he`: sqrt(2 / fan-in), tuned for ReLU-family units
 * - `tiny`: near-zero weights, so early gradients barely reach the embeddings
 * - `wide`: unit-variance weights, which saturate tanh and blow up pre-activations
 */
export type CharInit = 'scaled' | 'he' | 'tiny' | 'wide';

export const CHAR_INITS: readonly CharInit[] = ['scaled', 'he', 'tiny', 'wide'];

function hiddenInitScale(init: CharInit, fanIn: number): number {
  if (init === 'he') return Math.sqrt(2 / fanIn);
  if (init === 'tiny') return 0.01;
  if (init === 'wide') return 1;
  return 5 / 3 / Math.sqrt(fanIn);
}

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);

/** Hyper-parameters defining the shape of the character MLP. */
export interface CharModelShape {
  /** Vocabulary size (V). */
  readonly vocabSize: number;
  /** Number of previous characters used as context (N). */
  readonly contextSize: number;
  /** Embedding width per character (E). */
  readonly embedDim: number;
  /** Hidden units per hidden layer (H). */
  readonly hiddenSize: number;
  /** Number of hidden layers before softmax (1..3, default 1). */
  readonly hiddenLayers?: number;
}

/** Intermediate values from a forward pass, needed for backprop and telemetry. */
export interface ForwardCache {
  readonly batch: number;
  /** batch x (N*E) concatenated embeddings. */
  readonly x: Float32Array;
  /** Pre-activation logits for each hidden layer (length = hiddenLayers). */
  readonly hiddenPreActs: readonly Float32Array[];
  /** Post-activation outputs for each hidden layer (length = hiddenLayers). */
  readonly hiddenActs: readonly Float32Array[];
  /** batch x H pre-activation logits of the first hidden layer (alias for hiddenPreActs[0]). */
  readonly hPre: Float32Array;
  /** batch x H activations of the final hidden layer (alias for hiddenActs[last]). */
  readonly h: Float32Array;
  /** batch x V raw output logits (h · W_out + b_out). */
  readonly logits: Float32Array;
  /** batch x V softmax probabilities. */
  readonly probs: Float32Array;
}

export interface CharModelGradients {
  readonly dC: Float32Array;
  readonly dW1: Float32Array;
  readonly db1: Float32Array;
  readonly dW2: Float32Array;
  readonly db2: Float32Array;
  /** Complete map of parameter gradients keyed by tensor name (`C`, `W1`, `b1`, ..., `W{k+1}`, `b{k+1}`). */
  readonly byName: Readonly<Record<string, Float32Array>>;
}

/**
 * A Bengio-style character-level MLP language model with 1..3 configurable hidden layers:
 *
 *   x    = concat(C[c_1], ..., C[c_N])         (N*E)
 *   h_1  = act(x · W1 + b1)                    (H)
 *   h_l  = act(h_{l-1} · W_l + b_l)            (H, for l = 2..k)
 *   p    = softmax(h_k · W_{k+1} + b_{k+1})    (V)
 *
 * When `hiddenLayers === 1`, parameter names are `C, W1, b1, W2, b2` (100% backward-compatible).
 */
export class CharModel {
  readonly shape: Required<CharModelShape>;
  activation: CharActivation;
  /** Embedding table, V x E. */
  readonly C: Float32Array;
  /** Hidden layer weight matrices: [0] is (N*E)xH, [1..k-1] are HxH. */
  readonly hiddenWeights: readonly Float32Array[];
  /** Hidden layer bias vectors: each length H. */
  readonly hiddenBiases: readonly Float32Array[];
  /** Output projection weights, H x V. */
  readonly outW: Float32Array;
  /** Output projection bias, V. */
  readonly outB: Float32Array;
  /** First hidden layer weights (`hiddenWeights[0]`). */
  readonly W1: Float32Array;
  /** First hidden layer bias (`hiddenBiases[0]`). */
  readonly b1: Float32Array;
  /** Output weights when 1 hidden layer, or second hidden layer weights when >1. */
  readonly W2: Float32Array;
  /** Output bias when 1 hidden layer, or second hidden layer bias when >1. */
  readonly b2: Float32Array;

  constructor(
    shape: CharModelShape,
    rng: Rng,
    activation: CharActivation = 'tanh',
    init: CharInit = 'scaled',
  ) {
    const k = Math.max(1, Math.min(3, Math.trunc(shape.hiddenLayers ?? 1)));
    this.shape = {
      vocabSize: shape.vocabSize,
      contextSize: shape.contextSize,
      embedDim: shape.embedDim,
      hiddenSize: shape.hiddenSize,
      hiddenLayers: k,
    };
    this.activation = activation;
    const { vocabSize: V, embedDim: E, hiddenSize: H } = this.shape;
    const D = this.inputDim;
    this.C = randn(V * E, 1, rng);

    const hWeights: Float32Array[] = [];
    const hBiases: Float32Array[] = [];
    for (let l = 0; l < k; l++) {
      const fanIn = l === 0 ? D : H;
      hWeights.push(randn(fanIn * H, hiddenInitScale(init, fanIn), rng));
      hBiases.push(randn(H, 0.01, rng));
    }
    this.hiddenWeights = hWeights;
    this.hiddenBiases = hBiases;
    this.outW = randn(H * V, 0.1 / Math.sqrt(H), rng);
    this.outB = new Float32Array(V);

    this.W1 = hWeights[0];
    this.b1 = hBiases[0];
    this.W2 = k === 1 ? this.outW : hWeights[1];
    this.b2 = k === 1 ? this.outB : hBiases[1];
  }

  /** Width of the concatenated embedding vector (N*E). */
  get inputDim(): number {
    return this.shape.contextSize * this.shape.embedDim;
  }

  /** Number of hidden layers before softmax (1..3). */
  get hiddenLayerCount(): number {
    return this.shape.hiddenLayers;
  }

  /** Returns all named parameter tensors in canonical order (`C`, `W1`, `b1`, ..., `W{k+1}`, `b{k+1}`). */
  getNamedParameters(): Record<string, Float32Array> {
    const k = this.shape.hiddenLayers;
    const params: Record<string, Float32Array> = { C: this.C };
    for (let l = 0; l < k; l++) {
      params[`W${l + 1}`] = this.hiddenWeights[l];
      params[`b${l + 1}`] = this.hiddenBiases[l];
    }
    params[`W${k + 1}`] = this.outW;
    params[`b${k + 1}`] = this.outB;
    return params;
  }

  /** Runs the network on `batch` contexts laid out row-major in `contexts` (batch x N). */
  forward(contexts: Int32Array, batch: number): ForwardCache {
    const { vocabSize: V, contextSize: N, embedDim: E, hiddenSize: H, hiddenLayers: k } = this.shape;
    const D = this.inputDim;
    const x = new Float32Array(batch * D);
    for (let b = 0; b < batch; b++) {
      for (let n = 0; n < N; n++) {
        const tok = contexts[b * N + n];
        x.set(this.C.subarray(tok * E, tok * E + E), b * D + n * E);
      }
    }

    const hiddenPreActs: Float32Array[] = [];
    const hiddenActs: Float32Array[] = [];
    let prev = x;
    let prevDim = D;

    for (let l = 0; l < k; l++) {
      const W = this.hiddenWeights[l];
      const bias = this.hiddenBiases[l];
      const pre = new Float32Array(batch * H);
      const act = new Float32Array(batch * H);
      for (let b = 0; b < batch; b++) {
        for (let j = 0; j < H; j++) {
          let s = bias[j];
          for (let i = 0; i < prevDim; i++) s += prev[b * prevDim + i] * W[i * H + j];
          pre[b * H + j] = s;
          act[b * H + j] = activate(s, this.activation);
        }
      }
      hiddenPreActs.push(pre);
      hiddenActs.push(act);
      prev = act;
      prevDim = H;
    }

    const hLast = hiddenActs[k - 1];
    const logits = new Float32Array(batch * V);
    const probs = new Float32Array(batch * V);
    for (let b = 0; b < batch; b++) {
      let max = -Infinity;
      for (let out = 0; out < V; out++) {
        let s = this.outB[out];
        for (let j = 0; j < H; j++) s += hLast[b * H + j] * this.outW[j * V + out];
        logits[b * V + out] = s;
        probs[b * V + out] = s;
        if (s > max) max = s;
      }
      let sum = 0;
      for (let out = 0; out < V; out++) {
        const e = Math.exp(probs[b * V + out] - max);
        probs[b * V + out] = e;
        sum += e;
      }
      for (let out = 0; out < V; out++) probs[b * V + out] /= sum;
    }

    return {
      batch,
      x,
      hiddenPreActs,
      hiddenActs,
      hPre: hiddenPreActs[0],
      h: hLast,
      logits,
      probs,
    };
  }

  /** Mean cross-entropy of `cache.probs` against `targets`. */
  loss(cache: ForwardCache, targets: Int32Array): number {
    const V = this.shape.vocabSize;
    let total = 0;
    for (let b = 0; b < cache.batch; b++) {
      total -= Math.log(Math.max(cache.probs[b * V + targets[b]], 1e-12));
    }
    return total / cache.batch;
  }

  /**
   * Backpropagates mean cross-entropy and applies one SGD update in place.
   * Returns the pre-update loss.
   */
  trainStep(contexts: Int32Array, targets: Int32Array, batch: number, learningRate: number): number {
    const cache = this.forward(contexts, batch);
    const loss = this.loss(cache, targets);
    const grads = this.gradients(cache, contexts, targets);
    const params = this.getNamedParameters();
    for (const [name, param] of Object.entries(params)) {
      sgd(param, grads.byName[name], learningRate);
    }
    return loss;
  }

  /** Analytic gradients of the mean cross-entropy loss across all layers. */
  gradients(cache: ForwardCache, contexts: Int32Array, targets: Int32Array): CharModelGradients {
    const { vocabSize: V, contextSize: N, embedDim: E, hiddenSize: H, hiddenLayers: k } = this.shape;
    const D = this.inputDim;
    const B = cache.batch;
    const { x, hiddenPreActs, hiddenActs, probs } = cache;

    const dlogits = new Float32Array(B * V);
    for (let b = 0; b < B; b++) {
      for (let out = 0; out < V; out++) dlogits[b * V + out] = probs[b * V + out] / B;
      dlogits[b * V + targets[b]] -= 1 / B;
    }

    const byName: Record<string, Float32Array> = {};

    // Output layer gradients (W_{k+1}, b_{k+1})
    const dOutW = new Float32Array(H * V);
    const dOutB = new Float32Array(V);
    let dNextAct = new Float32Array(B * H);
    const hLast = hiddenActs[k - 1];
    for (let b = 0; b < B; b++) {
      for (let out = 0; out < V; out++) dOutB[out] += dlogits[b * V + out];
      for (let j = 0; j < H; j++) {
        const hj = hLast[b * H + j];
        let dh = 0;
        for (let out = 0; out < V; out++) {
          const g = dlogits[b * V + out];
          dOutW[j * V + out] += hj * g;
          dh += g * this.outW[j * V + out];
        }
        dNextAct[b * H + j] = dh;
      }
    }
    byName[`W${k + 1}`] = dOutW;
    byName[`b${k + 1}`] = dOutB;

    // Hidden layers backward (l = k-1 down to 0)
    const dC = new Float32Array(V * E);
    for (let l = k - 1; l >= 0; l--) {
      const pre = hiddenPreActs[l];
      const act = hiddenActs[l];
      const dhpre = new Float32Array(B * H);
      for (let idx = 0; idx < B * H; idx++) {
        dhpre[idx] = dNextAct[idx] * activateDeriv(pre[idx], act[idx], this.activation);
      }

      const prevAct = l === 0 ? x : hiddenActs[l - 1];
      const prevDim = l === 0 ? D : H;
      const W = this.hiddenWeights[l];
      const dW = new Float32Array(prevDim * H);
      const db = new Float32Array(H);
      const dPrev = l === 0 ? null : new Float32Array(B * prevDim);

      for (let b = 0; b < B; b++) {
        for (let j = 0; j < H; j++) db[j] += dhpre[b * H + j];
        for (let i = 0; i < prevDim; i++) {
          const pi = prevAct[b * prevDim + i];
          let dp = 0;
          for (let j = 0; j < H; j++) {
            const g = dhpre[b * H + j];
            dW[i * H + j] += pi * g;
            dp += g * W[i * H + j];
          }
          if (dPrev) {
            dPrev[b * prevDim + i] = dp;
          } else {
            const n = Math.floor(i / E);
            const e = i - n * E;
            dC[contexts[b * N + n] * E + e] += dp;
          }
        }
      }

      byName[`W${l + 1}`] = dW;
      byName[`b${l + 1}`] = db;
      if (dPrev) dNextAct = dPrev;
    }

    byName.C = dC;

    return {
      dC,
      dW1: byName.W1,
      db1: byName.b1,
      dW2: byName.W2,
      db2: byName.b2,
      byName,
    };
  }
}

function randn(length: number, scale: number, rng: Rng): Float32Array {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) out[i] = rng.gaussian() * scale;
  return out;
}

function sgd(param: Float32Array, grad: Float32Array, lr: number): void {
  for (let i = 0; i < param.length; i++) param[i] -= lr * grad[i];
}

function activate(z: number, kind: CharActivation): number {
  if (kind === 'relu') return z > 0 ? z : 0;
  if (kind === 'linear') return z;
  if (kind === 'gelu') {
    const u = SQRT_2_OVER_PI * (z + 0.044715 * z * z * z);
    return 0.5 * z * (1 + Math.tanh(u));
  }
  return Math.tanh(z);
}

function activateDeriv(z: number, h: number, kind: CharActivation): number {
  if (kind === 'relu') return z > 0 ? 1 : 0;
  if (kind === 'linear') return 1;
  if (kind === 'gelu') {
    const z2 = z * z;
    const u = SQRT_2_OVER_PI * (z + 0.044715 * z * z2);
    const t = Math.tanh(u);
    const du = SQRT_2_OVER_PI * (1 + 3 * 0.044715 * z2);
    return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * du;
  }
  return 1 - h * h;
}
