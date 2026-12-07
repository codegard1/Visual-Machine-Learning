import { Rng } from './rng';

export type CharActivation = 'tanh' | 'relu' | 'gelu' | 'linear';

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);

/** Hyper-parameters defining the shape of the character MLP. */
export interface CharModelShape {
  /** Vocabulary size (V). */
  readonly vocabSize: number;
  /** Number of previous characters used as context (N). */
  readonly contextSize: number;
  /** Embedding width per character (E). */
  readonly embedDim: number;
  /** Hidden tanh units (H). */
  readonly hiddenSize: number;
}

/** Intermediate values from a forward pass, needed for backprop and telemetry. */
export interface ForwardCache {
  readonly batch: number;
  /** batch x (N*E) concatenated embeddings. */
  readonly x: Float32Array;
  /** batch x H pre-activation hidden logits (x·W1 + b1). */
  readonly hPre: Float32Array;
  /** batch x H tanh activations. */
  readonly h: Float32Array;
  /** batch x V raw output logits (h·W2 + b2). */
  readonly logits: Float32Array;
  /** batch x V softmax probabilities. */
  readonly probs: Float32Array;
}

/**
 * A Bengio-style character-level MLP language model:
 *
 *   x  = concat(C[c_1], ..., C[c_N])        (N*E)
 *   h  = tanh(x · W1 + b1)                  (H)
 *   p  = softmax(h · W2 + b2)               (V)
 *
 * Pure TypeScript with Float32Arrays and hand-written backprop, so every
 * intermediate value is inspectable for telemetry.
 *
 * EXTENSION POINT (Antigravity): replace with a transformer block or a
 * WebGPU-backed implementation; only `Trainer` depends on this class.
 */
export class CharModel {
  readonly shape: CharModelShape;
  activation: CharActivation;
  /** Embedding table, V x E. */
  readonly C: Float32Array;
  /** Input->hidden weights, (N*E) x H. */
  readonly W1: Float32Array;
  readonly b1: Float32Array;
  /** Hidden->output weights, H x V. */
  readonly W2: Float32Array;
  readonly b2: Float32Array;

  constructor(shape: CharModelShape, rng: Rng, activation: CharActivation = 'tanh') {
    this.shape = shape;
    this.activation = activation;
    const { vocabSize: V, embedDim: E, hiddenSize: H } = shape;
    const D = this.inputDim;
    this.C = randn(V * E, 1, rng);
    // Kaiming-style init for tanh, small output layer so initial loss ≈ ln(V).
    this.W1 = randn(D * H, 5 / 3 / Math.sqrt(D), rng);
    this.b1 = randn(H, 0.01, rng);
    this.W2 = randn(H * V, 0.1 / Math.sqrt(H), rng);
    this.b2 = new Float32Array(V);
  }

  /** Width of the concatenated embedding vector (N*E). */
  get inputDim(): number {
    return this.shape.contextSize * this.shape.embedDim;
  }

  /** Runs the network on `batch` contexts laid out row-major in `contexts` (batch x N). */
  forward(contexts: Int32Array, batch: number): ForwardCache {
    const { vocabSize: V, contextSize: N, embedDim: E, hiddenSize: H } = this.shape;
    const D = this.inputDim;
    const x = new Float32Array(batch * D);
    for (let b = 0; b < batch; b++) {
      for (let n = 0; n < N; n++) {
        const tok = contexts[b * N + n];
        x.set(this.C.subarray(tok * E, tok * E + E), b * D + n * E);
      }
    }
    const hPre = new Float32Array(batch * H);
    const h = new Float32Array(batch * H);
    for (let b = 0; b < batch; b++) {
      for (let j = 0; j < H; j++) {
        let s = this.b1[j];
        for (let i = 0; i < D; i++) s += x[b * D + i] * this.W1[i * H + j];
        hPre[b * H + j] = s;
        h[b * H + j] = activate(s, this.activation);
      }
    }
    const logits = new Float32Array(batch * V);
    const probs = new Float32Array(batch * V);
    for (let b = 0; b < batch; b++) {
      let max = -Infinity;
      for (let k = 0; k < V; k++) {
        let s = this.b2[k];
        for (let j = 0; j < H; j++) s += h[b * H + j] * this.W2[j * V + k];
        logits[b * V + k] = s;
        probs[b * V + k] = s;
        if (s > max) max = s;
      }
      let sum = 0;
      for (let k = 0; k < V; k++) {
        const e = Math.exp(probs[b * V + k] - max);
        probs[b * V + k] = e;
        sum += e;
      }
      for (let k = 0; k < V; k++) probs[b * V + k] /= sum;
    }
    return { batch, x, hPre, h, logits, probs };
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
    sgd(this.C, grads.dC, learningRate);
    sgd(this.W1, grads.dW1, learningRate);
    sgd(this.b1, grads.db1, learningRate);
    sgd(this.W2, grads.dW2, learningRate);
    sgd(this.b2, grads.db2, learningRate);
    return loss;
  }

  /** Analytic gradients of the mean cross-entropy loss. Exposed for gradient checks. */
  gradients(cache: ForwardCache, contexts: Int32Array, targets: Int32Array) {
    const { vocabSize: V, contextSize: N, embedDim: E, hiddenSize: H } = this.shape;
    const D = this.inputDim;
    const B = cache.batch;
    const { x, hPre, h, probs } = cache;

    const dlogits = new Float32Array(B * V);
    for (let b = 0; b < B; b++) {
      for (let k = 0; k < V; k++) dlogits[b * V + k] = probs[b * V + k] / B;
      dlogits[b * V + targets[b]] -= 1 / B;
    }

    const dW2 = new Float32Array(H * V);
    const db2 = new Float32Array(V);
    const dhpre = new Float32Array(B * H);
    for (let b = 0; b < B; b++) {
      for (let k = 0; k < V; k++) db2[k] += dlogits[b * V + k];
      for (let j = 0; j < H; j++) {
        const hj = h[b * H + j];
        let dh = 0;
        for (let k = 0; k < V; k++) {
          const g = dlogits[b * V + k];
          dW2[j * V + k] += hj * g;
          dh += g * this.W2[j * V + k];
        }
        dhpre[b * H + j] = dh * activateDeriv(hPre[b * H + j], hj, this.activation);
      }
    }

    const dW1 = new Float32Array(D * H);
    const db1 = new Float32Array(H);
    const dC = new Float32Array(V * E);
    for (let b = 0; b < B; b++) {
      for (let j = 0; j < H; j++) db1[j] += dhpre[b * H + j];
      for (let i = 0; i < D; i++) {
        const xi = x[b * D + i];
        let dx = 0;
        for (let j = 0; j < H; j++) {
          const g = dhpre[b * H + j];
          dW1[i * H + j] += xi * g;
          dx += g * this.W1[i * H + j];
        }
        const n = Math.floor(i / E);
        const e = i - n * E;
        dC[contexts[b * N + n] * E + e] += dx;
      }
    }

    return { dC, dW1, db1, dW2, db2 };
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
