import type {
  LayerTelemetry,
  NetworkTopology,
  TokenProbability,
  TrainingSnapshot,
  WeightTelemetry,
} from '../telemetry/types';
import type { HyperparameterValue } from '../telemetry/types';
import { CharModel } from './charModel';
import { DEFAULT_CORPUS, Vocabulary } from './corpus';
import type { AlgorithmEngine, AlgorithmWeights } from './engine';
import { Rng } from './rng';

export interface TrainerConfig {
  readonly corpus: string;
  readonly contextSize: number;
  readonly embedDim: number;
  readonly hiddenSize: number;
  readonly batchSize: number;
  readonly learningRate: number;
  readonly seed: number;
  /** How many top softmax entries to report. */
  readonly topK: number;
  /** Regenerate the text sample every N steps. */
  readonly sampleEvery: number;
  readonly sampleLength: number;
}

export interface TrainerCheckpointState {
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context?: string;
  readonly target?: string;
  readonly weights: AlgorithmWeights;
}

export const DEFAULT_TRAINER_CONFIG: TrainerConfig = {
  corpus: DEFAULT_CORPUS,
  contextSize: 3,
  embedDim: 6,
  hiddenSize: 24,
  batchSize: 32,
  learningRate: 0.2,
  seed: 1337,
  topK: 8,
  sampleEvery: 25,
  sampleLength: 64,
};

const LOSS_EMA = 0.05;

/**
 * Owns the model, the data pipeline and the optimizer. Each call to `step()`
 * performs exactly one minibatch SGD update; `snapshot()` packages the current
 * state as telemetry. The trainer is time-agnostic: scheduling lives in
 * `TrainingLoop`.
 */
export class Trainer implements AlgorithmEngine<TrainingSnapshot, NetworkTopology> {
  readonly config: TrainerConfig;
  readonly vocab: Vocabulary;
  readonly model: CharModel;
  learningRate: number;

  private readonly data: Int32Array;
  private readonly rng: Rng;
  private readonly sampleRng: Rng;
  private stepCount = 0;
  private lastLoss: number;
  private smoothed: number;
  private sampleText = '';
  /** Probe example (first item of the last batch). */
  private probeContext: Int32Array;
  private probeTarget = 0;
  private probePosition: number;
  private lastTableBefore: Float32Array | null = null;
  private lastTableDelta: Float32Array | null = null;
  /** Token used to left-pad contexts at the start of the corpus. */
  private readonly padToken: number;

  constructor(config: Partial<TrainerConfig> = {}) {
    this.config = { ...DEFAULT_TRAINER_CONFIG, ...config };
    const { corpus, contextSize, seed } = this.config;
    if (corpus.length <= contextSize) {
      throw new Error(`Corpus must be longer than contextSize (${contextSize})`);
    }
    this.vocab = new Vocabulary(corpus);
    this.padToken = Math.max(0, this.vocab.tokens.indexOf(' '));
    this.data = this.vocab.encode(corpus);
    this.rng = new Rng(seed);
    this.sampleRng = new Rng(seed ^ 0x9e3779b9);
    this.learningRate = this.config.learningRate;
    this.model = new CharModel(
      {
        vocabSize: this.vocab.size,
        contextSize,
        embedDim: this.config.embedDim,
        hiddenSize: this.config.hiddenSize,
      },
      this.rng,
    );
    this.probeContext = new Int32Array(contextSize);
    this.fillExample(contextSize, this.probeContext, 0);
    this.probeTarget = this.data[contextSize];
    this.probePosition = contextSize;
    // Uniform-guess baseline so the EMA starts somewhere sensible.
    this.lastLoss = Math.log(this.vocab.size);
    this.smoothed = this.lastLoss;
    this.sampleText = this.generate(this.config.sampleLength);
  }

  get step(): number {
    return this.stepCount;
  }

  get loss(): number {
    return this.lastLoss;
  }

  topology(): NetworkTopology {
    const { contextSize: N, embedDim: E, hiddenSize: H } = this.config;
    const V = this.vocab.size;
    return {
      vocab: this.vocab.tokens,
      layers: [
        { id: 'embed', label: `EMBED ${N}x${E}`, size: N * E, kind: 'input', rows: N, cols: E },
        { id: 'hidden', label: `TANH ${H}`, size: H, kind: 'hidden' },
        { id: 'output', label: `SOFTMAX ${V}`, size: V, kind: 'output' },
      ],
      connections: [
        { id: 'W1', fromLayer: 'embed', toLayer: 'hidden', rows: N * E, cols: H },
        { id: 'W2', fromLayer: 'hidden', toLayer: 'output', rows: H, cols: V },
      ],
      embedding: {
        layerId: 'embed',
        contextSize: N,
        embedDim: E,
        vocabSize: V,
      },
    };
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { learningRate: this.learningRate };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key !== 'learningRate') {
      throw new Error(`Unknown trainer hyperparameter "${key}"`);
    }
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      throw new Error('learningRate must be a positive finite number');
    }
    this.learningRate = value;
  }

  /**
   * Returns copies of the parameter tensors only (`C`, `W1`, `b1`, `W2`, `b2`).
   * Does not include `stepCount` or PRNG state (`rng`/`sampleRng`), which are
   * persisted alongside weights as external checkpoint metadata in `StorageRepository`.
   */
  getWeights(): AlgorithmWeights {
    return {
      C: this.model.C.slice(),
      W1: this.model.W1.slice(),
      b1: this.model.b1.slice(),
      W2: this.model.W2.slice(),
      b2: this.model.b2.slice(),
    };
  }

  /**
   * Atomically hydrates parameter tensors (`C`, `W1`, `b1`, `W2`, `b2`) without
   * mutating `stepCount` or PRNG state.
   */
  loadWeights(weights: AlgorithmWeights): void {
    const destinations: Readonly<Record<string, Float32Array>> = {
      C: this.model.C,
      W1: this.model.W1,
      b1: this.model.b1,
      W2: this.model.W2,
      b2: this.model.b2,
    };

    const expectedKeys = Object.keys(destinations);
    const providedKeys = Object.keys(weights);
    if (
      providedKeys.length !== expectedKeys.length ||
      expectedKeys.some((key) => !Object.hasOwn(weights, key)) ||
      providedKeys.some((key) => !Object.hasOwn(destinations, key))
    ) {
      throw new Error(`Weights must contain exactly: ${expectedKeys.join(', ')}`);
    }

    for (const key of expectedKeys) {
      const source = weights[key];
      const destination = destinations[key];
      if (!(source instanceof Float32Array) || source.length !== destination.length) {
        throw new Error(
          `Weight "${key}" must be a Float32Array of length ${destination.length}`,
        );
      }
    }
    for (const key of expectedKeys) destinations[key].set(weights[key]);
  }

  /** Atomically restores weights, step, loss, learning rate, and optional probe context. */
  restoreCheckpoint(checkpoint: TrainerCheckpointState): void {
    if (!Number.isInteger(checkpoint.step) || checkpoint.step < 0) {
      throw new Error(`checkpoint.step must be a non-negative integer, got ${checkpoint.step}`);
    }
    if (!Number.isFinite(checkpoint.loss)) {
      throw new Error('checkpoint.loss must be finite');
    }
    if (!Number.isFinite(checkpoint.learningRate) || checkpoint.learningRate <= 0) {
      throw new Error('checkpoint.learningRate must be positive and finite');
    }
    this.loadWeights(checkpoint.weights);

    this.stepCount = checkpoint.step;
    this.lastLoss = checkpoint.loss;
    this.smoothed = checkpoint.loss;
    this.learningRate = checkpoint.learningRate;
    this.lastTableBefore = null;
    this.lastTableDelta = null;

    if (
      typeof checkpoint.context === 'string' &&
      checkpoint.context.length === this.config.contextSize
    ) {
      try {
        this.probeContext = this.vocab.encode(checkpoint.context);
        const idx = this.config.corpus.indexOf(checkpoint.context);
        this.probePosition = idx >= 0 ? idx + this.config.contextSize : -1;
      } catch {
        // Keep existing probeContext if external checkpoint context uses unfamiliar tokens.
      }
    }
    this.probeTarget = this.resolveProbeTarget(this.probeContext, checkpoint.target);
    this.sampleText = this.generate(this.config.sampleLength);
  }

  /** Runs one minibatch SGD update and returns its loss. */
  trainStep(): number {
    const { contextSize: N, batchSize: B } = this.config;
    const contexts = new Int32Array(B * N);
    const targets = new Int32Array(B);
    for (let b = 0; b < B; b++) {
      const t = this.rng.int(this.data.length);
      if (b === 0) this.probePosition = t;
      this.fillExample(t, contexts, b * N);
      targets[b] = this.data[t];
    }
    this.probeContext = contexts.slice(0, N);
    this.probeTarget = targets[0];

    const tableBefore = this.model.C.slice();
    const loss = this.model.trainStep(contexts, targets, B, this.learningRate);
    const tableDelta = new Float32Array(tableBefore.length);
    for (let i = 0; i < tableBefore.length; i++) {
      tableDelta[i] = this.model.C[i] - tableBefore[i];
    }
    this.lastTableBefore = tableBefore;
    this.lastTableDelta = tableDelta;
    this.lastLoss = loss;
    this.smoothed = this.stepCount === 0 ? loss : this.smoothed + LOSS_EMA * (loss - this.smoothed);
    this.stepCount++;
    if (this.stepCount % this.config.sampleEvery === 0) {
      this.sampleText = this.generate(this.config.sampleLength);
    }
    return loss;
  }

  /** Packages the current model state as telemetry (allocates copies). */
  snapshot(): TrainingSnapshot {
    const cache = this.model.forward(this.probeContext, 1);
    const V = this.vocab.size;
    const ranked: TokenProbability[] = [];
    for (let k = 0; k < V; k++) {
      ranked.push({ token: this.vocab.tokens[k], index: k, probability: cache.probs[k] });
    }
    ranked.sort((a, b) => b.probability - a.probability);

    const layers: LayerTelemetry[] = [
      { id: 'embed', activations: cache.x },
      { id: 'hidden', activations: cache.h },
      { id: 'output', activations: cache.probs },
    ];
    const weights: WeightTelemetry[] = [weightStats('W1', this.model.W1), weightStats('W2', this.model.W2)];
    const context = this.vocab.decode(this.probeContext);
    const table = this.model.C.slice();
    let tableMaxAbs = 0;
    for (let i = 0; i < table.length; i++) {
      const a = Math.abs(table[i]);
      if (a > tableMaxAbs) tableMaxAbs = a;
    }
    let maxDeltaAbs = 0;
    if (this.lastTableDelta) {
      for (let i = 0; i < this.lastTableDelta.length; i++) {
        const a = Math.abs(this.lastTableDelta[i]);
        if (a > maxDeltaAbs) maxDeltaAbs = a;
      }
    }
    const { snippet, snippetContextStart, snippetContextLength } = this.buildSnippet(context);
    let logitMax = -Infinity;
    for (let k = 0; k < V; k++) {
      if (cache.logits[k] > logitMax) logitMax = cache.logits[k];
    }
    let expSum = 0;
    for (let k = 0; k < V; k++) {
      expSum += Math.exp(cache.logits[k] - logitMax);
    }

    return {
      step: this.stepCount,
      loss: this.lastLoss,
      smoothedLoss: this.smoothed,
      learningRate: this.learningRate,
      batchSize: this.config.batchSize,
      layers,
      weights,
      prediction: {
        context,
        target: this.vocab.tokens[this.probeTarget],
        targetProbability: cache.probs[this.probeTarget],
        topK: ranked.slice(0, this.config.topK),
      },
      sample: this.sampleText,
      embedding: {
        contextIndices: Array.from(this.probeContext),
        table,
        maxAbs: tableMaxAbs,
        ...(this.lastTableBefore && this.lastTableDelta
          ? {
              tableBefore: this.lastTableBefore.slice(),
              tableDelta: this.lastTableDelta.slice(),
              maxDeltaAbs,
            }
          : {}),
        snippet,
        snippetContextStart,
        snippetContextLength,
      },
      layerMath: {
        hiddenPreAct: cache.hPre,
        hiddenBias: this.model.b1.slice(),
        logits: cache.logits,
        outputBias: this.model.b2.slice(),
        logitMax,
        expSum,
        targetIndex: this.probeTarget,
      },
    };
  }

  private buildSnippet(context: string): {
    snippet: string;
    snippetContextStart: number;
    snippetContextLength: number;
  } {
    if (this.probePosition < 0) {
      return {
        snippet: context,
        snippetContextStart: 0,
        snippetContextLength: context.length,
      };
    }
    const beforeLen = 7;
    const afterLen = 7;
    const { corpus, contextSize } = this.config;
    const ctxStart = Math.max(0, this.probePosition - contextSize);
    const ctxEnd = this.probePosition;
    const beforeStart = Math.max(0, ctxStart - beforeLen);
    const afterEnd = Math.min(corpus.length, ctxEnd + afterLen);
    const prefix = beforeStart > 0 ? '...' : '';
    const suffix = afterEnd < corpus.length ? '...' : '';
    const before = corpus.slice(beforeStart, ctxStart);
    const after = corpus.slice(ctxEnd, afterEnd);
    return {
      snippet: `${prefix}${before}${context}${after}${suffix}`,
      snippetContextStart: prefix.length + before.length,
      snippetContextLength: context.length,
    };
  }

  /** Autoregressively samples `length` characters from the model. */
  generate(length: number): string {
    const N = this.config.contextSize;
    const ctx = new Int32Array(N);
    this.fillExample(0, ctx, 0);
    const out: number[] = [];
    for (let i = 0; i < length; i++) {
      const { probs } = this.model.forward(ctx, 1);
      let r = this.sampleRng.next();
      let next = probs.length - 1;
      for (let k = 0; k < probs.length; k++) {
        r -= probs[k];
        if (r <= 0) {
          next = k;
          break;
        }
      }
      out.push(next);
      ctx.copyWithin(0, 1);
      ctx[N - 1] = next;
    }
    return this.vocab.decode(out);
  }

  /** Resolves a consistent target token index for a restored `probeContext`. */
  private resolveProbeTarget(context: Int32Array, explicitTarget?: string): number {
    if (typeof explicitTarget === 'string' && explicitTarget.length === 1) {
      try {
        return this.vocab.encode(explicitTarget)[0];
      } catch {
        // Fall through to corpus/model lookup if explicit target isn't in vocabulary.
      }
    }

    const N = this.config.contextSize;
    const candidate = new Int32Array(N);
    for (let t = 0; t < this.data.length; t++) {
      this.fillExample(t, candidate, 0);
      if (arraysEqual(candidate, context)) {
        return this.data[t];
      }
    }

    const { probs } = this.model.forward(context, 1);
    let bestIdx = 0;
    for (let k = 1; k < probs.length; k++) {
      if (probs[k] > probs[bestIdx]) bestIdx = k;
    }
    return bestIdx;
  }

  /** Writes the N tokens preceding position `t` (space-padded) into `dst` at `offset`. */
  private fillExample(t: number, dst: Int32Array, offset: number): void {
    const N = this.config.contextSize;
    for (let n = 0; n < N; n++) {
      const src = t - N + n;
      dst[offset + n] = src >= 0 ? this.data[src] : this.padToken;
    }
  }
}

function arraysEqual(a: Int32Array, b: Int32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function weightStats(id: string, w: Float32Array): WeightTelemetry {
  let sum = 0;
  let max = 0;
  for (let i = 0; i < w.length; i++) {
    const a = Math.abs(w[i]);
    sum += a;
    if (a > max) max = a;
  }
  return { id, values: w.slice(), meanAbs: sum / w.length, maxAbs: max };
}
