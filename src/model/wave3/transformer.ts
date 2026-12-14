import type { StageClocks } from '../stageRecord';
import type {
  AlgorithmDescriptor,
  AttentionArcPayload,
  HyperparameterValue,
  MatrixHeatmapPayload,
  PredictionTelemetry,
  TokenProbability,
} from '../../telemetry/types';
import {
  CORPUS_CATALOG,
  DEFAULT_CORPUS,
  DEFAULT_CORPUS_ID,
  getCorpusEntry,
  isCorpusId,
  Vocabulary,
  type CorpusId,
} from '../corpus';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';
import {
  SLOT_OPTIMIZER_DEFAULTS,
  SLOT_OPTIMIZER_SPECS,
  SlotOptimizer,
  type SlotLrPolicy,
  type SlotOptimizerKind,
} from '../slotOptimizer';

export interface TransformerEngineConfig {
  readonly seed: number;
  /** Catalog corpus mounted in the CORPUS slot; supplies `corpus` unless that is given. */
  readonly corpusId: CorpusId;
  readonly corpus: string;
  readonly blockSize: number;
  readonly embedDim: number;
  readonly headCount: number;
  readonly ffnDim: number;
  readonly batchSize: number;
  readonly learningRate: number;
  /** Update rule mounted in the OPTIMIZER slot (default Adam). */
  readonly optimizer: SlotOptimizerKind;
  /** Schedule mounted in the LR POLICY slot (default fixed). */
  readonly lrPolicy: SlotLrPolicy;
  readonly activeHead: number;
  readonly temperature: number;
}

export const DEFAULT_TRANSFORMER_CONFIG: TransformerEngineConfig = {
  seed: 3003,
  corpusId: DEFAULT_CORPUS_ID,
  corpus: DEFAULT_CORPUS,
  blockSize: 8,
  embedDim: 12,
  headCount: 2,
  ffnDim: 16,
  batchSize: 8,
  learningRate: 0.025,
  optimizer: 'adam',
  lrPolicy: 'fixed',
  activeHead: 0,
  temperature: 1.0,
};

export interface TransformerSnapshot extends AttentionArcPayload {
  readonly loss: number;
  readonly smoothedLoss: number;
  readonly perplexity: number;
  readonly gradientNorm: number;
  readonly headEntropies: readonly number[];
  readonly prediction: PredictionTelemetry;
  readonly sample: string;
  /** Corpus the model trains on and the window the last step read, shown by the attention arcs. */
  readonly corpus: {
    readonly text: string;
    readonly label: string;
    /** Index just past the probe window within `text`. */
    readonly position: number;
  };
  readonly attentionHeatmap: MatrixHeatmapPayload;
  readonly outputProbs: Float32Array;
  readonly targetIndex: number;
}

export interface TransformerGradients {
  readonly loss: number;
  readonly dTokEmb: Float32Array;
  readonly dPosEmb: Float32Array;
  readonly dLn1Gamma: Float32Array;
  readonly dLn1Beta: Float32Array;
  readonly dWq: Float32Array;
  readonly dWk: Float32Array;
  readonly dWv: Float32Array;
  readonly dWo: Float32Array;
  readonly dLn2Gamma: Float32Array;
  readonly dLn2Beta: Float32Array;
  readonly dWff1: Float32Array;
  readonly dbff1: Float32Array;
  readonly dWff2: Float32Array;
  readonly dbff2: Float32Array;
  readonly dWlm: Float32Array;
  readonly dblm: Float32Array;
}

/** Steps between regenerated text samples, and their length in characters. */
const SAMPLE_EVERY = 10;
const SAMPLE_LENGTH = 54;

export const TRANSFORMER_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'tiny-transformer',
  name: 'Tiny Causal Transformer (Multi-Head Self-Attention)',
  shortName: 'Transformer',
  wave: 3,
  category: 'language',
  description: 'Single-block pre-LN GPT causal self-attention character language model.',
  supportedViews: ['attention-arc', 'matrix-heatmap'],
  hyperparameters: [
    {
      kind: 'select',
      key: 'corpus',
      label: 'Corpus',
      options: CORPUS_CATALOG.map((c) => ({ value: c.id, label: c.label })),
      defaultValue: DEFAULT_CORPUS_ID,
    },
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 0.2,
      step: 0.001,
      defaultValue: DEFAULT_TRANSFORMER_CONFIG.learningRate,
      logScale: true,
    },
    {
      kind: 'number',
      key: 'activeHead',
      label: 'Active attention head',
      min: 0,
      max: DEFAULT_TRANSFORMER_CONFIG.headCount - 1,
      step: 1,
      defaultValue: DEFAULT_TRANSFORMER_CONFIG.activeHead,
    },
    {
      kind: 'number',
      key: 'temperature',
      label: 'Sampling temperature',
      min: 0.2,
      max: 2.0,
      step: 0.05,
      defaultValue: DEFAULT_TRANSFORMER_CONFIG.temperature,
    },
    ...SLOT_OPTIMIZER_SPECS,
  ],
  defaultHyperparams: {
    corpus: DEFAULT_CORPUS_ID,
    ...SLOT_OPTIMIZER_DEFAULTS,
    learningRate: DEFAULT_TRANSFORMER_CONFIG.learningRate,
    activeHead: DEFAULT_TRANSFORMER_CONFIG.activeHead,
    temperature: DEFAULT_TRANSFORMER_CONFIG.temperature,
  },
};

const LN_EPS = 1e-5;
const STEP_RNG_STRIDE = 2654435761;

interface TransformerForwardCache {
  readonly batch: number;
  readonly T: number;
  readonly x0: Float64Array;
  readonly xhat1: Float64Array;
  readonly rstd1: Float64Array;
  readonly n1: Float64Array;
  readonly q: Float64Array;
  readonly k: Float64Array;
  readonly v: Float64Array;
  readonly attn: Float64Array;
  readonly ctx: Float64Array;
  readonly x1: Float64Array;
  readonly xhat2: Float64Array;
  readonly rstd2: Float64Array;
  readonly n2: Float64Array;
  readonly ffAct: Float64Array;
  readonly x2: Float64Array;
  readonly logits: Float64Array;
  readonly probs: Float64Array;
  readonly loss: number;
}

/**
 * Pure TypeScript 1-block pre-LN causal multi-head Transformer with exact
 * analytic backpropagation and Adam optimization.
 */
export class TransformerEngine
  implements AlgorithmEngine<TransformerSnapshot, AlgorithmDescriptor>
{
  readonly #config: TransformerEngineConfig;
  readonly vocab: Vocabulary;
  readonly #encoded: Int32Array;

  readonly tokEmb: Float32Array;
  readonly posEmb: Float32Array;
  readonly ln1Gamma: Float32Array;
  readonly ln1Beta: Float32Array;
  readonly Wq: Float32Array;
  readonly Wk: Float32Array;
  readonly Wv: Float32Array;
  readonly Wo: Float32Array;
  readonly ln2Gamma: Float32Array;
  readonly ln2Beta: Float32Array;
  readonly Wff1: Float32Array;
  readonly bff1: Float32Array;
  readonly Wff2: Float32Array;
  readonly bff2: Float32Array;
  readonly Wlm: Float32Array;
  readonly blm: Float32Array;

  readonly #adamM: Float32Array;
  readonly #adamV: Float32Array;
  readonly #opt: SlotOptimizer;
  /** Corpus requested for the next rebuild; the model keeps its vocabulary until then. */
  #corpusId: CorpusId;
  readonly #corpusLabel: string;
  #sampleText = '';
  #sampleStep = -1;
  #sampleTemperature = Number.NaN;

  #learningRate: number;
  #activeHead: number;
  #temperature: number;
  #step = 0;
  #lastLoss = 0;
  #smoothedLoss = 0;
  #lastGradientNorm = 0;

  constructor(config: Partial<TransformerEngineConfig> = {}) {
    this.#config = {
      ...DEFAULT_TRANSFORMER_CONFIG,
      ...config,
      corpus: config.corpus ?? getCorpusEntry(config.corpusId).text,
    };
    this.#corpusId = this.#config.corpusId;
    this.#corpusLabel = config.corpus === undefined ? getCorpusEntry(this.#config.corpusId).label : 'Custom Corpus';
    this.#opt = new SlotOptimizer(this.#config.optimizer, this.#config.lrPolicy);
    const {
      corpus,
      blockSize,
      embedDim,
      headCount,
      ffnDim,
      batchSize,
      learningRate,
      activeHead,
      temperature,
    } = this.#config;

    if (!Number.isInteger(blockSize) || blockSize < 2) {
      throw new Error('blockSize must be an integer >= 2');
    }
    if (!Number.isInteger(embedDim) || embedDim < 2) {
      throw new Error('embedDim must be an integer >= 2');
    }
    if (!Number.isInteger(headCount) || headCount < 1 || embedDim % headCount !== 0) {
      throw new Error('headCount must be >= 1 and evenly divide embedDim');
    }
    if (!Number.isInteger(ffnDim) || ffnDim < 2) {
      throw new Error('ffnDim must be an integer >= 2');
    }
    if (!Number.isInteger(batchSize) || batchSize < 1) {
      throw new Error('batchSize must be an integer >= 1');
    }
    if (!Number.isFinite(learningRate) || learningRate <= 0) {
      throw new Error('learningRate must be positive and finite');
    }
    if (!Number.isFinite(temperature) || temperature <= 0) {
      throw new Error('temperature must be positive and finite');
    }
    if (corpus.length <= blockSize + 1) {
      throw new Error(`Corpus length (${corpus.length}) must exceed blockSize + 1`);
    }
    if (!Number.isInteger(activeHead) || activeHead < 0 || activeHead >= headCount) {
      throw new Error(`activeHead must be an integer in [0, ${headCount - 1}]`);
    }

    this.vocab = new Vocabulary(corpus);
    this.#encoded = this.vocab.encode(corpus);
    this.#learningRate = learningRate;
    this.#activeHead = activeHead;
    this.#temperature = temperature;

    const V = this.vocab.size;
    const T = blockSize;
    const D = embedDim;
    const M = ffnDim;
    const rng = new Rng(this.#config.seed);

    this.tokEmb = randnArray(V * D, 0.25, rng);
    this.posEmb = randnArray(T * D, 0.1, rng);
    this.ln1Gamma = new Float32Array(D).fill(1);
    this.ln1Beta = new Float32Array(D);
    const qkvScale = 1 / Math.sqrt(D);
    this.Wq = randnArray(D * D, qkvScale, rng);
    this.Wk = randnArray(D * D, qkvScale, rng);
    this.Wv = randnArray(D * D, qkvScale, rng);
    this.Wo = randnArray(D * D, qkvScale, rng);
    this.ln2Gamma = new Float32Array(D).fill(1);
    this.ln2Beta = new Float32Array(D);
    this.Wff1 = randnArray(D * M, 1 / Math.sqrt(D), rng);
    this.bff1 = new Float32Array(M);
    this.Wff2 = randnArray(M * D, 1 / Math.sqrt(M), rng);
    this.bff2 = new Float32Array(D);
    this.Wlm = randnArray(D * V, 0.1 / Math.sqrt(D), rng);
    this.blm = new Float32Array(V);

    const totalParams = this.paramEntries().reduce((sum, [, arr]) => sum + arr.length, 0);
    this.#adamM = new Float32Array(totalParams);
    this.#adamV = new Float32Array(totalParams);

    const probe = this.probeBatch();
    this.#lastLoss = this.evaluateLoss(probe.inputs, probe.targets, 1);
    this.#smoothedLoss = this.#lastLoss;
  }

  /** Tokens in the attention window. */
  get blockSize(): number {
    return this.#config.blockSize;
  }

  get step(): number {
    return this.#step;
  }

  evaluateLoss(inputs: Int32Array, targets: Int32Array, batch: number): number {
    return this.forwardBatch(inputs, targets, batch).loss;
  }

  computeGradients(
    inputs: Int32Array,
    targets: Int32Array,
    batch: number,
  ): TransformerGradients {
    const V = this.vocab.size;
    const T = this.#config.blockSize;
    const D = this.#config.embedDim;
    const H = this.#config.headCount;
    const Dh = D / H;
    const M = this.#config.ffnDim;
    const BT = batch * T;
    const scale = 1 / Math.sqrt(Dh);

    const cache = this.forwardBatch(inputs, targets, batch);

    const dTokEmb = new Float32Array(this.tokEmb.length);
    const dPosEmb = new Float32Array(this.posEmb.length);
    const dLn1Gamma = new Float32Array(D);
    const dLn1Beta = new Float32Array(D);
    const dWq = new Float32Array(D * D);
    const dWk = new Float32Array(D * D);
    const dWv = new Float32Array(D * D);
    const dWo = new Float32Array(D * D);
    const dLn2Gamma = new Float32Array(D);
    const dLn2Beta = new Float32Array(D);
    const dWff1 = new Float32Array(D * M);
    const dbff1 = new Float32Array(M);
    const dWff2 = new Float32Array(M * D);
    const dbff2 = new Float32Array(D);
    const dWlm = new Float32Array(D * V);
    const dblm = new Float32Array(V);

    const dx2 = new Float64Array(BT * D);
    const dffAct = new Float64Array(BT * M);
    const dn2 = new Float64Array(BT * D);
    const dx1 = new Float64Array(BT * D);
    const dCtx = new Float64Array(BT * D);
    const dQ = new Float64Array(BT * D);
    const dK = new Float64Array(BT * D);
    const dV = new Float64Array(BT * D);
    const dn1 = new Float64Array(BT * D);
    const dx0 = new Float64Array(BT * D);

    const invBT = 1 / BT;

    // 1. LM head backward: probs -> Wlm, blm, x2
    for (let bt = 0; bt < BT; bt++) {
      const target = targets[bt];
      const probOff = bt * V;
      const xOff = bt * D;
      for (let v = 0; v < V; v++) {
        const dLogit = (cache.probs[probOff + v] - (v === target ? 1 : 0)) * invBT;
        dblm[v] += dLogit;
        for (let d = 0; d < D; d++) {
          dWlm[d * V + v] += cache.x2[xOff + d] * dLogit;
          dx2[xOff + d] += dLogit * this.Wlm[d * V + v];
        }
      }
    }

    // 2. FFN residual backward: x2 = x1 + ffAct @ Wff2 + bff2
    for (let bt = 0; bt < BT; bt++) {
      const xOff = bt * D;
      const mOff = bt * M;
      for (let d = 0; d < D; d++) {
        const dy = dx2[xOff + d];
        dx1[xOff + d] = dy;
        dbff2[d] += dy;
      }
      for (let m = 0; m < M; m++) {
        let dm = 0;
        const a = cache.ffAct[mOff + m];
        for (let d = 0; d < D; d++) {
          const dy = dx2[xOff + d];
          dWff2[m * D + d] += a * dy;
          dm += dy * this.Wff2[m * D + d];
        }
        dffAct[mOff + m] = dm;
      }
      for (let m = 0; m < M; m++) {
        const a = cache.ffAct[mOff + m];
        const dPre = dffAct[mOff + m] * (1 - a * a);
        dbff1[m] += dPre;
        for (let d = 0; d < D; d++) {
          dWff1[d * M + m] += cache.n2[xOff + d] * dPre;
          dn2[xOff + d] += dPre * this.Wff1[d * M + m];
        }
      }
    }

    // 3. LayerNorm2 backward into dx1 (adds to residual branch dx1)
    layerNormBackward(
      dn2,
      cache.xhat2,
      cache.rstd2,
      this.ln2Gamma,
      dLn2Gamma,
      dLn2Beta,
      dx1,
      BT,
      D,
    );

    // 4. Attention output projection backward: x1 = x0 + ctx @ Wo
    for (let bt = 0; bt < BT; bt++) {
      const xOff = bt * D;
      for (let d = 0; d < D; d++) {
        dx0[xOff + d] = dx1[xOff + d];
      }
      for (let i = 0; i < D; i++) {
        const c = cache.ctx[xOff + i];
        let acc = 0;
        for (let d = 0; d < D; d++) {
          const dy = dx1[xOff + d];
          dWo[i * D + d] += c * dy;
          acc += dy * this.Wo[i * D + d];
        }
        dCtx[xOff + i] = acc;
      }
    }

    // 5. Multi-head causal self-attention backward
    const dAttnRow = new Float64Array(T);
    for (let b = 0; b < batch; b++) {
      for (let h = 0; h < H; h++) {
        const hDimOff = h * Dh;
        const attnHeadOff = (b * H + h) * T * T;
        for (let t = 0; t < T; t++) {
          const qtOff = (b * T + t) * D + hDimOff;
          const rowOff = attnHeadOff + t * T;

          let weightedDot = 0;
          for (let s = 0; s <= t; s++) {
            const ksOff = (b * T + s) * D + hDimOff;
            let dA = 0;
            for (let u = 0; u < Dh; u++) {
              const dc = dCtx[qtOff + u];
              dA += dc * cache.v[ksOff + u];
              dV[ksOff + u] += cache.attn[rowOff + s] * dc;
            }
            dAttnRow[s] = dA;
            weightedDot += cache.attn[rowOff + s] * dA;
          }

          for (let s = 0; s <= t; s++) {
            const ksOff = (b * T + s) * D + hDimOff;
            const dScore = cache.attn[rowOff + s] * (dAttnRow[s] - weightedDot) * scale;
            for (let u = 0; u < Dh; u++) {
              dQ[qtOff + u] += dScore * cache.k[ksOff + u];
              dK[ksOff + u] += dScore * cache.q[qtOff + u];
            }
          }
        }
      }
    }

    // 6. Q, K, V linear projections backward
    for (let bt = 0; bt < BT; bt++) {
      const xOff = bt * D;
      for (let i = 0; i < D; i++) {
        const ni = cache.n1[xOff + i];
        let acc = 0;
        for (let d = 0; d < D; d++) {
          const dq = dQ[xOff + d];
          const dk = dK[xOff + d];
          const dv = dV[xOff + d];
          dWq[i * D + d] += ni * dq;
          dWk[i * D + d] += ni * dk;
          dWv[i * D + d] += ni * dv;
          acc += dq * this.Wq[i * D + d] + dk * this.Wk[i * D + d] + dv * this.Wv[i * D + d];
        }
        dn1[xOff + i] = acc;
      }
    }

    // 7. LayerNorm1 backward into dx0
    layerNormBackward(
      dn1,
      cache.xhat1,
      cache.rstd1,
      this.ln1Gamma,
      dLn1Gamma,
      dLn1Beta,
      dx0,
      BT,
      D,
    );

    // 8. Embeddings backward: x0 = tokEmb[tok] + posEmb[t]
    for (let b = 0; b < batch; b++) {
      for (let t = 0; t < T; t++) {
        const bt = b * T + t;
        const tok = inputs[bt];
        const xOff = bt * D;
        const tokOff = tok * D;
        const posOff = t * D;
        for (let d = 0; d < D; d++) {
          const g = dx0[xOff + d];
          dTokEmb[tokOff + d] += g;
          dPosEmb[posOff + d] += g;
        }
      }
    }

    return {
      loss: cache.loss,
      dTokEmb,
      dPosEmb,
      dLn1Gamma,
      dLn1Beta,
      dWq,
      dWk,
      dWv,
      dWo,
      dLn2Gamma,
      dLn2Beta,
      dWff1,
      dbff1,
      dWff2,
      dbff2,
      dWlm,
      dblm,
    };
  }

  trainStep(): number {
    const stepRng = new Rng((this.#config.seed + this.#step * STEP_RNG_STRIDE) >>> 0);
    const { inputs, targets } = this.sampleBatch(stepRng);
    const grads = this.computeGradients(inputs, targets, this.#config.batchSize);

    const gradArrays: readonly [Float32Array, Float32Array][] = [
      [this.tokEmb, grads.dTokEmb],
      [this.posEmb, grads.dPosEmb],
      [this.ln1Gamma, grads.dLn1Gamma],
      [this.ln1Beta, grads.dLn1Beta],
      [this.Wq, grads.dWq],
      [this.Wk, grads.dWk],
      [this.Wv, grads.dWv],
      [this.Wo, grads.dWo],
      [this.ln2Gamma, grads.dLn2Gamma],
      [this.ln2Beta, grads.dLn2Beta],
      [this.Wff1, grads.dWff1],
      [this.bff1, grads.dbff1],
      [this.Wff2, grads.dWff2],
      [this.bff2, grads.dbff2],
      [this.Wlm, grads.dWlm],
      [this.blm, grads.dblm],
    ];

    this.#step++;
    this.#opt.beginStep(this.#learningRate);

    let normSq = 0;
    let offset = 0;
    for (const [param, grad] of gradArrays) {
      for (let i = 0; i < param.length; i++) {
        const g = grad[i];
        normSq += g * g;
        param[i] -= this.#opt.delta(offset, g, this.#adamM, this.#adamV);
        offset++;
      }
    }

    this.#lastLoss = grads.loss;
    this.#smoothedLoss =
      this.#step === 1 ? grads.loss : 0.9 * this.#smoothedLoss + 0.1 * grads.loss;
    this.#lastGradientNorm = Math.sqrt(normSq);
    return grads.loss;
  }

  snapshot(): TransformerSnapshot {
    const T = this.#config.blockSize;
    const H = this.#config.headCount;
    const V = this.vocab.size;
    const { inputs, targets } = this.probeBatch();
    const cache = this.forwardBatch(inputs, targets, 1);

    const tokens = Array.from({ length: T }, (_, idx) => this.vocab.tokens[inputs[idx]] ?? '?');
    const weights = new Float32Array(cache.attn);

    const headEntropies: number[] = [];
    for (let h = 0; h < H; h++) {
      let entropySum = 0;
      const headOff = h * T * T;
      for (let r = 0; r < T; r++) {
        let rowEntropy = 0;
        for (let c = 0; c <= r; c++) {
          const w = weights[headOff + r * T + c];
          if (w > 1e-9) rowEntropy -= w * Math.log(w);
        }
        entropySum += rowEntropy;
      }
      headEntropies.push(entropySum / T);
    }

    // Last query position softmax with active sampling temperature for next-token telemetry.
    const lastOffset = (T - 1) * V;
    const scaledProbs = tempSoftmax(cache.logits, lastOffset, V, this.#temperature);
    const targetTok = targets[T - 1];
    const ranked: TokenProbability[] = Array.from({ length: V }, (_, idx) => ({
      token: this.vocab.tokens[idx] ?? '?',
      index: idx,
      probability: scaledProbs[idx],
    })).sort((a, b) => b.probability - a.probability);

    const topK = ranked.slice(0, Math.min(5, V));
    const prediction: PredictionTelemetry = {
      context: tokens.join(''),
      target: this.vocab.tokens[targetTok] ?? '?',
      targetProbability: scaledProbs[targetTok] ?? 0,
      topK,
    };

    // The shown window moves every step, so report the batch loss, not this one window's.
    const loss = this.#step === 0 ? cache.loss : this.#lastLoss;

    const activeHeadOffset = this.#activeHead * T * T;
    const attentionHeatmap: MatrixHeatmapPayload = {
      kind: 'matrix-heatmap',
      step: this.#step,
      label: `ATTN HEAD ${this.#activeHead + 1}/${H}`,
      rows: T,
      cols: T,
      values: weights.slice(activeHeadOffset, activeHeadOffset + T * T),
      rowLabels: tokens,
      colLabels: tokens,
    };

    return {
      kind: 'attention-arc',
      step: this.#step,
      tokens,
      headCount: H,
      activeHead: this.#activeHead,
      weights,
      loss,
      smoothedLoss: this.#step === 0 ? cache.loss : this.#smoothedLoss,
      perplexity: Math.exp(Math.min(20, loss)),
      gradientNorm: this.#lastGradientNorm,
      headEntropies,
      prediction,
      sample: this.currentSample(inputs),
      corpus: { text: this.#config.corpus, label: this.#corpusLabel, position: this.probeStart() + T },
      attentionHeatmap,
      outputProbs: Float32Array.from(scaledProbs),
      targetIndex: targetTok,
    };
  }

  topology(): AlgorithmDescriptor {
    return TRANSFORMER_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      corpus: this.#corpusId,
      learningRate: this.#learningRate,
      optimizer: this.#opt.kind,
      lrPolicy: this.#opt.lrPolicy,
      activeHead: this.#activeHead,
      temperature: this.#temperature,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (this.#opt.setHyperparameter(key, value, this.#adamM, this.#adamV)) return;
    if (key === 'corpus') {
      // Structural: the vocabulary and weight shapes change, so this takes effect on the next reset.
      if (!isCorpusId(value)) throw new Error(`Unknown corpus "${String(value)}"`);
      this.#corpusId = value;
      return;
    }
    if (key === 'learningRate') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
        throw new Error('learningRate must be positive and finite');
      }
      this.#learningRate = value;
      return;
    }
    if (key === 'activeHead') {
      if (
        typeof value !== 'number' ||
        !Number.isInteger(value) ||
        value < 0 ||
        value >= this.#config.headCount
      ) {
        throw new Error(`activeHead must be an integer in [0, ${this.#config.headCount - 1}]`);
      }
      this.#activeHead = value;
      return;
    }
    if (key === 'temperature') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
        throw new Error('temperature must be positive and finite');
      }
      this.#temperature = value;
      return;
    }
    throw new Error(`Unknown transformer hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    const out: Record<string, Float32Array> = {
      step: new Float32Array([this.#step]),
      scalars: new Float32Array([this.#lastLoss, this.#smoothedLoss, this.#lastGradientNorm]),
      adamM: this.#adamM.slice(),
      adamV: this.#adamV.slice(),
    };
    for (const [key, arr] of this.paramEntries()) {
      out[key] = arr.slice();
    }
    return out;
  }

  getStageClocks(): StageClocks {
    return this.#opt.clocks;
  }

  setStageClocks(clocks: StageClocks): void {
    this.#opt.setClocks(clocks);
  }

  loadWeights(weights: AlgorithmWeights): void {
    const entries = this.paramEntries();
    const expected: readonly [string, Float32Array | null, number][] = [
      ['step', null, 1],
      ['scalars', null, 3],
      ...entries.map(([k, arr]): [string, Float32Array, number] => [k, arr, arr.length]),
      ['adamM', this.#adamM, this.#adamM.length],
      ['adamV', this.#adamV, this.#adamV.length],
    ];

    if (
      Object.keys(weights).length !== expected.length ||
      expected.some(([key]) => !Object.hasOwn(weights, key))
    ) {
      throw new Error(`Weights must contain exactly: ${expected.map(([k]) => k).join(', ')}`);
    }
    for (const [key, , len] of expected) {
      const arr = weights[key];
      if (!(arr instanceof Float32Array) || arr.length !== len) {
        throw new Error(`Weight "${key}" must be a Float32Array of length ${len}`);
      }
    }

    this.#step = weights.step[0];
    this.#sampleStep = -1;
    this.#opt.syncToStep(this.#step);
    this.#lastLoss = weights.scalars[0];
    this.#smoothedLoss = weights.scalars[1];
    this.#lastGradientNorm = weights.scalars[2];
    for (const [key, dest] of expected) {
      if (dest) dest.set(weights[key]);
    }
  }

  private paramEntries(): readonly [string, Float32Array][] {
    return [
      ['tokEmb', this.tokEmb],
      ['posEmb', this.posEmb],
      ['ln1Gamma', this.ln1Gamma],
      ['ln1Beta', this.ln1Beta],
      ['Wq', this.Wq],
      ['Wk', this.Wk],
      ['Wv', this.Wv],
      ['Wo', this.Wo],
      ['ln2Gamma', this.ln2Gamma],
      ['ln2Beta', this.ln2Beta],
      ['Wff1', this.Wff1],
      ['bff1', this.bff1],
      ['Wff2', this.Wff2],
      ['bff2', this.bff2],
      ['Wlm', this.Wlm],
      ['blm', this.blm],
    ];
  }

  /**
   * Start of the window shown on stage: the first sequence of the batch the
   * last step trained on (the head of the corpus before any training). Derived
   * from the step alone, so it survives checkpoint restores.
   */
  private probeStart(): number {
    if (this.#step === 0) return 0;
    const T = this.#config.blockSize;
    const rng = new Rng((this.#config.seed + (this.#step - 1) * STEP_RNG_STRIDE) >>> 0);
    return rng.int(this.#encoded.length - T);
  }

  private probeBatch(): { inputs: Int32Array; targets: Int32Array } {
    const T = this.#config.blockSize;
    const start = this.probeStart();
    return {
      inputs: this.#encoded.slice(start, start + T),
      targets: this.#encoded.slice(start + 1, start + T + 1),
    };
  }

  private sampleBatch(rng: Rng): { inputs: Int32Array; targets: Int32Array } {
    const B = this.#config.batchSize;
    const T = this.#config.blockSize;
    const maxStart = this.#encoded.length - T - 1;
    const inputs = new Int32Array(B * T);
    const targets = new Int32Array(B * T);
    for (let b = 0; b < B; b++) {
      const start = rng.int(maxStart + 1);
      inputs.set(this.#encoded.subarray(start, start + T), b * T);
      targets.set(this.#encoded.subarray(start + 1, start + T + 1), b * T);
    }
    return { inputs, targets };
  }

  /** Sampling runs many forward passes, so the text is refreshed every few steps, not every snapshot. */
  private currentSample(seedContext: Int32Array): string {
    const stale =
      this.#sampleStep < 0 || this.#step < this.#sampleStep || this.#step - this.#sampleStep >= SAMPLE_EVERY;
    if (stale || this.#sampleTemperature !== this.#temperature) {
      this.#sampleText = this.generateSample(seedContext, SAMPLE_LENGTH);
      this.#sampleStep = this.#step;
      this.#sampleTemperature = this.#temperature;
    }
    return this.#sampleText;
  }

  private generateSample(seedContext: Int32Array, length: number): string {
    const T = this.#config.blockSize;
    const V = this.vocab.size;
    const window = new Int32Array(seedContext);
    const dummyTargets = new Int32Array(T);
    const rng = new Rng((this.#config.seed + this.#step * 101 + 7) >>> 0);
    const generated: number[] = [];

    for (let step = 0; step < length; step++) {
      const cache = this.forwardBatch(window, dummyTargets, 1);
      const probs = tempSoftmax(cache.logits, (T - 1) * V, V, this.#temperature);
      const nextTok = sampleCategorical(probs, rng);
      generated.push(nextTok);
      window.copyWithin(0, 1);
      window[T - 1] = nextTok;
    }

    return this.vocab.decode(generated);
  }

  private forwardBatch(
    inputs: Int32Array,
    targets: Int32Array,
    batch: number,
  ): TransformerForwardCache {
    const V = this.vocab.size;
    const T = this.#config.blockSize;
    const D = this.#config.embedDim;
    const H = this.#config.headCount;
    const Dh = D / H;
    const M = this.#config.ffnDim;
    const BT = batch * T;
    const scale = 1 / Math.sqrt(Dh);

    const x0 = new Float64Array(BT * D);
    const xhat1 = new Float64Array(BT * D);
    const rstd1 = new Float64Array(BT);
    const n1 = new Float64Array(BT * D);
    const q = new Float64Array(BT * D);
    const k = new Float64Array(BT * D);
    const v = new Float64Array(BT * D);
    const attn = new Float64Array(batch * H * T * T);
    const ctx = new Float64Array(BT * D);
    const x1 = new Float64Array(BT * D);
    const xhat2 = new Float64Array(BT * D);
    const rstd2 = new Float64Array(BT);
    const n2 = new Float64Array(BT * D);
    const ffAct = new Float64Array(BT * M);
    const x2 = new Float64Array(BT * D);
    const logits = new Float64Array(BT * V);
    const probs = new Float64Array(BT * V);

    // Embeddings
    for (let b = 0; b < batch; b++) {
      for (let t = 0; t < T; t++) {
        const bt = b * T + t;
        const tokOff = inputs[bt] * D;
        const posOff = t * D;
        const xOff = bt * D;
        for (let d = 0; d < D; d++) {
          x0[xOff + d] = this.tokEmb[tokOff + d] + this.posEmb[posOff + d];
        }
      }
    }

    // LayerNorm 1
    layerNormForward(x0, this.ln1Gamma, this.ln1Beta, xhat1, rstd1, n1, BT, D);

    // Q, K, V projections
    for (let bt = 0; bt < BT; bt++) {
      const off = bt * D;
      for (let d = 0; d < D; d++) {
        let sq = 0;
        let sk = 0;
        let sv = 0;
        for (let i = 0; i < D; i++) {
          const ni = n1[off + i];
          const wOff = i * D + d;
          sq += ni * this.Wq[wOff];
          sk += ni * this.Wk[wOff];
          sv += ni * this.Wv[wOff];
        }
        q[off + d] = sq;
        k[off + d] = sk;
        v[off + d] = sv;
      }
    }

    // Multi-head strictly causal self-attention
    const scores = new Float64Array(T);
    for (let b = 0; b < batch; b++) {
      for (let h = 0; h < H; h++) {
        const hDimOff = h * Dh;
        const attnHeadOff = (b * H + h) * T * T;
        for (let t = 0; t < T; t++) {
          const qtOff = (b * T + t) * D + hDimOff;
          let maxScore = -Infinity;
          for (let s = 0; s <= t; s++) {
            const ksOff = (b * T + s) * D + hDimOff;
            let dot = 0;
            for (let u = 0; u < Dh; u++) dot += q[qtOff + u] * k[ksOff + u];
            const sc = dot * scale;
            scores[s] = sc;
            if (sc > maxScore) maxScore = sc;
          }
          let expSum = 0;
          const rowOff = attnHeadOff + t * T;
          for (let s = 0; s <= t; s++) {
            const e = Math.exp(scores[s] - maxScore);
            attn[rowOff + s] = e;
            expSum += e;
          }
          for (let s = 0; s <= t; s++) {
            attn[rowOff + s] /= expSum;
          }
          for (let u = 0; u < Dh; u++) {
            let acc = 0;
            for (let s = 0; s <= t; s++) {
              acc += attn[rowOff + s] * v[(b * T + s) * D + hDimOff + u];
            }
            ctx[qtOff + u] = acc;
          }
        }
      }
    }

    // Output projection + residual
    for (let bt = 0; bt < BT; bt++) {
      const off = bt * D;
      for (let d = 0; d < D; d++) {
        let sum = x0[off + d];
        for (let i = 0; i < D; i++) sum += ctx[off + i] * this.Wo[i * D + d];
        x1[off + d] = sum;
      }
    }

    // LayerNorm 2 + FFN (tanh) + residual
    layerNormForward(x1, this.ln2Gamma, this.ln2Beta, xhat2, rstd2, n2, BT, D);
    for (let bt = 0; bt < BT; bt++) {
      const xOff = bt * D;
      const mOff = bt * M;
      for (let m = 0; m < M; m++) {
        let pre = this.bff1[m];
        for (let d = 0; d < D; d++) pre += n2[xOff + d] * this.Wff1[d * M + m];
        ffAct[mOff + m] = Math.tanh(pre);
      }
      for (let d = 0; d < D; d++) {
        let out = x1[xOff + d] + this.bff2[d];
        for (let m = 0; m < M; m++) out += ffAct[mOff + m] * this.Wff2[m * D + d];
        x2[xOff + d] = out;
      }
    }

    // LM head + mean cross-entropy
    let ce = 0;
    for (let bt = 0; bt < BT; bt++) {
      const xOff = bt * D;
      const lOff = bt * V;
      let maxLogit = -Infinity;
      for (let vIdx = 0; vIdx < V; vIdx++) {
        let s = this.blm[vIdx];
        for (let d = 0; d < D; d++) s += x2[xOff + d] * this.Wlm[d * V + vIdx];
        logits[lOff + vIdx] = s;
        if (s > maxLogit) maxLogit = s;
      }
      let expSum = 0;
      for (let vIdx = 0; vIdx < V; vIdx++) {
        const e = Math.exp(logits[lOff + vIdx] - maxLogit);
        probs[lOff + vIdx] = e;
        expSum += e;
      }
      for (let vIdx = 0; vIdx < V; vIdx++) {
        probs[lOff + vIdx] /= expSum;
      }
      ce -= Math.log(Math.max(probs[lOff + targets[bt]], 1e-7));
    }

    return {
      batch,
      T,
      x0,
      xhat1,
      rstd1,
      n1,
      q,
      k,
      v,
      attn,
      ctx,
      x1,
      xhat2,
      rstd2,
      n2,
      ffAct,
      x2,
      logits,
      probs,
      loss: ce / BT,
    };
  }
}

function layerNormForward(
  x: Float64Array,
  gamma: Float32Array,
  beta: Float32Array,
  xhat: Float64Array,
  rstd: Float64Array,
  out: Float64Array,
  rows: number,
  dim: number,
): void {
  for (let r = 0; r < rows; r++) {
    const off = r * dim;
    let mean = 0;
    for (let d = 0; d < dim; d++) mean += x[off + d];
    mean /= dim;

    let varAcc = 0;
    for (let d = 0; d < dim; d++) {
      const diff = x[off + d] - mean;
      varAcc += diff * diff;
    }
    const rs = 1 / Math.sqrt(varAcc / dim + LN_EPS);
    rstd[r] = rs;

    for (let d = 0; d < dim; d++) {
      const xh = (x[off + d] - mean) * rs;
      xhat[off + d] = xh;
      out[off + d] = gamma[d] * xh + beta[d];
    }
  }
}

function layerNormBackward(
  dy: Float64Array,
  xhat: Float64Array,
  rstd: Float64Array,
  gamma: Float32Array,
  dGamma: Float32Array,
  dBeta: Float32Array,
  dxAccum: Float64Array,
  rows: number,
  dim: number,
): void {
  const dxhat = new Float64Array(dim);
  for (let r = 0; r < rows; r++) {
    const off = r * dim;
    const rs = rstd[r];
    let sumDxhat = 0;
    let sumDxhatXhat = 0;

    for (let d = 0; d < dim; d++) {
      const gradY = dy[off + d];
      const xh = xhat[off + d];
      dBeta[d] += gradY;
      dGamma[d] += gradY * xh;
      const dxh = gradY * gamma[d];
      dxhat[d] = dxh;
      sumDxhat += dxh;
      sumDxhatXhat += dxh * xh;
    }

    const coeff = rs / dim;
    for (let d = 0; d < dim; d++) {
      dxAccum[off + d] += coeff * (dim * dxhat[d] - sumDxhat - xhat[off + d] * sumDxhatXhat);
    }
  }
}

function tempSoftmax(
  logits: Float64Array,
  offset: number,
  vocabSize: number,
  temperature: number,
): Float32Array {
  const out = new Float32Array(vocabSize);
  let maxVal = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    const val = logits[offset + v] / temperature;
    out[v] = val;
    if (val > maxVal) maxVal = val;
  }
  let sum = 0;
  for (let v = 0; v < vocabSize; v++) {
    const e = Math.exp(out[v] - maxVal);
    out[v] = e;
    sum += e;
  }
  for (let v = 0; v < vocabSize; v++) out[v] /= sum;
  return out;
}

function sampleCategorical(probs: Float32Array, rng: Rng): number {
  const target = rng.next();
  let cdf = 0;
  for (let i = 0; i < probs.length; i++) {
    cdf += probs[i];
    if (target <= cdf) return i;
  }
  return probs.length - 1;
}

function randnArray(len: number, scale: number, rng: Rng): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = rng.gaussian() * scale;
  return out;
}
