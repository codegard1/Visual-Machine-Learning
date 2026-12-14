import type { StageClocks } from './stageRecord';
import type {
  LayerTelemetry,
  NetworkTopology,
  TokenProbability,
  TrainingSnapshot,
  WeightTelemetry,
} from '../telemetry/types';
import type { HyperparameterValue } from '../telemetry/types';
import { CharModel, CHAR_INITS, type CharActivation, type CharInit } from './charModel';
import {
  DEFAULT_CORPUS,
  DEFAULT_CORPUS_ID,
  getCorpusEntry,
  isCorpusId,
  Vocabulary,
  type CorpusId,
} from './corpus';
import type { AlgorithmEngine, AlgorithmWeights } from './engine';
import { Rng } from './rng';

export type TrainerOptimizerKind = 'sgd' | 'momentum' | 'rmsprop' | 'adam';
export type TrainerLrPolicy = 'fixed' | 'bandit' | 'warmup' | 'cosine' | 'step';

export const TRAINER_LR_POLICIES: readonly TrainerLrPolicy[] = ['fixed', 'bandit', 'warmup', 'cosine', 'step'];

/** Steps over which `warmup` ramps from 10% to the full learning rate. */
export const LR_WARMUP_STEPS = 40;
/** Steps over which `cosine` anneals from the full learning rate to its floor. */
export const LR_COSINE_STEPS = 300;
/** `step` halves the learning rate every this many steps. */
export const LR_STEP_EVERY = 100;
const LR_SCHEDULE_FLOOR = 0.1;

/**
 * Learning-rate multiplier of a deterministic schedule, `policySteps` steps
 * after the policy was mounted (so a mid-run swap starts the schedule there).
 */
export function lrScheduleMultiplier(policy: TrainerLrPolicy, policySteps: number): number {
  const t = Math.max(0, policySteps);
  if (policy === 'warmup') {
    return t >= LR_WARMUP_STEPS ? 1 : LR_SCHEDULE_FLOOR + (1 - LR_SCHEDULE_FLOOR) * (t / LR_WARMUP_STEPS);
  }
  if (policy === 'cosine') {
    const progress = Math.min(1, t / LR_COSINE_STEPS);
    return LR_SCHEDULE_FLOOR + (1 - LR_SCHEDULE_FLOOR) * 0.5 * (1 + Math.cos(Math.PI * progress));
  }
  if (policy === 'step') {
    return Math.max(LR_SCHEDULE_FLOOR, Math.pow(0.5, Math.floor(t / LR_STEP_EVERY)));
  }
  return 1;
}

export interface TrainerConfig {
  readonly corpusId: CorpusId;
  readonly corpus: string;
  readonly contextSize: number;
  readonly embedDim: number;
  readonly hiddenSize: number;
  /** Number of hidden layers before softmax (1..3, default 1). */
  readonly hiddenLayers: number;
  readonly batchSize: number;
  readonly learningRate: number;
  readonly optimizer: TrainerOptimizerKind;
  readonly activation: CharActivation;
  readonly lrPolicy: TrainerLrPolicy;
  /** Hidden-weight initialization scheme (default `scaled`). */
  readonly init: CharInit;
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
  corpusId: DEFAULT_CORPUS_ID,
  corpus: DEFAULT_CORPUS,
  contextSize: 3,
  embedDim: 6,
  hiddenSize: 24,
  hiddenLayers: 1,
  batchSize: 32,
  learningRate: 0.2,
  optimizer: 'sgd',
  activation: 'tanh',
  lrPolicy: 'fixed',
  init: 'scaled',
  seed: 1337,
  topK: 8,
  sampleEvery: 25,
  sampleLength: 64,
};

const LOSS_EMA = 0.05;
const BANDIT_LR_MULTIPLIERS = [0.25, 0.6, 1.0, 2.0] as const;

interface OptimizerTensorBuffers {
  readonly vel: Float32Array;
  readonly sq: Float32Array;
  readonly m: Float32Array;
  readonly v: Float32Array;
}

/**
 * Owns the model, the data pipeline and the optimizer. Each call to `trainStep()`
 * performs one minibatch update; `snapshot()` packages the current state as
 * telemetry. The trainer is time-agnostic: scheduling lives in `SimulationLoop`.
 */
export class Trainer implements AlgorithmEngine<TrainingSnapshot, NetworkTopology> {
  readonly config: TrainerConfig;
  vocab!: Vocabulary;
  model!: CharModel;
  corpusId: CorpusId;
  learningRate: number;
  optimizer: TrainerOptimizerKind;
  activation: CharActivation;
  lrPolicy: TrainerLrPolicy;
  init: CharInit;
  hiddenLayers: number;

  private activeCorpus: string;
  private corpusLabel: string;
  private data!: Int32Array;
  private rng!: Rng;
  private sampleRng!: Rng;
  private stepCount = 0;
  /** Steps trained since the current LR policy was mounted. */
  private policySteps = 0;
  private optStep = 0;
  private lastLoss = 0;
  private smoothed = 0;
  private lastEffectiveLr: number;
  private sampleText = '';
  /** Probe example (first item of the last batch, advancing smoothly along the corpus). */
  private probeContext!: Int32Array;
  private probeTarget = 0;
  private probePosition = 0;
  private streamCursor = 0;
  private lastTableBefore: Float32Array | null = null;
  private lastTableDelta: Float32Array | null = null;
  /** Token used to left-pad contexts at the start of the corpus. */
  private padToken = 0;

  private optBuffers!: Record<string, OptimizerTensorBuffers>;
  private readonly banditPulls = new Int32Array(BANDIT_LR_MULTIPLIERS.length);
  private readonly banditRewardSum = new Float64Array(BANDIT_LR_MULTIPLIERS.length);
  private banditTotalPulls = 0;
  private lastBanditArm = 2;

  constructor(config: Partial<TrainerConfig> = {}) {
    const corpusId = config.corpusId ?? DEFAULT_CORPUS_ID;
    const catalogEntry = getCorpusEntry(corpusId);
    const corpus = config.corpus ?? catalogEntry.text;
    this.config = { ...DEFAULT_TRAINER_CONFIG, ...config, corpusId, corpus };
    this.corpusId = corpusId;
    this.activeCorpus = corpus;
    this.corpusLabel = config.corpus ? 'Custom Corpus' : catalogEntry.label;
    this.learningRate = this.config.learningRate;
    this.lastEffectiveLr = this.learningRate;
    this.optimizer = this.config.optimizer;
    this.activation = this.config.activation;
    this.lrPolicy = this.config.lrPolicy;
    this.init = CHAR_INITS.includes(this.config.init) ? this.config.init : 'scaled';
    this.hiddenLayers = Math.max(1, Math.min(3, Math.trunc(this.config.hiddenLayers ?? 1)));
    this.initCorpusAndModel(corpus);
  }

  private initCorpusAndModel(corpus: string): void {
    const { contextSize, seed } = this.config;
    if (corpus.length <= contextSize) {
      throw new Error(`Corpus must be longer than contextSize (${contextSize})`);
    }
    this.activeCorpus = corpus;
    this.vocab = new Vocabulary(corpus);
    this.padToken = Math.max(0, this.vocab.tokens.indexOf(' '));
    this.data = this.vocab.encode(corpus);
    this.rng = new Rng(seed);
    this.sampleRng = new Rng(seed ^ 0x9e3779b9);
    this.stepCount = 0;
    this.policySteps = 0;
    this.optStep = 0;
    this.lastTableBefore = null;
    this.lastTableDelta = null;
    this.resetBanditState();
    this.model = new CharModel(
      {
        vocabSize: this.vocab.size,
        contextSize,
        embedDim: this.config.embedDim,
        hiddenSize: this.config.hiddenSize,
        hiddenLayers: this.hiddenLayers,
      },
      this.rng,
      this.activation,
      this.init,
    );
    const optBuffers: Record<string, OptimizerTensorBuffers> = {};
    for (const [name, tensor] of Object.entries(this.model.getNamedParameters())) {
      optBuffers[name] = allocBuffers(tensor.length);
    }
    this.optBuffers = optBuffers;
    this.probeContext = new Int32Array(contextSize);
    this.fillExample(contextSize, this.probeContext, 0);
    this.probeTarget = this.data[contextSize];
    this.probePosition = contextSize;
    this.streamCursor =
      contextSize + 1 < this.data.length ? contextSize + 1 : contextSize;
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
    const k = this.hiddenLayers;
    const actLabel = this.activation.toUpperCase();

    const layers: NetworkTopology['layers'][number][] = [
      { id: 'embed', label: `EMBED ${N}x${E}`, size: N * E, kind: 'input', rows: N, cols: E },
    ];
    const connections: NetworkTopology['connections'][number][] = [];

    for (let l = 0; l < k; l++) {
      const id = k === 1 ? 'hidden' : `hidden-${l + 1}`;
      const label = k === 1 ? `${actLabel} ${H}` : `${actLabel} L${l + 1} · ${H}`;
      layers.push({ id, label, size: H, kind: 'hidden' });
      const fromLayer = l === 0 ? 'embed' : `hidden-${l}`;
      const rows = l === 0 ? N * E : H;
      connections.push({ id: `W${l + 1}`, fromLayer, toLayer: id, rows, cols: H });
    }

    layers.push({ id: 'output', label: `SOFTMAX ${V}`, size: V, kind: 'output' });
    connections.push({
      id: `W${k + 1}`,
      fromLayer: k === 1 ? 'hidden' : `hidden-${k}`,
      toLayer: 'output',
      rows: H,
      cols: V,
    });

    return {
      vocab: this.vocab.tokens,
      layers,
      connections,
      embedding: {
        layerId: 'embed',
        contextSize: N,
        embedDim: E,
        vocabSize: V,
      },
    };
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      corpus: this.corpusId,
      hiddenLayers: this.hiddenLayers,
      learningRate: this.learningRate,
      optimizer: this.optimizer,
      activation: this.activation,
      lrPolicy: this.lrPolicy,
      init: this.init,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'corpus') {
      if (!isCorpusId(value)) {
        throw new Error(`Invalid trainer corpus "${String(value)}"`);
      }
      if (value !== this.corpusId) {
        const entry = getCorpusEntry(value);
        this.corpusId = entry.id;
        this.corpusLabel = entry.label;
        this.initCorpusAndModel(entry.text);
      }
      return;
    }
    if (key === 'learningRate') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
        throw new Error('learningRate must be a positive finite number');
      }
      this.learningRate = value;
      this.lastEffectiveLr = value;
      return;
    }
    if (key === 'optimizer') {
      if (value !== 'sgd' && value !== 'momentum' && value !== 'rmsprop' && value !== 'adam') {
        throw new Error(`Invalid trainer optimizer "${String(value)}"`);
      }
      if (value !== this.optimizer) {
        this.optimizer = value;
        this.resetOptimizerBuffers();
      }
      return;
    }
    if (key === 'activation') {
      if (value !== 'tanh' && value !== 'relu' && value !== 'gelu' && value !== 'linear') {
        throw new Error(`Invalid trainer activation "${String(value)}"`);
      }
      if (value !== this.activation) {
        this.activation = value;
        this.model.activation = value;
        const cache = this.model.forward(this.probeContext, 1);
        const nextLoss = this.model.loss(cache, new Int32Array([this.probeTarget]));
        this.lastLoss = nextLoss;
        this.smoothed = nextLoss;
        this.sampleText = this.generate(this.config.sampleLength);
      }
      return;
    }
    if (key === 'hiddenLayers') {
      const parsed = typeof value === 'string' ? Number(value) : value;
      if (typeof parsed !== 'number' || !Number.isInteger(parsed) || parsed < 1 || parsed > 3) {
        throw new Error(`Invalid trainer hiddenLayers "${String(value)}" (must be 1..3)`);
      }
      if (parsed !== this.hiddenLayers) {
        this.hiddenLayers = parsed;
        this.initCorpusAndModel(this.activeCorpus);
      }
      return;
    }
    if (key === 'lrPolicy') {
      if (!TRAINER_LR_POLICIES.includes(value as TrainerLrPolicy)) {
        throw new Error(`Invalid trainer lrPolicy "${String(value)}"`);
      }
      if (value !== this.lrPolicy) {
        this.lrPolicy = value as TrainerLrPolicy;
        this.policySteps = 0;
        this.resetBanditState();
      }
      return;
    }
    if (key === 'init') {
      if (!CHAR_INITS.includes(value as CharInit)) {
        throw new Error(`Invalid trainer init "${String(value)}"`);
      }
      if (value !== this.init) {
        this.init = value as CharInit;
        this.initCorpusAndModel(this.activeCorpus);
      }
      return;
    }
    throw new Error(`Unknown trainer hyperparameter "${key}"`);
  }

  /**
   * Returns copies of the parameter tensors only (`C`, `W1`, `b1`, `W2`, `b2`).
   * Does not include `stepCount` or PRNG state (`rng`/`sampleRng`), which are
   * persisted alongside weights as external checkpoint metadata in `StorageRepository`.
   */
  getWeights(): AlgorithmWeights {
    const out: Record<string, Float32Array> = {};
    for (const [name, tensor] of Object.entries(this.model.getNamedParameters())) {
      out[name] = tensor.slice();
    }
    return out;
  }

  /**
   * Atomically hydrates parameter tensors (`C`, `W1`, `b1`, ..., `W{k+1}`, `b{k+1}`) without
   * mutating `stepCount` or PRNG state.
   */
  loadWeights(weights: AlgorithmWeights): void {
    const destinations = this.model.getNamedParameters();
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

  /**
   * Serializes internal step & optimizer moment buffers so multi-trainer bridges
   * (e.g. `BaselineOptimizerBridge`) can resume deterministically from checkpoints.
   */
  getOptimizerState(): Record<string, Float32Array> {
    const out: Record<string, Float32Array> = {
      optMeta: new Float32Array([this.stepCount, this.optStep, this.lastLoss, this.smoothed]),
    };
    const paramNames = Object.keys(this.optBuffers);
    if (this.optimizer === 'momentum') {
      for (const p of paramNames) out[`vel.${p}`] = this.optBuffers[p].vel.slice();
    } else if (this.optimizer === 'rmsprop') {
      for (const p of paramNames) out[`sq.${p}`] = this.optBuffers[p].sq.slice();
    } else if (this.optimizer === 'adam') {
      for (const p of paramNames) {
        out[`m.${p}`] = this.optBuffers[p].m.slice();
        out[`v.${p}`] = this.optBuffers[p].v.slice();
      }
    }
    return out;
  }

  /** Restores internal step & optimizer moment buffers captured by `getOptimizerState()`. */
  loadOptimizerState(state: Readonly<Record<string, Float32Array>>): void {
    const meta = state.optMeta;
    if (!(meta instanceof Float32Array) || meta.length !== 4) {
      throw new Error('Optimizer state "optMeta" must be a Float32Array of length 4');
    }
    this.resetOptimizerBuffers();
    this.stepCount = Math.max(0, Math.round(meta[0]));
    this.optStep = Math.max(0, Math.round(meta[1]));
    this.lastLoss = meta[2];
    this.smoothed = meta[3];

    const paramNames = Object.keys(this.optBuffers);
    const copyInto = (key: string, dst: Float32Array): void => {
      const src = state[key];
      if (!(src instanceof Float32Array) || src.length !== dst.length) {
        throw new Error(`Optimizer state "${key}" must be a Float32Array of length ${dst.length}`);
      }
      dst.set(src);
    };
    if (this.optimizer === 'momentum') {
      for (const p of paramNames) copyInto(`vel.${p}`, this.optBuffers[p].vel);
    } else if (this.optimizer === 'rmsprop') {
      for (const p of paramNames) copyInto(`sq.${p}`, this.optBuffers[p].sq);
    } else if (this.optimizer === 'adam') {
      for (const p of paramNames) {
        copyInto(`m.${p}`, this.optBuffers[p].m);
        copyInto(`v.${p}`, this.optBuffers[p].v);
      }
    }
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
    this.lastEffectiveLr = checkpoint.learningRate;
    this.lastTableBefore = null;
    this.lastTableDelta = null;
    this.policySteps = checkpoint.step;
    this.resetOptimizerBuffers();
    this.resetBanditState();

    if (
      typeof checkpoint.context === 'string' &&
      checkpoint.context.length === this.config.contextSize
    ) {
      try {
        this.probeContext = this.vocab.encode(checkpoint.context);
        const idx = this.activeCorpus.indexOf(checkpoint.context);
        this.probePosition = idx >= 0 ? idx + this.config.contextSize : -1;
        if (this.probePosition >= 0) {
          this.streamCursor =
            this.probePosition + 1 < this.data.length
              ? this.probePosition + 1
              : this.config.contextSize;
        }
      } catch {
        // Keep existing probeContext if external checkpoint context uses unfamiliar tokens.
      }
    }
    this.probeTarget = this.resolveProbeTarget(this.probeContext, checkpoint.target);
    this.sampleText = this.generate(this.config.sampleLength);
  }

  /** Draws one deterministic minibatch: probe item (b=0) streams sequentially; b=1..B-1 are IID random. */
  sampleBatch(): { contexts: Int32Array; targets: Int32Array; probePosition: number } {
    const { contextSize: N, batchSize: B } = this.config;
    const contexts = new Int32Array(B * N);
    const targets = new Int32Array(B);
    let probePosition = 0;
    for (let b = 0; b < B; b++) {
      let t: number;
      if (b === 0) {
        t = this.streamCursor;
        probePosition = t;
        this.streamCursor =
          this.streamCursor + 1 < this.data.length ? this.streamCursor + 1 : N;
      } else {
        t = this.rng.int(this.data.length);
      }
      this.fillExample(t, contexts, b * N);
      targets[b] = this.data[t];
    }
    return { contexts, targets, probePosition };
  }

  /** Runs one minibatch update and returns its loss. */
  trainStep(): number {
    const { contexts, targets, probePosition } = this.sampleBatch();
    return this.trainStepOnBatch(contexts, targets, this.config.batchSize, probePosition);
  }

  /** Executes one update step on an explicit minibatch (enables lockstep multi-trainer races). */
  trainStepOnBatch(
    contexts: Int32Array,
    targets: Int32Array,
    batch: number,
    probePosition = -1,
  ): number {
    const N = this.config.contextSize;
    this.probePosition = probePosition;
    this.probeContext = contexts.slice(0, N);
    this.probeTarget = targets[0];

    let armIndex = 2;
    let effectiveLr = this.learningRate;
    if (this.lrPolicy === 'bandit') {
      armIndex = this.selectBanditArm();
      effectiveLr = this.learningRate * BANDIT_LR_MULTIPLIERS[armIndex];
    } else {
      effectiveLr = this.learningRate * lrScheduleMultiplier(this.lrPolicy, this.policySteps);
    }

    const tableBefore = this.model.C.slice();
    let loss: number;
    if (this.optimizer === 'sgd') {
      loss = this.model.trainStep(contexts, targets, batch, effectiveLr);
    } else {
      const cache = this.model.forward(contexts, batch);
      loss = this.model.loss(cache, targets);
      const grads = this.model.gradients(cache, contexts, targets);
      this.applyOptimizerUpdate(grads, effectiveLr);
    }

    if (this.lrPolicy === 'bandit') {
      const reward = Math.max(-1, Math.min(1, this.smoothed - loss));
      this.banditPulls[armIndex]++;
      this.banditRewardSum[armIndex] += reward;
      this.banditTotalPulls++;
      this.lastBanditArm = armIndex;
    }

    const tableDelta = new Float32Array(tableBefore.length);
    for (let i = 0; i < tableBefore.length; i++) {
      tableDelta[i] = this.model.C[i] - tableBefore[i];
    }
    this.lastTableBefore = tableBefore;
    this.lastTableDelta = tableDelta;
    this.lastEffectiveLr = effectiveLr;
    this.lastLoss = loss;
    this.smoothed = this.stepCount === 0 ? loss : this.smoothed + LOSS_EMA * (loss - this.smoothed);
    this.stepCount++;
    this.policySteps++;
    if (this.stepCount % this.config.sampleEvery === 0) {
      this.sampleText = this.generate(this.config.sampleLength);
    }
    return loss;
  }

  /** Steps trained since the current LR policy was mounted (drives the schedules). */
  get lrPolicySteps(): number {
    return this.policySteps;
  }

  /** Text of the corpus currently being trained on (follows CORPUS swaps, unlike `config.corpus`). */
  get corpusText(): string {
    return this.activeCorpus;
  }

  getStageClocks(): StageClocks {
    return { ruleSteps: this.optStep, policySteps: this.policySteps };
  }

  /** Restores the schedule clock saved with a checkpoint. Restores clear the optimizer buffers, so its clock stays reset. */
  setStageClocks(clocks: StageClocks): void {
    this.setLrPolicySteps(clocks.policySteps);
  }

  /** Aligns the schedule clock, e.g. when a duel ghost is forked mid-schedule. */
  setLrPolicySteps(steps: number): void {
    this.policySteps = Math.max(0, Math.round(steps));
  }

  /** Current learning-rate multiplier applied by the mounted LR policy. */
  get lrMultiplier(): number {
    return this.lrPolicy === 'bandit'
      ? this.activeBanditMultiplier
      : lrScheduleMultiplier(this.lrPolicy, this.policySteps);
  }

  get activeBanditMultiplier(): number {
    return this.lrPolicy === 'bandit' ? BANDIT_LR_MULTIPLIERS[this.lastBanditArm] : 1;
  }

  /** Live UCB1 bandit arm telemetry for the 3D `BanditGaugeView` policy slot. */
  getBanditTelemetry(): {
    readonly multipliers: readonly number[];
    readonly pulls: readonly number[];
    readonly meanRewards: readonly number[];
    readonly activeArm: number;
    readonly totalPulls: number;
  } {
    const pulls = Array.from(this.banditPulls);
    const meanRewards = pulls.map((p, i) => (p > 0 ? this.banditRewardSum[i] / p : 0));
    return {
      multipliers: BANDIT_LR_MULTIPLIERS,
      pulls,
      meanRewards,
      activeArm: this.lastBanditArm,
      totalPulls: this.banditTotalPulls,
    };
  }

  /** Packages the current model state as telemetry (allocates copies). */
  snapshot(): TrainingSnapshot {
    const cache = this.model.forward(this.probeContext, 1);
    const V = this.vocab.size;
    const k = this.hiddenLayers;
    const ranked: TokenProbability[] = [];
    for (let out = 0; out < V; out++) {
      ranked.push({ token: this.vocab.tokens[out], index: out, probability: cache.probs[out] });
    }
    ranked.sort((a, b) => b.probability - a.probability);

    const layers: LayerTelemetry[] = [{ id: 'embed', activations: cache.x }];
    for (let l = 0; l < k; l++) {
      layers.push({
        id: k === 1 ? 'hidden' : `hidden-${l + 1}`,
        activations: cache.hiddenActs[l],
      });
    }
    layers.push({ id: 'output', activations: cache.probs });

    const weights: WeightTelemetry[] = [];
    for (let l = 0; l < k; l++) {
      weights.push(weightStats(`W${l + 1}`, this.model.hiddenWeights[l]));
    }
    weights.push(weightStats(`W${k + 1}`, this.model.outW));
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
      learningRate: this.lastEffectiveLr,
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
        corpusText: this.activeCorpus,
        corpusPosition: this.probePosition,
        corpusLabel: this.corpusLabel,
      },
      layerMath: {
        hiddenPreAct: cache.hPre,
        hiddenBias: this.model.hiddenBiases[0].slice(),
        logits: cache.logits,
        outputBias: this.model.outB.slice(),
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
    const corpus = this.activeCorpus;
    const { contextSize } = this.config;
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

  private resetOptimizerBuffers(): void {
    this.optStep = 0;
    for (const buf of Object.values(this.optBuffers)) {
      buf.vel.fill(0);
      buf.sq.fill(0);
      buf.m.fill(0);
      buf.v.fill(0);
    }
  }

  private resetBanditState(): void {
    this.banditPulls.fill(0);
    this.banditRewardSum.fill(0);
    this.banditTotalPulls = 0;
    this.lastBanditArm = 2;
  }

  private selectBanditArm(): number {
    for (let a = 0; a < BANDIT_LR_MULTIPLIERS.length; a++) {
      if (this.banditPulls[a] === 0) return a;
    }
    let bestArm = 0;
    let bestUcb = -Infinity;
    const logTotal = Math.log(this.banditTotalPulls + 1);
    for (let a = 0; a < BANDIT_LR_MULTIPLIERS.length; a++) {
      const pulls = this.banditPulls[a];
      const mean = this.banditRewardSum[a] / pulls;
      const ucb = mean + 0.35 * Math.sqrt(logTotal / pulls);
      if (ucb > bestUcb) {
        bestUcb = ucb;
        bestArm = a;
      }
    }
    return bestArm;
  }

  private applyOptimizerUpdate(
    grads: ReturnType<CharModel['gradients']>,
    lr: number,
  ): void {
    const params = this.model.getNamedParameters();
    const pairs: [Float32Array, Float32Array, OptimizerTensorBuffers][] = [];
    for (const [name, param] of Object.entries(params)) {
      const grad = grads.byName[name];
      const buf = this.optBuffers[name];
      if (grad && buf) pairs.push([param, grad, buf]);
    }
    if (this.optimizer === 'momentum') {
      for (const [param, grad, buf] of pairs) {
        for (let i = 0; i < param.length; i++) {
          buf.vel[i] = 0.9 * buf.vel[i] + grad[i];
          param[i] -= lr * buf.vel[i];
        }
      }
      return;
    }
    if (this.optimizer === 'rmsprop') {
      const adaptLr = lr * 0.08;
      for (const [param, grad, buf] of pairs) {
        for (let i = 0; i < param.length; i++) {
          const g = grad[i];
          buf.sq[i] = 0.99 * buf.sq[i] + 0.01 * g * g;
          param[i] -= (adaptLr * g) / (Math.sqrt(buf.sq[i]) + 1e-8);
        }
      }
      return;
    }
    // Adam
    this.optStep++;
    const adaptLr = lr * 0.1;
    const b1Corr = 1 - 0.9 ** this.optStep;
    const b2Corr = 1 - 0.999 ** this.optStep;
    for (const [param, grad, buf] of pairs) {
      for (let i = 0; i < param.length; i++) {
        const g = grad[i];
        buf.m[i] = 0.9 * buf.m[i] + 0.1 * g;
        buf.v[i] = 0.999 * buf.v[i] + 0.001 * g * g;
        const mHat = buf.m[i] / b1Corr;
        const vHat = buf.v[i] / b2Corr;
        param[i] -= (adaptLr * mHat) / (Math.sqrt(vHat) + 1e-8);
      }
    }
  }
}

function allocBuffers(length: number): OptimizerTensorBuffers {
  return {
    vel: new Float32Array(length),
    sq: new Float32Array(length),
    m: new Float32Array(length),
    v: new Float32Array(length),
  };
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
