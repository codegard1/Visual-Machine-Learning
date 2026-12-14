import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  OptimizerTrajectory,
  PaletteColorKey,
  TrainingSnapshot,
} from '../telemetry/types';
import { type CharActivation, CharModel } from './charModel';
import { DEFAULT_CORPUS_ID, type CorpusId } from './corpus';
import type {
  AlgorithmEngine,
  AlgorithmWeights,
  BaselinePointCloudConsumer,
} from './engine';
import { EmbeddingManifoldProjector, type TokenClusterKind } from './embeddingProjection';
import { Rng } from './rng';
import {
  DEFAULT_TRAINER_CONFIG,
  Trainer,
  type TrainerOptimizerKind,
} from './trainer';
import {
  OPTIMIZER_DESCRIPTOR,
  type OptimizerRun,
  type OptimizerSnapshot,
} from './wave1/optimizers';

export interface ShadowBaselineSeries {
  readonly id: string;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
  readonly value: number;
  readonly extra: string;
}

export interface ShadowBaselineEndpoint {
  readonly label: string;
  readonly step: number;
  readonly loss: number;
  readonly weights: AlgorithmWeights;
}

export interface ShadowBaselineComparison {
  readonly series: readonly ShadowBaselineSeries[];
  readonly baselineEndpoint: ShadowBaselineEndpoint;
}

/**
 * Runs an unmodified SGD + tanh + fixed-LR `Trainer` alongside an active
 * modified `char-mlp` trainer on the exact same seed so `ComparisonPanel`
 * shows live divergence in loss, perplexity, and L2 weight distance.
 */
export class ShadowBaselineComparator {
  readonly #seed: number;
  #corpusId: CorpusId;
  #shadow: Trainer;

  constructor(
    options: { readonly seed?: number; readonly learningRate?: number; readonly corpusId?: CorpusId } = {},
  ) {
    this.#seed = options.seed ?? DEFAULT_TRAINER_CONFIG.seed;
    this.#corpusId = options.corpusId ?? DEFAULT_CORPUS_ID;
    this.#shadow = new Trainer({
      seed: this.#seed,
      corpusId: this.#corpusId,
      learningRate: options.learningRate ?? DEFAULT_TRAINER_CONFIG.learningRate,
      optimizer: 'sgd',
      activation: 'tanh',
      lrPolicy: 'fixed',
    });
  }

  get step(): number {
    return this.#shadow.step;
  }

  reset(
    seed = this.#seed,
    learningRate = this.#shadow.learningRate,
    corpusId = this.#corpusId,
  ): void {
    this.#corpusId = corpusId;
    this.#shadow = new Trainer({
      seed,
      corpusId,
      learningRate,
      optimizer: 'sgd',
      activation: 'tanh',
      lrPolicy: 'fixed',
    });
  }

  syncToStep(
    targetStep: number,
    learningRate: number,
    corpusId: CorpusId = this.#corpusId,
  ): TrainingSnapshot {
    if (targetStep < this.#shadow.step || corpusId !== this.#corpusId) {
      this.reset(this.#seed, learningRate, corpusId);
    }
    this.#shadow.setHyperparameter('learningRate', learningRate);
    while (this.#shadow.step < targetStep) {
      this.#shadow.trainStep();
    }
    return this.#shadow.snapshot();
  }

  getComparison(active: Trainer, activeSnap: TrainingSnapshot): ShadowBaselineComparison {
    const shadowSnap = this.syncToStep(active.step, active.learningRate, active.corpusId);
    const activePpl = Math.exp(activeSnap.smoothedLoss);
    const shadowPpl = Math.exp(shadowSnap.smoothedLoss);
    return {
      series: [
        {
          id: 'baseline-sgd',
          label: 'BASE SGD',
          colorKey: 'cyan',
          value: shadowSnap.loss,
          extra: `PPL ${shadowPpl.toFixed(2)}`,
        },
        {
          id: 'active-mod',
          label: formatModifierLabel(active),
          colorKey: 'phosphor',
          value: activeSnap.loss,
          extra: `PPL ${activePpl.toFixed(2)}`,
        },
      ],
      baselineEndpoint: {
        label: 'BASE SGD',
        step: shadowSnap.step,
        loss: shadowSnap.loss,
        weights: this.#shadow.getWeights(),
      },
    };
  }
}

export interface BaselineProbeStatus {
  readonly step: number;
  readonly loss: number;
  readonly ppl: number;
  readonly vocabSize: number;
  readonly sample: string;
}

const CLUSTER_TO_LABEL: Record<TokenClusterKind, number> = {
  vowels: 0,
  consonants: 1,
  delim: 2,
};

const EMBEDDING_CLOUD_SCALE = 2.4;

/**
 * Feeds live 3D-projected `char-mlp` character embeddings (`TABLE C`) into any
 * `BaselinePointCloudConsumer` (`PcaEngine`, `ClusteringEngine`, `LogisticEngine`, `SvmEngine`).
 */
export class BaselineProbeBridge {
  readonly #seed: number;
  readonly stepsPerProbeTick: number;
  readonly #projector = new EmbeddingManifoldProjector();
  #trainer: Trainer;

  constructor(options: { readonly seed?: number; readonly stepsPerProbeTick?: number } = {}) {
    this.#seed = options.seed ?? DEFAULT_TRAINER_CONFIG.seed;
    this.stepsPerProbeTick = Math.max(1, Math.round(options.stepsPerProbeTick ?? 6));
    this.#trainer = new Trainer({ seed: this.#seed });
  }

  reset(seed = this.#seed): void {
    this.#trainer = new Trainer({ seed });
    this.#projector.reset();
  }

  pushCurrentCloud(consumer: BaselinePointCloudConsumer): void {
    pushEmbeddingCloud(this.#trainer, this.#projector, consumer);
  }

  advanceAndPush(consumer: BaselinePointCloudConsumer): void {
    for (let i = 0; i < this.stepsPerProbeTick; i++) {
      this.#trainer.trainStep();
    }
    this.pushCurrentCloud(consumer);
  }

  /** Resets/replays the baseline `char-mlp` trainer to `targetStep` and pushes its cloud. */
  syncToStep(targetStep: number, consumer: BaselinePointCloudConsumer): void {
    const goal = Math.max(0, Math.round(targetStep));
    if (goal < this.#trainer.step) {
      this.reset(this.#seed);
    }
    while (this.#trainer.step < goal) {
      this.#trainer.trainStep();
    }
    this.pushCurrentCloud(consumer);
  }

  getStatus(): BaselineProbeStatus {
    const snap = this.#trainer.snapshot();
    return {
      step: snap.step,
      loss: snap.loss,
      ppl: Math.exp(snap.smoothedLoss),
      vocabSize: this.#trainer.vocab.size,
      sample: snap.sample,
    };
  }
}

function pushEmbeddingCloud(
  trainer: Trainer,
  projector: EmbeddingManifoldProjector,
  consumer: BaselinePointCloudConsumer,
): void {
  const vocab = trainer.vocab.tokens;
  const proj = projector.project(trainer.model.C, vocab, trainer.config.embedDim);

  const scaled = new Float32Array(proj.positions.length);
  for (let i = 0; i < proj.positions.length; i++) {
    scaled[i] = proj.positions[i] * EMBEDDING_CLOUD_SCALE;
  }

  const labels = new Int32Array(proj.vocabSize);
  for (let i = 0; i < proj.vocabSize; i++) {
    labels[i] = CLUSTER_TO_LABEL[proj.clusterOfToken[i]] ?? 2;
  }

  consumer.setExternalCloud(scaled, labels, vocab);
}

/**
 * Feeds the embedding table of the trainer that is actually on stage into a
 * probe. Unlike `BaselineProbeBridge` it owns no model: the probe sees whatever
 * corpus, optimizer, hidden unit and LR policy are currently mounted.
 */
export class LiveEmbeddingFeed {
  readonly #getTrainer: () => Trainer;
  readonly #projector = new EmbeddingManifoldProjector();
  #vocabKey = '';

  constructor(getTrainer: () => Trainer) {
    this.#getTrainer = getTrainer;
  }

  push(consumer: BaselinePointCloudConsumer): void {
    const trainer = this.#getTrainer();
    const vocabKey = trainer.vocab.tokens.join('');
    if (vocabKey !== this.#vocabKey) {
      this.#vocabKey = vocabKey;
      this.#projector.reset();
    }
    pushEmbeddingCloud(trainer, this.#projector, consumer);
  }
}

/**
 * Proxy engine pairing a `BaselineProbeBridge` with a `BaselinePointCloudConsumer`
 * so `SimulationLoop` advances `char-mlp` embeddings and the probe in lockstep.
 */
export class LinkedProbeEngine<
  TSnapshot = unknown,
  TTopology = unknown,
> implements AlgorithmEngine<TSnapshot, TTopology>
{
  readonly inner: AlgorithmEngine<TSnapshot, TTopology> & BaselinePointCloudConsumer;
  readonly bridge: BaselineProbeBridge;

  constructor(
    inner: AlgorithmEngine<TSnapshot, TTopology> & BaselinePointCloudConsumer,
    bridge: BaselineProbeBridge,
  ) {
    this.inner = inner;
    this.bridge = bridge;
    this.bridge.pushCurrentCloud(this.inner);
  }

  get step(): number {
    return this.inner.step;
  }

  trainStep(): number {
    this.bridge.advanceAndPush(this.inner);
    return this.inner.trainStep();
  }

  snapshot(): TSnapshot {
    return this.inner.snapshot();
  }

  topology(): TTopology {
    return this.inner.topology();
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return this.inner.getHyperparameters();
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    const prevStep = this.inner.step;
    this.inner.setHyperparameter(key, value);
    if (this.inner.step === 0 && prevStep > 0) {
      this.bridge.reset();
    }
    this.bridge.pushCurrentCloud(this.inner);
  }

  getWeights(): AlgorithmWeights {
    return {
      ...this.inner.getWeights(),
      __bridge_step: new Float32Array([this.bridge.getStatus().step]),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    let bridgeStep = 0;
    const innerWeights: Record<string, Float32Array> = {};
    for (const [key, value] of Object.entries(weights)) {
      if (key === '__bridge_step') {
        if (!(value instanceof Float32Array) || value.length !== 1 || !Number.isFinite(value[0])) {
          throw new Error('Weight "__bridge_step" must be a finite Float32Array of length 1');
        }
        bridgeStep = Math.max(0, Math.round(value[0]));
      } else {
        innerWeights[key] = value;
      }
    }
    this.bridge.syncToStep(bridgeStep, this.inner);
    this.inner.loadWeights(innerWeights);
  }
}

interface RaceEntry {
  readonly kind: TrainerOptimizerKind;
  readonly label: string;
  readonly colorKey: 'phosphor' | 'amber' | 'cyan' | 'magenta';
  readonly trainer: Trainer;
  readonly history: number[];
  readonly lastVelocity: [number, number];
  readonly lastGradient: [number, number];
  alpha: number;
  beta: number;
  loss: number;
  gradNorm: number;
  stepNorm: number;
  initialLoss: number;
}

const RACE_SPECS: readonly {
  readonly kind: TrainerOptimizerKind;
  readonly label: string;
  readonly colorKey: 'phosphor' | 'amber' | 'cyan' | 'magenta';
}[] = [
  { kind: 'sgd', label: 'SGD', colorKey: 'phosphor' },
  { kind: 'momentum', label: 'Momentum', colorKey: 'amber' },
  { kind: 'rmsprop', label: 'RMSProp', colorKey: 'cyan' },
  { kind: 'adam', label: 'Adam', colorKey: 'magenta' },
];

const SURFACE_GRID_SIZE = 17;
const SURFACE_RANGE = 2.5;
const SUBSPACE_SCALE = 2.8;
const PROBE_BATCH_SIZE = 16;

const BASELINE_OPTIMIZER_DESCRIPTOR: AlgorithmDescriptor = {
  ...OPTIMIZER_DESCRIPTOR,
  hyperparameters: OPTIMIZER_DESCRIPTOR.hyperparameters.filter((h) => h.key !== 'surface'),
  defaultHyperparams: {
    learningRate: DEFAULT_TRAINER_CONFIG.learningRate,
  },
};

export interface BaselineOptimizerStageOptions {
  readonly corpusId?: CorpusId;
  readonly activation?: CharActivation;
}

/**
 * Races 4 live `char-mlp` `Trainer`s (SGD, Momentum, RMSProp, Adam) on identical
 * minibatches and projects their parameter trajectories onto a filter-normalized
 * 2D cross-entropy loss surface slice for `LossSurfaceView`.
 */
export class BaselineOptimizerBridge
  implements AlgorithmEngine<OptimizerSnapshot, AlgorithmDescriptor>
{
  readonly #seed: number;
  readonly #stage: BaselineOptimizerStageOptions;
  #batchSampler: Trainer;
  readonly #theta0: Float32Array;
  readonly #dir1: Float32Array;
  readonly #dir2: Float32Array;
  readonly #heights: Float32Array;
  readonly #races: readonly RaceEntry[];
  #learningRate: number;
  #step = 0;

  constructor(
    options: {
      readonly seed?: number;
      readonly learningRate?: number;
      /** Stage components the raced trainers should share with the live pipeline. */
      readonly stage?: BaselineOptimizerStageOptions;
    } = {},
  ) {
    this.#seed = options.seed ?? DEFAULT_TRAINER_CONFIG.seed;
    this.#learningRate = options.learningRate ?? DEFAULT_TRAINER_CONFIG.learningRate;
    this.#stage = { ...options.stage };
    this.#batchSampler = new Trainer({ ...this.#stage, seed: this.#seed ^ 0x2c1b3c6d });

    const template = new Trainer({
      ...this.#stage,
      seed: this.#seed,
      learningRate: this.#learningRate,
    });
    this.#theta0 = flattenTrainerWeights(template);

    const probeBatch = this.#batchSampler.sampleBatch();
    const probeCount = Math.min(PROBE_BATCH_SIZE, this.#batchSampler.config.batchSize);
    const probeCtx = probeBatch.contexts.slice(0, probeCount * template.config.contextSize);
    const probeTgt = probeBatch.targets.slice(0, probeCount);

    const { dir1, dir2 } = buildDescentOrthonormalDirections(
      template,
      probeCtx,
      probeTgt,
      probeCount,
      this.#seed ^ 0x85ebca6b,
    );
    this.#dir1 = dir1;
    this.#dir2 = dir2;

    this.#heights = precomputeCrossEntropySurface(
      template,
      this.#theta0,
      this.#dir1,
      this.#dir2,
      probeCtx,
      probeTgt,
      probeCount,
    );

    const scratch = new Float32Array(this.#theta0.length);
    this.#races = RACE_SPECS.map((spec) => {
      const trainer = new Trainer({
        ...this.#stage,
        seed: this.#seed,
        learningRate: this.#learningRate,
        optimizer: spec.kind,
      });
      const initialLoss = trainer.loss;
      const g = trainerGradNorm(trainer, probeCtx, probeTgt, probeCount, scratch);
      return {
        kind: spec.kind,
        label: spec.label,
        colorKey: spec.colorKey,
        trainer,
        history: [0, initialLoss, 0],
        lastVelocity: [0, 0],
        lastGradient: [0, 0],
        alpha: 0,
        beta: 0,
        loss: initialLoss,
        gradNorm: g,
        stepNorm: 0,
        initialLoss: Math.max(initialLoss, 1e-8),
      };
    });
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    const batch = this.#batchSampler.sampleBatch();
    const batchSize = this.#batchSampler.config.batchSize;
    const scratch = new Float32Array(this.#theta0.length);
    let totalLoss = 0;

    for (const race of this.#races) {
      const prevAlpha = race.alpha;
      const prevBeta = race.beta;
      const loss = race.trainer.trainStepOnBatch(
        batch.contexts,
        batch.targets,
        batchSize,
        batch.probePosition,
      );
      flattenInto(race.trainer, scratch);
      let a = 0;
      let b = 0;
      let diffSq = 0;
      for (let i = 0; i < scratch.length; i++) {
        const d = scratch[i] - this.#theta0[i];
        diffSq += d * d;
        a += d * this.#dir1[i];
        b += d * this.#dir2[i];
      }
      const nextAlpha = clamp(a / SUBSPACE_SCALE, -2.8, 2.8);
      const nextBeta = clamp(b / SUBSPACE_SCALE, -2.8, 2.8);
      const dAlpha = nextAlpha - prevAlpha;
      const dBeta = nextBeta - prevBeta;
      race.alpha = nextAlpha;
      race.beta = nextBeta;
      race.lastVelocity[0] = dAlpha;
      race.lastVelocity[1] = dBeta;
      race.lastGradient[0] = -dAlpha;
      race.lastGradient[1] = -dBeta;
      race.loss = loss;
      race.stepNorm = Math.hypot(dAlpha, dBeta);
      race.gradNorm = Math.sqrt(diffSq) / Math.max(1, this.#step + 1);
      race.history.push(nextAlpha, loss, nextBeta);
      totalLoss += loss;
    }

    this.#step++;
    return totalLoss / this.#races.length;
  }

  snapshot(): OptimizerSnapshot {
    const trajectories: OptimizerTrajectory[] = this.#races.map((r) => ({
      id: r.kind,
      label: r.label,
      colorKey: r.colorKey,
      points: new Float32Array(r.history),
      currentLoss: r.loss,
      gradNorm: r.gradNorm,
      velocity: [r.lastVelocity[0], r.lastVelocity[1]],
      gradient: [r.lastGradient[0], r.lastGradient[1]],
    }));

    const metrics: OptimizerRun[] = this.#races.map((r) => ({
      kind: r.kind,
      weights: new Float32Array([r.alpha, r.beta]),
      loss: r.loss,
      gradientNorm: r.gradNorm,
      stepNorm: r.stepNorm,
      r2: 1 - r.loss / r.initialLoss,
    }));

    return {
      kind: 'loss-surface',
      step: this.#step,
      gridWidth: SURFACE_GRID_SIZE,
      gridDepth: SURFACE_GRID_SIZE,
      xRange: [-SURFACE_RANGE, SURFACE_RANGE],
      zRange: [-SURFACE_RANGE, SURFACE_RANGE],
      heights: this.#heights.slice(),
      heightScale: 'log',
      trajectories,
      metrics,
      converged: false,
    };
  }

  topology(): AlgorithmDescriptor {
    return BASELINE_OPTIMIZER_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { learningRate: this.#learningRate };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key !== 'learningRate' || typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      throw new Error(`Invalid baseline optimizer hyperparameter "${key}"`);
    }
    this.#learningRate = value;
    for (const race of this.#races) {
      race.trainer.setHyperparameter('learningRate', value);
    }
  }

  getWeights(): AlgorithmWeights {
    const out: Record<string, Float32Array> = { step: new Float32Array([this.#step]) };
    for (const race of this.#races) {
      const w = race.trainer.getWeights();
      for (const [k, arr] of Object.entries(w)) {
        out[`${race.kind}.${k}`] = arr;
      }
      const optState = race.trainer.getOptimizerState();
      for (const [k, arr] of Object.entries(optState)) {
        out[`${race.kind}.state.${k}`] = arr;
      }
    }
    return out;
  }

  loadWeights(weights: AlgorithmWeights): void {
    const expectedKeys = ['step'];
    for (const race of this.#races) {
      for (const k of ['C', 'W1', 'b1', 'W2', 'b2']) {
        expectedKeys.push(`${race.kind}.${k}`);
      }
      for (const k of Object.keys(race.trainer.getOptimizerState())) {
        expectedKeys.push(`${race.kind}.state.${k}`);
      }
    }
    const providedKeys = Object.keys(weights);
    if (
      providedKeys.length !== expectedKeys.length ||
      expectedKeys.some((k) => !Object.hasOwn(weights, k))
    ) {
      throw new Error(`Weights must contain exactly: ${expectedKeys.join(', ')}`);
    }
    if (!(weights.step instanceof Float32Array) || weights.step.length !== 1) {
      throw new Error('Weight "step" must be a Float32Array of length 1');
    }

    this.#step = Math.max(0, Math.round(weights.step[0]));
    // Replay the deterministic batch sampler (1 initial probeBatch + this.#step training steps)
    // so subsequent steps draw identical minibatches.
    this.#batchSampler = new Trainer({ ...this.#stage, seed: this.#seed ^ 0x2c1b3c6d });
    for (let s = 0; s <= this.#step; s++) {
      this.#batchSampler.sampleBatch();
    }

    const scratch = new Float32Array(this.#theta0.length);
    for (const race of this.#races) {
      race.trainer.loadWeights({
        C: weights[`${race.kind}.C`],
        W1: weights[`${race.kind}.W1`],
        b1: weights[`${race.kind}.b1`],
        W2: weights[`${race.kind}.W2`],
        b2: weights[`${race.kind}.b2`],
      });
      const optState: Record<string, Float32Array> = {};
      const statePrefix = `${race.kind}.state.`;
      for (const k of Object.keys(race.trainer.getOptimizerState())) {
        optState[k] = weights[`${statePrefix}${k}`];
      }
      race.trainer.loadOptimizerState(optState);
      flattenInto(race.trainer, scratch);
      let a = 0;
      let b = 0;
      for (let i = 0; i < scratch.length; i++) {
        const d = scratch[i] - this.#theta0[i];
        a += d * this.#dir1[i];
        b += d * this.#dir2[i];
      }
      race.alpha = clamp(a / SUBSPACE_SCALE, -2.8, 2.8);
      race.beta = clamp(b / SUBSPACE_SCALE, -2.8, 2.8);
      race.loss = race.trainer.loss;
    }
  }
}

function formatModifierLabel(trainer: Trainer): string {
  const parts = [trainer.optimizer.toUpperCase(), trainer.activation.toUpperCase()];
  if (trainer.lrPolicy === 'bandit') parts.push('UCB1');
  else if (trainer.lrPolicy !== 'fixed') parts.push(trainer.lrPolicy.toUpperCase());
  return parts.join(' · ');
}

function flattenTrainerWeights(trainer: Trainer): Float32Array {
  const { C, W1, b1, W2, b2 } = trainer.model;
  const out = new Float32Array(C.length + W1.length + b1.length + W2.length + b2.length);
  flattenInto(trainer, out);
  return out;
}

function flattenInto(trainer: Trainer, out: Float32Array): void {
  const { C, W1, b1, W2, b2 } = trainer.model;
  let off = 0;
  out.set(C, off);
  off += C.length;
  out.set(W1, off);
  off += W1.length;
  out.set(b1, off);
  off += b1.length;
  out.set(W2, off);
  off += W2.length;
  out.set(b2, off);
}

function buildDescentOrthonormalDirections(
  trainer: Trainer,
  probeCtx: Int32Array,
  probeTgt: Int32Array,
  probeCount: number,
  seed: number,
): { readonly dir1: Float32Array; readonly dir2: Float32Array } {
  const rng = new Rng(seed);
  const { C, W1, b1, W2, b2 } = trainer.model;
  const tensors = [C, W1, b1, W2, b2];
  const totalLen = tensors.reduce((s, t) => s + t.length, 0);
  const dir1 = new Float32Array(totalLen);
  const dir2 = new Float32Array(totalLen);

  // Align dir1 with the true initial descent direction (-grad at theta0) so the 2D slice
  // captures the real training valley rather than a random high-loss plateau.
  const cache = trainer.model.forward(probeCtx, probeCount);
  const grads = trainer.model.gradients(cache, probeCtx, probeTgt);
  const gradTensors = [grads.dC, grads.dW1, grads.db1, grads.dW2, grads.db2];

  let off = 0;
  for (let ti = 0; ti < tensors.length; ti++) {
    const t = tensors[ti];
    const g = gradTensors[ti];
    let sq = 0;
    for (let i = 0; i < t.length; i++) sq += t[i] * t[i];
    const scale = Math.max(0.05, Math.sqrt(sq / Math.max(1, t.length)));
    for (let i = 0; i < t.length; i++) {
      dir1[off + i] = -g[i];
      dir2[off + i] = rng.gaussian() * scale;
    }
    off += t.length;
  }

  // Fallback to seeded random direction if initial gradient is degenerate
  let n1 = 0;
  for (let i = 0; i < totalLen; i++) n1 += dir1[i] * dir1[i];
  if (n1 < 1e-12) {
    for (let i = 0; i < totalLen; i++) {
      dir1[i] = rng.gaussian();
      n1 += dir1[i] * dir1[i];
    }
  }
  // Gram-Schmidt orthonormalization
  n1 = Math.sqrt(Math.max(n1, 1e-12));
  for (let i = 0; i < totalLen; i++) dir1[i] /= n1;

  let dot = 0;
  for (let i = 0; i < totalLen; i++) dot += dir1[i] * dir2[i];
  let n2 = 0;
  for (let i = 0; i < totalLen; i++) {
    dir2[i] -= dot * dir1[i];
    n2 += dir2[i] * dir2[i];
  }
  n2 = Math.sqrt(Math.max(n2, 1e-12));
  for (let i = 0; i < totalLen; i++) dir2[i] /= n2;

  return { dir1, dir2 };
}

function precomputeCrossEntropySurface(
  template: Trainer,
  theta0: Float32Array,
  dir1: Float32Array,
  dir2: Float32Array,
  probeCtx: Int32Array,
  probeTgt: Int32Array,
  probeCount: number,
): Float32Array {
  const scratch = new CharModel(template.model.shape, new Rng(1), template.activation);
  const heights = new Float32Array(SURFACE_GRID_SIZE * SURFACE_GRID_SIZE);
  const { C, W1, b1, W2, b2 } = scratch;
  const spans = [C, W1, b1, W2, b2];

  for (let row = 0; row < SURFACE_GRID_SIZE; row++) {
    const beta =
      (-SURFACE_RANGE + (2 * SURFACE_RANGE * row) / (SURFACE_GRID_SIZE - 1)) * SUBSPACE_SCALE;
    for (let col = 0; col < SURFACE_GRID_SIZE; col++) {
      const alpha =
        (-SURFACE_RANGE + (2 * SURFACE_RANGE * col) / (SURFACE_GRID_SIZE - 1)) * SUBSPACE_SCALE;
      let off = 0;
      for (const dst of spans) {
        for (let i = 0; i < dst.length; i++) {
          const idx = off + i;
          dst[i] = theta0[idx] + alpha * dir1[idx] + beta * dir2[idx];
        }
        off += dst.length;
      }
      const cache = scratch.forward(probeCtx, probeCount);
      heights[row * SURFACE_GRID_SIZE + col] = Math.min(12, scratch.loss(cache, probeTgt));
    }
  }
  return heights;
}

function trainerGradNorm(
  trainer: Trainer,
  ctx: Int32Array,
  tgt: Int32Array,
  count: number,
  _scratch: Float32Array,
): number {
  const cache = trainer.model.forward(ctx, count);
  const g = trainer.model.gradients(cache, ctx, tgt);
  let sumSq = 0;
  for (const arr of [g.dC, g.dW1, g.db1, g.dW2, g.db2]) {
    for (let i = 0; i < arr.length; i++) sumSq += arr[i] * arr[i];
  }
  return Math.sqrt(sumSq);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}
