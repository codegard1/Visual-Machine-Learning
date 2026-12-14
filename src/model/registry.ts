import {
  AttentionArcView,
  CompositePipelineScene,
  CorpusStationView,
  GridWorldView,
  LossSurfaceView,
  MatrixHeatmapView,
  NetworkView,
  PointCloudView,
  SoftmaxOutputView,
  type VisualizationSceneHandle,
} from '../scene';
import type {
  AlgorithmDescriptor,
  AttentionArcPayload,
  GridWorldPayload,
  HyperparameterValue,
  LossSurfacePayload,
  MatrixHeatmapPayload,
  NetworkTopology,
  PaletteColorKey,
  PointCloudPayload,
  PredictionTelemetry,
  TrainingSnapshot,
} from '../telemetry/types';
import { CORPUS_CATALOG, isCorpusId, type CorpusId } from './corpus';
import type { AlgorithmEngine } from './engine';
import {
  DEFAULT_TRAINER_CONFIG,
  TRAINER_LR_POLICIES,
  Trainer,
  type TrainerCheckpointState,
  type TrainerLrPolicy,
  type TrainerOptimizerKind,
} from './trainer';
import {
  SLOT_LR_POLICIES,
  SLOT_OPTIMIZER_KINDS,
  type SlotLrPolicy,
  type SlotOptimizerKind,
} from './slotOptimizer';
import { CHAR_INITS, type CharActivation, type CharInit } from './charModel';
import {
  CLUSTERING_DESCRIPTOR,
  ClusteringEngine,
  type ClusteringSnapshot,
} from './wave1/clustering';
import { LOGISTIC_DESCRIPTOR, LogisticEngine, type LogisticSnapshot } from './wave1/logistic';
import { OPTIMIZER_DESCRIPTOR, OptimizerEngine, type OptimizerSnapshot } from './wave1/optimizers';
import { PCA_DESCRIPTOR, PcaEngine, type PcaSnapshot } from './wave1/pca';
import { NEIGHBOR_DESCRIPTOR, NeighborEngine, type NeighborSnapshot } from './wave2/neighbors';
import { SVM_DESCRIPTOR, SvmEngine, type SvmSnapshot } from './wave2/svm';
import { TREE_DESCRIPTOR, TreeEngine, type TreeSnapshot } from './wave2/tree';
import { CNN_DESCRIPTOR, CnnEngine, type CnnSnapshot } from './wave3/cnn';
import { MLP_DESCRIPTOR, MlpEngine, type MlpSnapshot } from './wave3/mlp';
import {
  TRANSFORMER_DESCRIPTOR,
  TransformerEngine,
  type TransformerSnapshot,
} from './wave3/transformer';
import { VAE_DESCRIPTOR, VaeEngine, type VaeSnapshot } from './wave3/vae';
import { BANDIT_DESCRIPTOR, BanditEngine, type BanditSnapshot } from './wave4/bandits';
import {
  GRIDWORLD_DESCRIPTOR,
  GridWorldEngine,
  type GridWorldSnapshot,
} from './wave4/gridworld';

export const BASELINE_LINKABLE_ALGORITHMS: ReadonlySet<string> = new Set([
  'char-mlp',
  'gradient-optimizers',
  'logistic-softmax',
  'kmeans-gmm',
  'pca-svd',
  'svm-kernels',
]);

export const CHAR_MLP_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'char-mlp',
  name: 'Character-Level MLP LM',
  shortName: 'Char-MLP',
  wave: 0,
  category: 'language',
  description: '3-char context embedding -> hidden -> softmax character language model.',
  supportedViews: ['network'],
  hyperparameters: [
    {
      kind: 'select',
      key: 'corpus',
      label: 'Corpus',
      options: CORPUS_CATALOG.map((c) => ({ value: c.id, label: c.label })),
      defaultValue: DEFAULT_TRAINER_CONFIG.corpusId,
    },
    {
      kind: 'select',
      key: 'hiddenLayers',
      label: 'Hidden layers',
      options: [
        { value: '1', label: '1 Layer (Baseline)' },
        { value: '2', label: '2 Layers' },
        { value: '3', label: '3 Layers' },
      ],
      defaultValue: String(DEFAULT_TRAINER_CONFIG.hiddenLayers),
    },
    {
      kind: 'select',
      key: 'optimizer',
      label: 'Optimizer',
      options: [
        { value: 'sgd', label: 'SGD (Baseline)' },
        { value: 'momentum', label: 'Momentum' },
        { value: 'rmsprop', label: 'RMSProp' },
        { value: 'adam', label: 'Adam' },
      ],
      defaultValue: DEFAULT_TRAINER_CONFIG.optimizer,
    },
    {
      kind: 'select',
      key: 'activation',
      label: 'Hidden unit',
      options: [
        { value: 'tanh', label: 'Tanh (Baseline)' },
        { value: 'relu', label: 'ReLU' },
        { value: 'gelu', label: 'GELU' },
        { value: 'linear', label: 'Linear (Softmax Only)' },
      ],
      defaultValue: DEFAULT_TRAINER_CONFIG.activation,
    },
    {
      kind: 'select',
      key: 'lrPolicy',
      label: 'LR policy',
      options: [
        { value: 'fixed', label: 'Fixed (Baseline)' },
        { value: 'warmup', label: 'Warmup Ramp' },
        { value: 'cosine', label: 'Cosine Anneal' },
        { value: 'step', label: 'Step Decay' },
        { value: 'bandit', label: 'Bandit UCB1' },
      ],
      defaultValue: DEFAULT_TRAINER_CONFIG.lrPolicy,
    },
    {
      kind: 'select',
      key: 'init',
      label: 'Weight init',
      options: [
        { value: 'scaled', label: 'Scaled (Baseline)' },
        { value: 'he', label: 'He' },
        { value: 'tiny', label: 'Tiny (0.01)' },
        { value: 'wide', label: 'Wide (1.0)' },
      ],
      defaultValue: DEFAULT_TRAINER_CONFIG.init,
    },
    {
      kind: 'select',
      key: 'probe',
      label: 'Embed probe',
      options: [
        // Only probes that can consume the live embedding cloud are offered here;
        // k-NN / DBSCAN and Tree / Forest still run on synthetic data in SANDBOX.
        { value: 'none', label: 'None (Baseline)' },
        { value: 'pca-svd', label: 'PCA / SVD' },
        { value: 'kmeans-gmm', label: 'k-Means / GMM' },
        { value: 'logistic-softmax', label: 'Logistic / Softmax' },
        { value: 'svm-kernels', label: 'SVM Kernels' },
      ],
      defaultValue: 'none',
    },
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 2,
      step: 0.01,
      defaultValue: DEFAULT_TRAINER_CONFIG.learningRate,
      logScale: true,
    },
  ],
  defaultHyperparams: {
    corpus: DEFAULT_TRAINER_CONFIG.corpusId,
    hiddenLayers: String(DEFAULT_TRAINER_CONFIG.hiddenLayers),
    optimizer: DEFAULT_TRAINER_CONFIG.optimizer,
    activation: DEFAULT_TRAINER_CONFIG.activation,
    lrPolicy: DEFAULT_TRAINER_CONFIG.lrPolicy,
    init: DEFAULT_TRAINER_CONFIG.init,
    probe: 'none',
    learningRate: DEFAULT_TRAINER_CONFIG.learningRate,
  },
};

export interface AlgorithmSeriesPoint {
  readonly id: string;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
  readonly value: number;
  readonly extra?: string;
}

export interface AlgorithmTelemetrySummary {
  readonly step: number;
  readonly loss: number;
  readonly primaryLabel: string;
  readonly primaryValue: string;
  readonly secondaryLabel?: string;
  readonly secondaryValue?: string;
  readonly prediction?: PredictionTelemetry;
  readonly sample?: string;
  readonly series?: readonly AlgorithmSeriesPoint[];
  readonly converged?: boolean;
}

export interface SceneApplyOptions {
  readonly enabledSeriesIds?: ReadonlySet<string>;
  readonly baselineSnapshot?: unknown;
}

export interface AlgorithmEntry<
  TSnapshot = unknown,
  TTopology = unknown,
  TEngine extends AlgorithmEngine<TSnapshot, TTopology> = AlgorithmEngine<TSnapshot, TTopology>,
> {
  readonly descriptor: AlgorithmDescriptor;
  readonly defaultStepsPerTick: number;
  readonly defaultStepIntervalSec?: number;
  createEngine(
    seed: number,
    hyperparameters?: Readonly<Record<string, HyperparameterValue>>,
  ): TEngine;
  createScene(engine: TEngine): VisualizationSceneHandle;
  applySnapshot(
    scene: VisualizationSceneHandle,
    snapshot: TSnapshot,
    options?: SceneApplyOptions,
  ): void;
  summarize(snapshot: TSnapshot, engine: TEngine): AlgorithmTelemetrySummary;
  restoreCheckpoint?(engine: TEngine, checkpoint: TrainerCheckpointState, step?: number): void;
}

function numParam(
  hyperparameters: Readonly<Record<string, HyperparameterValue>> | undefined,
  key: string,
): number | undefined {
  const value = hyperparameters?.[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function strParam(
  hyperparameters: Readonly<Record<string, HyperparameterValue>> | undefined,
  key: string,
): string | undefined {
  const value = hyperparameters?.[key];
  return typeof value === 'string' ? value : undefined;
}

function boolParam(
  hyperparameters: Readonly<Record<string, HyperparameterValue>> | undefined,
  key: string,
): boolean | undefined {
  const value = hyperparameters?.[key];
  return typeof value === 'boolean' ? value : undefined;
}

const BANDIT_COLORS: Record<string, PaletteColorKey> = {
  'epsilon-greedy': 'amber',
  ucb1: 'cyan',
  thompson: 'phosphor',
};

/** OPTIMIZER and LR POLICY slot values for the cores trained by `SlotOptimizer`. */
function slotOptimizerParams(
  params: Readonly<Record<string, HyperparameterValue>> | undefined,
): { optimizer?: SlotOptimizerKind; lrPolicy?: SlotLrPolicy } {
  const optimizer = strParam(params, 'optimizer');
  const lrPolicy = strParam(params, 'lrPolicy');
  return {
    ...(SLOT_OPTIMIZER_KINDS.includes(optimizer as SlotOptimizerKind)
      ? { optimizer: optimizer as SlotOptimizerKind }
      : {}),
    ...(SLOT_LR_POLICIES.includes(lrPolicy as SlotLrPolicy) ? { lrPolicy: lrPolicy as SlotLrPolicy } : {}),
  };
}

function createBuiltInEntries(): readonly AlgorithmEntry[] {
  const charMlp: AlgorithmEntry<TrainingSnapshot, NetworkTopology, Trainer> = {
    descriptor: CHAR_MLP_DESCRIPTOR,
    defaultStepsPerTick: 1,
    defaultStepIntervalSec: 2.0,
    createEngine: (seed, params) => {
      const corpus = strParam(params, 'corpus');
      const hiddenLayersRaw = params?.hiddenLayers;
      const hiddenLayers =
        typeof hiddenLayersRaw === 'number'
          ? hiddenLayersRaw
          : typeof hiddenLayersRaw === 'string' && /^[123]$/.test(hiddenLayersRaw)
            ? Number(hiddenLayersRaw)
            : undefined;
      const learningRate = numParam(params, 'learningRate');
      const optimizer = strParam(params, 'optimizer');
      const activation = strParam(params, 'activation');
      const lrPolicy = strParam(params, 'lrPolicy');
      const init = strParam(params, 'init');
      return new Trainer({
        seed,
        ...(isCorpusId(corpus) ? { corpusId: corpus as CorpusId } : {}),
        ...(hiddenLayers !== undefined ? { hiddenLayers } : {}),
        ...(learningRate !== undefined ? { learningRate } : {}),
        ...(optimizer === 'sgd' ||
        optimizer === 'momentum' ||
        optimizer === 'rmsprop' ||
        optimizer === 'adam'
          ? { optimizer: optimizer as TrainerOptimizerKind }
          : {}),
        ...(activation === 'tanh' ||
        activation === 'relu' ||
        activation === 'gelu' ||
        activation === 'linear'
          ? { activation: activation as CharActivation }
          : {}),
        ...(TRAINER_LR_POLICIES.includes(lrPolicy as TrainerLrPolicy)
          ? { lrPolicy: lrPolicy as TrainerLrPolicy }
          : {}),
        ...(CHAR_INITS.includes(init as CharInit) ? { init: init as CharInit } : {}),
      });
    },
    createScene: (engine) => new CompositePipelineScene(new NetworkView(engine.topology())),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof CompositePipelineScene) {
        scene.getNetworkView()?.apply(snapshot);
      } else if (scene instanceof NetworkView) {
        scene.apply(snapshot);
      }
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.loss,
      primaryLabel: 'LOSS CE',
      primaryValue: snapshot.loss.toFixed(4),
      secondaryLabel: 'PPL',
      secondaryValue: Math.exp(snapshot.smoothedLoss).toFixed(2),
      prediction: snapshot.prediction,
      sample: snapshot.sample,
    }),
    restoreCheckpoint: (engine, checkpoint) => {
      engine.restoreCheckpoint(checkpoint);
    },
  };

  const optimizers: AlgorithmEntry<OptimizerSnapshot, AlgorithmDescriptor, OptimizerEngine> = {
    descriptor: OPTIMIZER_DESCRIPTOR,
    defaultStepsPerTick: 1,
    defaultStepIntervalSec: 0.125,
    createEngine: (seed, params) => {
      const learningRate = numParam(params, 'learningRate') ?? 0.14;
      const surface = strParam(params, 'surface');
      return new OptimizerEngine({
        seed,
        learningRate,
        surface:
          surface === 'ravine' ||
          surface === 'rosenbrock' ||
          surface === 'saddle' ||
          surface === 'polynomial'
            ? surface
            : 'ravine',
      });
    },
    createScene: () => new LossSurfaceView(),
    applySnapshot: (scene, snapshot, options) => {
      if (!(scene instanceof LossSurfaceView)) return;
      const enabled = options?.enabledSeriesIds;
      let trajectories = enabled
        ? snapshot.trajectories.filter((t) => enabled.has(t.id))
        : [...snapshot.trajectories];

      const baseline = options?.baselineSnapshot as OptimizerSnapshot | undefined;
      if (baseline?.kind === 'loss-surface') {
        for (const baseTraj of baseline.trajectories) {
          if (enabled && !enabled.has(baseTraj.id)) continue;
          const tailStart = Math.max(0, baseTraj.points.length - 3);
          trajectories.push({
            id: `baseline-${baseTraj.id}`,
            label: `A:${baseTraj.label}`,
            colorKey: 'frame',
            points: baseTraj.points.slice(tailStart),
            currentLoss: baseTraj.currentLoss,
            gradNorm: baseTraj.gradNorm,
          });
        }
      }

      const payload: LossSurfacePayload = {
        ...snapshot,
        trajectories,
      };
      scene.apply(payload);
    },
    summarize: (snapshot) => {
      const meanLoss =
        snapshot.trajectories.reduce((sum, t) => sum + t.currentLoss, 0) /
        Math.max(1, snapshot.trajectories.length);
      const best = snapshot.trajectories.reduce((a, b) =>
        b.currentLoss < a.currentLoss ? b : a,
      );
      return {
        step: snapshot.step,
        loss: meanLoss,
        primaryLabel: 'BEST MSE',
        primaryValue: `${best.label} ${best.currentLoss.toFixed(3)}`,
        secondaryLabel: '|∇|',
        secondaryValue: best.gradNorm.toFixed(3),
        converged: snapshot.converged,
        series: snapshot.trajectories.map((t) => ({
          id: t.id,
          label: t.label,
          colorKey: t.colorKey,
          value: t.currentLoss,
          extra: `|∇| ${t.gradNorm.toFixed(2)}`,
        })),
      };
    },
  };

  const logistic: AlgorithmEntry<LogisticSnapshot, AlgorithmDescriptor, LogisticEngine> = {
    descriptor: LOGISTIC_DESCRIPTOR,
    defaultStepsPerTick: 1,
    defaultStepIntervalSec: 0.125,
    createEngine: (seed, params) => {
      const mode = strParam(params, 'mode');
      const dataset = strParam(params, 'dataset');
      const learningRate = numParam(params, 'learningRate');
      const threshold = numParam(params, 'threshold');
      return new LogisticEngine({
        seed,
        ...(mode === 'binary' || mode === 'multiclass' ? { mode } : {}),
        ...(dataset === 'blobs' || dataset === 'moons' ? { dataset } : {}),
        ...(learningRate !== undefined ? { learningRate } : {}),
        ...(threshold !== undefined ? { threshold } : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.logLoss,
      primaryLabel: 'LOG LOSS',
      primaryValue: snapshot.logLoss.toFixed(4),
      secondaryLabel: 'ACCURACY',
      secondaryValue: `${(snapshot.accuracy * 100).toFixed(1)}%`,
      converged: snapshot.converged,
    }),
  };

  const clustering: AlgorithmEntry<ClusteringSnapshot, AlgorithmDescriptor, ClusteringEngine> = {
    descriptor: CLUSTERING_DESCRIPTOR,
    defaultStepsPerTick: 1,
    defaultStepIntervalSec: 0.5,
    createEngine: (seed, params) => {
      const algorithm = strParam(params, 'algorithm');
      const initMode = strParam(params, 'initMode');
      const regularization = numParam(params, 'regularization');
      return new ClusteringEngine({
        seed,
        algorithm: algorithm === 'kmeans' || algorithm === 'gmm' ? algorithm : 'gmm',
        initMode: initMode === 'kmeans++' || initMode === 'clustered' ? initMode : 'clustered',
        ...(regularization !== undefined ? { regularization } : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot);
    },
    summarize: (snapshot) => {
      const hasLl = Number.isFinite(snapshot.logLikelihood);
      const loss = hasLl ? -snapshot.logLikelihood : snapshot.inertia;
      return {
        step: snapshot.step,
        loss,
        primaryLabel: hasLl ? 'LOG-LIK' : 'INERTIA',
        primaryValue: (hasLl ? snapshot.logLikelihood : snapshot.inertia).toFixed(3),
        secondaryLabel: 'ENTROPY',
        secondaryValue: snapshot.responsibilityEntropy.toFixed(3),
        converged: snapshot.converged,
      };
    },
  };

  const pca: AlgorithmEntry<PcaSnapshot, AlgorithmDescriptor, PcaEngine> = {
    descriptor: PCA_DESCRIPTOR,
    defaultStepsPerTick: 1,
    defaultStepIntervalSec: 0.25,
    createEngine: (seed, params) => {
      const componentCount = numParam(params, 'componentCount');
      return new PcaEngine({
        seed,
        ...(componentCount !== undefined ? { componentCount: Math.round(componentCount) } : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.reconstructionError,
      primaryLabel: 'RECON ERR',
      primaryValue: snapshot.reconstructionError.toFixed(4),
      secondaryLabel: 'VAR K1',
      secondaryValue: `${((snapshot.explainedVarianceRatio[0] ?? 0) * 100).toFixed(1)}%`,
      converged: snapshot.converged,
    }),
  };

  const trees: AlgorithmEntry<TreeSnapshot, AlgorithmDescriptor, TreeEngine> = {
    descriptor: TREE_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const maxDepth = numParam(params, 'maxDepth');
      const treeCount = numParam(params, 'treeCount');
      const criterion = strParam(params, 'criterion');
      return new TreeEngine({
        seed,
        ...(maxDepth !== undefined ? { maxDepth: Math.round(maxDepth) } : {}),
        ...(treeCount !== undefined ? { treeCount: Math.round(treeCount) } : {}),
        ...(criterion === 'gini' || criterion === 'entropy' ? { criterion } : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot as PointCloudPayload);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: 1 - snapshot.accuracy,
      primaryLabel: 'ACCURACY',
      primaryValue: `${(snapshot.accuracy * 100).toFixed(1)}%`,
      secondaryLabel: 'LEAVES',
      secondaryValue: String(snapshot.leafCount),
    }),
  };

  const neighbors: AlgorithmEntry<NeighborSnapshot, AlgorithmDescriptor, NeighborEngine> = {
    descriptor: NEIGHBOR_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const k = numParam(params, 'k');
      const eps = numParam(params, 'eps');
      const minPts = numParam(params, 'minPts');
      const mode = strParam(params, 'mode');
      return new NeighborEngine({
        seed,
        ...(k !== undefined ? { k: Math.round(k) } : {}),
        ...(eps !== undefined ? { eps } : {}),
        ...(minPts !== undefined ? { minPts: Math.round(minPts) } : {}),
        ...(mode === 'knn' || mode === 'dbscan' ? { mode } : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot as PointCloudPayload);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: 1 - snapshot.accuracy,
      primaryLabel: 'ACCURACY',
      primaryValue: `${(snapshot.accuracy * 100).toFixed(1)}%`,
      secondaryLabel: 'CLUSTERS',
      secondaryValue: String(snapshot.clusterCount),
    }),
  };

  const svm: AlgorithmEntry<SvmSnapshot, AlgorithmDescriptor, SvmEngine> = {
    descriptor: SVM_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const c = numParam(params, 'c');
      const gamma = numParam(params, 'gamma');
      const kernel = strParam(params, 'kernel');
      return new SvmEngine({
        seed,
        ...(c !== undefined ? { c } : {}),
        ...(gamma !== undefined ? { gamma } : {}),
        ...(kernel === 'linear' || kernel === 'rbf' ? { kernel } : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot as PointCloudPayload);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.hingeLoss,
      primaryLabel: 'HINGE',
      primaryValue: snapshot.hingeLoss.toFixed(4),
      secondaryLabel: 'SVs',
      secondaryValue: `${snapshot.supportVectorCount} (${(snapshot.accuracy * 100).toFixed(0)}%)`,
    }),
  };

  const mlp: AlgorithmEntry<MlpSnapshot, AlgorithmDescriptor, MlpEngine> = {
    descriptor: MLP_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const learningRate = numParam(params, 'learningRate');
      const activation = strParam(params, 'activation');
      return new MlpEngine({
        seed,
        ...slotOptimizerParams(params),
        ...(learningRate !== undefined ? { learningRate } : {}),
        ...(activation === 'relu' || activation === 'tanh' || activation === 'gelu'
          ? { activation }
          : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot as PointCloudPayload);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.loss,
      primaryLabel: 'LOSS CE',
      primaryValue: snapshot.loss.toFixed(4),
      secondaryLabel: 'ACCURACY',
      secondaryValue: `${(snapshot.accuracy * 100).toFixed(1)}%`,
    }),
  };

  const cnn: AlgorithmEntry<CnnSnapshot, AlgorithmDescriptor, CnnEngine> = {
    descriptor: CNN_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const learningRate = numParam(params, 'learningRate');
      const activeFilter = numParam(params, 'activeFilter');
      return new CnnEngine({
        seed,
        ...slotOptimizerParams(params),
        ...(learningRate !== undefined ? { learningRate } : {}),
        ...(activeFilter !== undefined ? { activeFilter: Math.round(activeFilter) } : {}),
      });
    },
    createScene: () => new MatrixHeatmapView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof MatrixHeatmapView) scene.apply(snapshot as MatrixHeatmapPayload);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.loss,
      primaryLabel: 'LOSS CE',
      primaryValue: snapshot.loss.toFixed(4),
      secondaryLabel: 'ACCURACY',
      secondaryValue: `${(snapshot.accuracy * 100).toFixed(1)}%`,
    }),
  };

  const transformer: AlgorithmEntry<
    TransformerSnapshot,
    AlgorithmDescriptor,
    TransformerEngine
  > = {
    descriptor: TRANSFORMER_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const learningRate = numParam(params, 'learningRate');
      const activeHead = numParam(params, 'activeHead');
      const transformerCorpus = strParam(params, 'corpus');
      return new TransformerEngine({
        seed,
        ...(isCorpusId(transformerCorpus) ? { corpusId: transformerCorpus } : {}),
        ...slotOptimizerParams(params),
        ...(learningRate !== undefined ? { learningRate } : {}),
        ...(activeHead !== undefined ? { activeHead: Math.round(activeHead) } : {}),
      });
    },
    createScene: (engine) => {
      const pipeline = new CompositePipelineScene(new AttentionArcView());
      pipeline.mountSlot('corpus', new CorpusStationView({ contextSize: engine.blockSize }), 1.0);
      pipeline.mountSlot('output', new SoftmaxOutputView(engine.vocab.tokens), 1.0);
      return pipeline;
    },
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof CompositePipelineScene) {
        const core = scene.getSlotFixture('core');
        if (core instanceof AttentionArcView) core.apply(snapshot as AttentionArcPayload);
        const station = scene.getSlotFixture('corpus');
        if (station instanceof CorpusStationView) {
          station.apply({
            step: snapshot.step,
            corpusText: snapshot.corpus.text,
            corpusPosition: snapshot.corpus.position,
            corpusLabel: snapshot.corpus.label,
            sample: snapshot.sample,
          });
        }
        const out = scene.getSlotFixture('output');
        if (out instanceof SoftmaxOutputView) {
          out.apply({ probabilities: snapshot.outputProbs, targetIndex: snapshot.targetIndex });
        }
      } else if (scene instanceof AttentionArcView) {
        scene.apply(snapshot as AttentionArcPayload);
      }
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.loss,
      primaryLabel: 'LOSS CE',
      primaryValue: snapshot.loss.toFixed(4),
      secondaryLabel: 'PPL',
      secondaryValue: snapshot.perplexity.toFixed(2),
      prediction: snapshot.prediction,
      sample: snapshot.sample,
    }),
  };

  const vae: AlgorithmEntry<VaeSnapshot, AlgorithmDescriptor, VaeEngine> = {
    descriptor: VAE_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const learningRate = numParam(params, 'learningRate');
      const beta = numParam(params, 'beta');
      const mode = strParam(params, 'mode');
      return new VaeEngine({
        seed,
        ...slotOptimizerParams(params),
        ...(learningRate !== undefined ? { learningRate } : {}),
        ...(beta !== undefined ? { beta } : {}),
        ...(mode === 'autoencoder' || mode === 'vae' ? { mode } : {}),
      });
    },
    createScene: () => new PointCloudView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof PointCloudView) scene.apply(snapshot as PointCloudPayload);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.totalLoss,
      primaryLabel: 'TOTAL LOSS',
      primaryValue: snapshot.totalLoss.toFixed(4),
      secondaryLabel: 'KL / RECON',
      secondaryValue: `${snapshot.klLoss.toFixed(3)} / ${snapshot.reconLoss.toFixed(3)}`,
    }),
  };

  const gridworld: AlgorithmEntry<GridWorldSnapshot, AlgorithmDescriptor, GridWorldEngine> = {
    descriptor: GRIDWORLD_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const algorithm = strParam(params, 'algorithm');
      const gamma = numParam(params, 'gamma');
      const alpha = numParam(params, 'alpha');
      const epsilon = numParam(params, 'epsilon');
      return new GridWorldEngine({
        seed,
        ...(algorithm === 'value-iteration' || algorithm === 'q-learning' || algorithm === 'td0'
          ? { algorithm }
          : {}),
        ...(gamma !== undefined ? { gamma } : {}),
        ...(alpha !== undefined ? { alpha } : {}),
        ...(epsilon !== undefined ? { epsilon } : {}),
      });
    },
    createScene: () => new GridWorldView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof GridWorldView) scene.apply(snapshot as GridWorldPayload);
    },
    summarize: (snapshot) => ({
      step: snapshot.step,
      loss: snapshot.bellmanDelta,
      primaryLabel: 'BELLMAN Δ',
      primaryValue: snapshot.bellmanDelta.toFixed(4),
      secondaryLabel: 'RETURN',
      secondaryValue: snapshot.episodeReturn.toFixed(2),
    }),
  };

  const bandits: AlgorithmEntry<BanditSnapshot, AlgorithmDescriptor, BanditEngine> = {
    descriptor: BANDIT_DESCRIPTOR,
    defaultStepsPerTick: 1,
    createEngine: (seed, params) => {
      const activeStrategy = strParam(params, 'activeStrategy');
      const epsilon = numParam(params, 'epsilon');
      const ucbC = numParam(params, 'ucbC');
      const showAll = boolParam(params, 'showAll');
      void showAll;
      return new BanditEngine({
        seed,
        ...(activeStrategy === 'thompson' ||
        activeStrategy === 'ucb1' ||
        activeStrategy === 'epsilon-greedy'
          ? { activeStrategy }
          : {}),
        ...(epsilon !== undefined ? { epsilon } : {}),
        ...(ucbC !== undefined ? { ucbC } : {}),
      });
    },
    createScene: () => new MatrixHeatmapView(),
    applySnapshot: (scene, snapshot) => {
      if (scene instanceof MatrixHeatmapView) scene.apply(snapshot as MatrixHeatmapPayload);
    },
    summarize: (snapshot) => {
      const active =
        snapshot.strategies.find((s) => s.strategy === snapshot.activeStrategy) ??
        snapshot.strategies[0];
      return {
        step: snapshot.step,
        loss: active?.averageRegret ?? 0,
        primaryLabel: 'AVG REGRET',
        primaryValue: (active?.averageRegret ?? 0).toFixed(4),
        secondaryLabel: 'OPT PULL',
        secondaryValue: `${((active?.optimalPullRate ?? 0) * 100).toFixed(1)}%`,
        series: snapshot.strategies.map((s) => ({
          id: s.strategy,
          label: s.strategy.toUpperCase(),
          colorKey: BANDIT_COLORS[s.strategy] ?? 'phosphor',
          value: s.averageRegret,
          extra: `OPT ${(s.optimalPullRate * 100).toFixed(0)}%`,
        })),
      };
    },
  };

  return [
    charMlp as AlgorithmEntry,
    optimizers as AlgorithmEntry,
    logistic as AlgorithmEntry,
    clustering as AlgorithmEntry,
    pca as AlgorithmEntry,
    trees as AlgorithmEntry,
    neighbors as AlgorithmEntry,
    svm as AlgorithmEntry,
    mlp as AlgorithmEntry,
    cnn as AlgorithmEntry,
    transformer as AlgorithmEntry,
    vae as AlgorithmEntry,
    gridworld as AlgorithmEntry,
    bandits as AlgorithmEntry,
  ];
}

/**
 * Central catalog mapping every Wave 0–4 `AlgorithmDescriptor` to its pure
 * simulation engine, isolated 3D `VisualizationScene`, and telemetry summarizer.
 */
export class AlgorithmRegistry {
  private readonly entries = new Map<string, AlgorithmEntry>();

  constructor(initialEntries: readonly AlgorithmEntry[] = createBuiltInEntries()) {
    for (const entry of initialEntries) {
      this.entries.set(entry.descriptor.id, entry);
    }
  }

  listDescriptors(): readonly AlgorithmDescriptor[] {
    return Array.from(this.entries.values(), (entry) => entry.descriptor);
  }

  has(id: string): boolean {
    return this.entries.has(id);
  }

  get(id: string): AlgorithmEntry {
    const entry = this.entries.get(id);
    if (!entry) throw new Error(`Unknown algorithm id "${id}"`);
    return entry;
  }

  getOrDefault(id: string | null | undefined, fallbackId = 'char-mlp'): AlgorithmEntry {
    if (id && this.entries.has(id)) return this.entries.get(id)!;
    return this.get(fallbackId);
  }
}
