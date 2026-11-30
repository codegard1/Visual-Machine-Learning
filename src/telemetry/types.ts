/**
 * Telemetry contracts shared by the model, scene and HUD.
 *
 * These types are the only coupling between modules: the model *produces*
 * `TrainingSnapshot`s, the store *buffers/broadcasts* them, and the scene/HUD
 * *consume* them. Anything that can produce a snapshot (a WebWorker, a remote
 * trainer, a replay file...) can drive the visualization.
 *
 * EXTENSION POINT (Antigravity): add new optional fields here (e.g. gradient
 * norms, attention maps) and consumers can opt-in without breaking others.
 */

/** Static description of the network graph, used to lay out the 3D scene. */
export interface NetworkTopology {
  /** Ordered list of layers from input to output. */
  readonly layers: readonly LayerDescriptor[];
  /** Weight matrices connecting `layers[i]` to `layers[i + 1]`. */
  readonly connections: readonly ConnectionDescriptor[];
  /** Token vocabulary (index -> character). */
  readonly vocab: readonly string[];
}

export interface LayerDescriptor {
  readonly id: string;
  readonly label: string;
  readonly size: number;
  /** Semantic role, used for colouring/legend. */
  readonly kind: 'input' | 'hidden' | 'output';
}

export interface ConnectionDescriptor {
  readonly id: string;
  readonly fromLayer: string;
  readonly toLayer: string;
  /** Rows = fromLayer.size, cols = toLayer.size. */
  readonly rows: number;
  readonly cols: number;
}

/** Per-layer activations for the probe example of the current step. */
export interface LayerTelemetry {
  readonly id: string;
  /** Length === layer size. Values are raw activations (or probabilities for the output). */
  readonly activations: Float32Array;
}

/** Per-matrix weight statistics. */
export interface WeightTelemetry {
  readonly id: string;
  /** Row-major signed weights (rows x cols), a copy safe to keep. */
  readonly values: Float32Array;
  readonly meanAbs: number;
  readonly maxAbs: number;
}

export interface TokenProbability {
  readonly token: string;
  readonly index: number;
  readonly probability: number;
}

/** Next-token prediction made on the probe example. */
export interface PredictionTelemetry {
  /** Context characters fed to the model. */
  readonly context: string;
  /** Ground-truth next character. */
  readonly target: string;
  /** Probability assigned to the ground-truth character. */
  readonly targetProbability: number;
  /** Top-k softmax probabilities, sorted descending. */
  readonly topK: readonly TokenProbability[];
}

/** Everything a consumer needs to render one training step. */
export interface TrainingSnapshot {
  readonly step: number;
  /** Mean cross-entropy loss (nats) of the last minibatch. */
  readonly loss: number;
  /** Exponential moving average of `loss`. */
  readonly smoothedLoss: number;
  readonly learningRate: number;
  readonly batchSize: number;
  readonly layers: readonly LayerTelemetry[];
  readonly weights: readonly WeightTelemetry[];
  readonly prediction: PredictionTelemetry;
  /** A short sampled continuation, refreshed periodically. */
  readonly sample: string;
}

/** Run-state of the training loop, mirrored to the HUD. */
export interface TrainingStatus {
  readonly running: boolean;
  readonly learningRate: number;
  readonly stepsPerTick: number;
}

/** Aggregate state held by the telemetry store. */
export interface TelemetryState {
  readonly topology: NetworkTopology | null;
  readonly latest: TrainingSnapshot | null;
  readonly status: TrainingStatus;
  /** Loss history (oldest first), capped at the store's history length. */
  readonly lossHistory: readonly number[];
}

/** Events emitted by the store. */
export type TelemetryEvent =
  | { readonly type: 'topology'; readonly topology: NetworkTopology }
  | { readonly type: 'snapshot'; readonly snapshot: TrainingSnapshot }
  | { readonly type: 'status'; readonly status: TrainingStatus }
  | { readonly type: 'reset' };
