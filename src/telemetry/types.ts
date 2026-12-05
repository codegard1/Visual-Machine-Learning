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
  /** Optional embedding table metadata for the upstream context lookup stage. */
  readonly embedding?: EmbeddingDescriptor;
}

export interface EmbeddingDescriptor {
  readonly layerId: string;
  readonly contextSize: number;
  readonly embedDim: number;
  readonly vocabSize: number;
}

export interface LayerDescriptor {
  readonly id: string;
  readonly label: string;
  readonly size: number;
  /** Semantic role, used for colouring/legend. */
  readonly kind: 'input' | 'hidden' | 'output';
  /** Optional explicit grid rows/columns (overrides square auto-layout when rows * cols === size). */
  readonly rows?: number;
  readonly cols?: number;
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

export interface EmbeddingTelemetry {
  /** Token indices for each context slot (length === contextSize). */
  readonly contextIndices: readonly number[];
  /** Copy of row-major V x E embedding lookup table C. */
  readonly table: Float32Array;
  /** Max |C| across `table` for consistent normalization. */
  readonly maxAbs: number;
  /** Pre-update V x E embedding table C captured right before the last SGD step. */
  readonly tableBefore?: Float32Array;
  /** Signed per-cell SGD update delta (C_after - C_before = -lr * dC), length V x E. */
  readonly tableDelta?: Float32Array;
  /** Max |tableDelta| across the table for normalizing backprop visual intensity. */
  readonly maxDeltaAbs?: number;
  /** Surrounding corpus snippet for the floating ticker. */
  readonly snippet: string;
  /** Start index of the active context substring within `snippet`. */
  readonly snippetContextStart: number;
  /** Length of the active context substring within `snippet`. */
  readonly snippetContextLength: number;
  /** Full active corpus text reference for the continuous scrolling corpus column fixture. */
  readonly corpusText?: string;
  /** Target character index within `corpusText` (context spans `[pos - contextSize, pos)`). */
  readonly corpusPosition?: number;
  /** Display label of the active corpus (e.g. `CAD-1 Manual`). */
  readonly corpusLabel?: string;
}

export interface LayerMathTelemetry {
  /** Pre-activation z1 = x·W1 + b1 before tanh (length H). */
  readonly hiddenPreAct: Float32Array;
  /** Hidden layer bias b1 (length H). */
  readonly hiddenBias: Float32Array;
  /** Raw pre-softmax logits z2 = h·W2 + b2 (length V). */
  readonly logits: Float32Array;
  /** Output layer bias b2 (length V). */
  readonly outputBias: Float32Array;
  /** Max logit subtracted for numerical stability in exp(z - logitMax). */
  readonly logitMax: number;
  /** Partition sum Z = Σ exp(z_k - logitMax). */
  readonly expSum: number;
  /** Ground-truth target token index in `topology.vocab`. */
  readonly targetIndex: number;
}

export type NetworkInspectionTarget =
  | { readonly kind: 'embedding'; readonly index: number }
  | { readonly kind: 'hidden'; readonly index: number }
  | { readonly kind: 'output'; readonly index: number };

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
  /** Optional embedding lookup state for the upstream context pipeline. */
  readonly embedding?: EmbeddingTelemetry;
  /** Optional exact pre-activation, bias, and logit telemetry for math fixture inspectors. */
  readonly layerMath?: LayerMathTelemetry;
}

/** Run-state of the training loop, mirrored to the HUD. */
export interface TrainingStatus {
  readonly running: boolean;
  readonly learningRate: number;
  readonly stepsPerTick: number;
  /** Time-paced slow-mo interval in seconds between single steps (`0` = frame-paced). */
  readonly stepIntervalSec?: number;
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

// ---------------------------------------------------------------------------
// Multi-algorithm & visualization isolation contracts (Epic 1 / #3)
// ---------------------------------------------------------------------------

export type AlgorithmWave = 0 | 1 | 2 | 3 | 4;

export type AlgorithmCategory =
  | 'language'
  | 'optimization'
  | 'classification'
  | 'clustering'
  | 'dimensionality'
  | 'reinforcement';

export type VisualizationKind =
  | 'network'
  | 'loss-surface'
  | 'point-cloud'
  | 'attention-arc'
  | 'matrix-heatmap'
  | 'gridworld';

export type HyperparameterSpec =
  | {
      readonly kind: 'number';
      readonly key: string;
      readonly label: string;
      readonly min: number;
      readonly max: number;
      readonly step: number;
      readonly defaultValue: number;
      readonly logScale?: boolean;
    }
  | {
      readonly kind: 'select';
      readonly key: string;
      readonly label: string;
      readonly options: readonly { readonly value: string; readonly label: string }[];
      readonly defaultValue: string;
    }
  | {
      readonly kind: 'boolean';
      readonly key: string;
      readonly label: string;
      readonly defaultValue: boolean;
    };

export type HyperparameterValue = number | string | boolean;

export interface AlgorithmDescriptor {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly wave: AlgorithmWave;
  readonly category: AlgorithmCategory;
  readonly description: string;
  readonly supportedViews: readonly VisualizationKind[];
  readonly hyperparameters: readonly HyperparameterSpec[];
  readonly defaultHyperparams: Readonly<Record<string, HyperparameterValue>>;
}

export type PaletteColorKey = 'phosphor' | 'amber' | 'cyan' | 'magenta' | 'frame' | 'dim';

export interface NetworkPayload {
  readonly kind: 'network';
  readonly topology: NetworkTopology;
  readonly snapshot: TrainingSnapshot;
}

export interface OptimizerTrajectory {
  readonly id: string;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
  /** Packed (x, y, z) trajectory vertices in world coordinates. */
  readonly points: Float32Array;
  readonly currentLoss: number;
  readonly gradNorm: number;
  /** Last parameter step vector [dx, dz] in surface coordinates. */
  readonly velocity?: readonly [number, number];
  /** Current gradient vector [gx, gz] at the head position. */
  readonly gradient?: readonly [number, number];
}

export interface LossSurfacePayload {
  readonly kind: 'loss-surface';
  readonly step: number;
  readonly gridWidth: number;
  readonly gridDepth: number;
  readonly xRange: readonly [number, number];
  readonly zRange: readonly [number, number];
  /** Row-major (gridDepth x gridWidth) surface heights. */
  readonly heights: Float32Array;
  readonly trajectories: readonly OptimizerTrajectory[];
  /** Optional height compression mode (defaults to 'linear'). */
  readonly heightScale?: 'linear' | 'log';
}

export interface EllipsoidDescriptor {
  readonly center: readonly [number, number, number];
  readonly axes: readonly [number, number, number];
  readonly colorKey: PaletteColorKey;
  /** Optional covariance orientation angle in radians on the XZ plane. */
  readonly rotationY?: number;
}

export interface DecisionPlaneDescriptor {
  readonly normal: readonly [number, number, number];
  readonly offset: number;
  readonly colorKey?: PaletteColorKey;
}

export interface DecisionGridDescriptor {
  readonly width: number;
  readonly depth: number;
  readonly xRange: readonly [number, number];
  readonly zRange: readonly [number, number];
  readonly classes: Int32Array;
  readonly confidences: Float32Array;
}

export interface PointCloudPayload {
  readonly kind: 'point-cloud';
  readonly step: number;
  /** Packed (x, y, z) coordinates for N points. */
  readonly positions: Float32Array;
  /** Integer class/cluster label per point (length N; -1 for noise). */
  readonly labels: Int32Array;
  readonly highlighted?: readonly number[];
  /** Packed (x, y, z) centroid coordinates for K clusters. */
  readonly centroids?: Float32Array;
  /** Cluster index per point for centroid tether lines. */
  readonly assignments?: Int32Array;
  /** Packed (x, y, z) principal direction vectors from origin. */
  readonly eigenvectors?: Float32Array;
  /** Per-eigenvector display lengths, keeping `eigenvectors` unit-length. */
  readonly eigenvectorLengths?: Float32Array;
  /** Packed (x, y, z) orthogonal projection targets for each point. */
  readonly projectionTargets?: Float32Array;
  /** Per-point assignment confidence in [0, 1] for tether modulation. */
  readonly assignmentConfidences?: Float32Array;
  /** Packed (x, y, z) trajectory vertices for each cluster centroid. */
  readonly centroidTrails?: readonly Float32Array[];
  /** Optional short string labels per point (rendered when point count <= 40). */
  readonly pointLabels?: readonly string[];
  readonly planeNormal?: readonly [number, number, number];
  readonly planeOffset?: number;
  readonly decisionPlanes?: readonly DecisionPlaneDescriptor[];
  readonly decisionGrid?: DecisionGridDescriptor;
  readonly ellipsoids?: readonly EllipsoidDescriptor[];
}

export interface AttentionArcPayload {
  readonly kind: 'attention-arc';
  readonly step: number;
  readonly tokens: readonly string[];
  readonly headCount: number;
  readonly activeHead: number;
  /** Packed (headCount x tokens.length x tokens.length) row-major attention weights. */
  readonly weights: Float32Array;
}

export interface MatrixHeatmapPayload {
  readonly kind: 'matrix-heatmap';
  readonly step: number;
  readonly label: string;
  readonly rows: number;
  readonly cols: number;
  /** Row-major (rows x cols) matrix values. */
  readonly values: Float32Array;
  readonly rowLabels?: readonly string[];
  readonly colLabels?: readonly string[];
}

export interface GridWorldPayload {
  readonly kind: 'gridworld';
  readonly step: number;
  readonly rows: number;
  readonly cols: number;
  /** Row-major (rows x cols) state values V(s). */
  readonly values: Float32Array;
  /** Row-major (rows x cols) greedy action index: 0=N, 1=E, 2=S, 3=W, -1=none. */
  readonly policy: Int8Array;
  /** Row-major (rows x cols) wall flags (1=wall, 0=open). */
  readonly walls: Uint8Array;
  readonly goalIndex: number;
  /** Ordered sequence of visited cell indices in the current episode trace. */
  readonly agentPath: readonly number[];
}

export type VisualizationPayload =
  | NetworkPayload
  | LossSurfacePayload
  | PointCloudPayload
  | AttentionArcPayload
  | MatrixHeatmapPayload
  | GridWorldPayload;
