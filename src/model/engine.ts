import type { HyperparameterValue } from '../telemetry/types';

/** Copy-safe model state used for algorithm checkpoints. */
export type AlgorithmWeights = Readonly<Record<string, Float32Array>>;

/**
 * Pure TypeScript simulation contract shared by all algorithm waves.
 *
 * Engines own their state and deterministic PRNG; schedulers only decide when
 * to advance them.
 */
export interface AlgorithmEngine<TSnapshot = unknown, TTopology = unknown> {
  readonly step: number;

  trainStep(): number;
  snapshot(): TSnapshot;
  topology(): TTopology;

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>>;
  setHyperparameter(key: string, value: HyperparameterValue): void;

  /** Returns independent arrays so callers cannot mutate live model state. */
  getWeights(): AlgorithmWeights;
  /** Hydrates all arrays with exact Float32 bit fidelity. */
  loadWeights(weights: AlgorithmWeights): void;
}

/**
 * Optional hook implemented by point-cloud engines so live baseline embeddings
 * or activations can replace their synthetic dataset as `char-mlp` trains.
 */
export interface BaselinePointCloudConsumer {
  setExternalCloud(
    positions3D: Float32Array,
    labels: Int32Array,
    tokenLabels?: readonly string[],
  ): void;
  clearExternalCloud(): void;
}

export function isBaselinePointCloudConsumer(
  engine: unknown,
): engine is BaselinePointCloudConsumer {
  return (
    typeof engine === 'object' &&
    engine !== null &&
    typeof (engine as Partial<BaselinePointCloudConsumer>).setExternalCloud === 'function' &&
    typeof (engine as Partial<BaselinePointCloudConsumer>).clearExternalCloud === 'function'
  );
}
