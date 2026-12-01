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
