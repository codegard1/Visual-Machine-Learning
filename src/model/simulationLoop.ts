import type { HyperparameterValue } from '../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from './engine';

export const MAX_STEPS_PER_TICK = 64;

export interface EngineCreationContext {
  readonly seed: number;
  readonly hyperparameters: Readonly<Record<string, HyperparameterValue>>;
}

export interface SimulationStatus {
  readonly running: boolean;
  readonly stepsPerTick: number;
  readonly hyperparameters: Readonly<Record<string, HyperparameterValue>>;
}

export interface SimulationLoopHooks<
  TSnapshot,
  TTopology,
  TEngine extends AlgorithmEngine<TSnapshot, TTopology> = AlgorithmEngine<
    TSnapshot,
    TTopology
  >,
> {
  readonly onEngineChanged?: (
    engine: TEngine,
    reason: 'initial' | 'reset',
  ) => void;
  readonly onSnapshot?: (snapshot: TSnapshot) => void;
  readonly onStatus?: (status: SimulationStatus) => void;
  readonly onReset?: () => void;
}

export interface SimulationLoopOptions<
  TSnapshot,
  TTopology,
  TEngine extends AlgorithmEngine<TSnapshot, TTopology> = AlgorithmEngine<
    TSnapshot,
    TTopology
  >,
> {
  readonly seed: number;
  readonly stepsPerTick?: number;
  readonly hooks?: SimulationLoopHooks<TSnapshot, TTopology, TEngine>;
}

/**
 * Time-agnostic play / pause / step / reset scheduler for any pure engine.
 *
 * A deterministic fresh engine is constructed on reset, with the current
 * hyperparameters carried forward and a monotonically incremented seed.
 */
export class SimulationLoop<
  TSnapshot,
  TTopology,
  TEngine extends AlgorithmEngine<TSnapshot, TTopology> = AlgorithmEngine<
    TSnapshot,
    TTopology
  >,
> {
  readonly #createEngine: (context: EngineCreationContext) => TEngine;
  readonly #baseSeed: number;
  readonly #hooks: SimulationLoopHooks<TSnapshot, TTopology, TEngine>;

  #engine: TEngine;
  #running = false;
  #stepsPerTick: number;
  #resets = 0;

  constructor(
    createEngine: (context: EngineCreationContext) => TEngine,
    options: SimulationLoopOptions<TSnapshot, TTopology, TEngine>,
  ) {
    this.#createEngine = createEngine;
    this.#baseSeed = options.seed;
    this.#hooks = options.hooks ?? {};
    this.#stepsPerTick = clampInt(options.stepsPerTick ?? 1, 1, MAX_STEPS_PER_TICK);
    this.#engine = createEngine({ seed: options.seed, hyperparameters: {} });
    this.#hooks.onEngineChanged?.(this.#engine, 'initial');
    this.#hooks.onSnapshot?.(this.#engine.snapshot());
    this.emitStatus();
  }

  get isRunning(): boolean {
    return this.#running;
  }

  get currentEngine(): TEngine {
    return this.#engine;
  }

  get stepsPerTick(): number {
    return this.#stepsPerTick;
  }

  play(): void {
    if (this.#running) return;
    this.#running = true;
    this.emitStatus();
  }

  pause(): void {
    if (!this.#running) return;
    this.#running = false;
    this.emitStatus();
  }

  toggle(): void {
    if (this.#running) this.pause();
    else this.play();
  }

  /** Performs exactly one engine update (pausing first) and publishes it. */
  stepOnce(): void {
    this.pause();
    this.#engine.trainStep();
    this.#hooks.onSnapshot?.(this.#engine.snapshot());
  }

  reset(): void {
    const hyperparameters = this.#engine.getHyperparameters();
    this.#resets++;
    const seed = this.#baseSeed + this.#resets;
    const nextEngine = this.#createEngine({ seed, hyperparameters });

    this.#engine = nextEngine;
    this.#running = false;
    this.#hooks.onReset?.();
    this.#hooks.onEngineChanged?.(nextEngine, 'reset');
    this.#hooks.onSnapshot?.(nextEngine.snapshot());
    this.emitStatus();
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    this.#engine.setHyperparameter(key, value);
    this.emitStatus();
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return this.#engine.getHyperparameters();
  }

  setStepsPerTick(steps: number): void {
    this.#stepsPerTick = clampInt(steps, 1, MAX_STEPS_PER_TICK);
    this.emitStatus();
  }

  getWeights(): AlgorithmWeights {
    return this.#engine.getWeights();
  }

  loadWeights(weights: AlgorithmWeights): void {
    this.#engine.loadWeights(weights);
    this.#hooks.onSnapshot?.(this.#engine.snapshot());
  }

  /** Advances the engine and returns true when a new snapshot was published. */
  tick(): boolean {
    if (!this.#running) return false;
    for (let i = 0; i < this.#stepsPerTick; i++) this.#engine.trainStep();
    this.#hooks.onSnapshot?.(this.#engine.snapshot());
    return true;
  }

  private emitStatus(): void {
    this.#hooks.onStatus?.({
      running: this.#running,
      stepsPerTick: this.#stepsPerTick,
      hyperparameters: this.#engine.getHyperparameters(),
    });
  }
}

function clampInt(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value)) return lo;
  return Math.min(hi, Math.max(lo, Math.round(value)));
}
