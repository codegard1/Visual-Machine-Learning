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
  readonly stepIntervalSec: number;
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
  readonly stepIntervalSec?: number;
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
  #stepIntervalSec = 0;
  #stepElapsed = 0;
  #resets = 0;

  constructor(
    createEngine: (context: EngineCreationContext) => TEngine,
    options: SimulationLoopOptions<TSnapshot, TTopology, TEngine>,
  ) {
    this.#createEngine = createEngine;
    this.#baseSeed = options.seed;
    this.#hooks = options.hooks ?? {};
    this.#stepsPerTick = clampInt(options.stepsPerTick ?? 1, 1, MAX_STEPS_PER_TICK);
    this.#stepIntervalSec = clampInterval(options.stepIntervalSec ?? 0);
    if (this.#stepIntervalSec > 0) this.#stepsPerTick = 1;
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

  get stepIntervalSec(): number {
    return this.#stepIntervalSec;
  }

  play(): void {
    if (this.#running) return;
    this.#running = true;
    if (this.#stepIntervalSec > 0) {
      // Trigger the first slow-mo step immediately on play instead of waiting a full interval.
      this.#stepElapsed = this.#stepIntervalSec;
    }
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
    this.#stepIntervalSec = 0;
    this.#stepElapsed = 0;
    this.emitStatus();
  }

  setStepInterval(seconds: number): void {
    this.#stepIntervalSec = clampInterval(seconds);
    if (this.#stepIntervalSec > 0) this.#stepsPerTick = 1;
    this.#stepElapsed = 0;
    this.emitStatus();
  }

  setSpeed(stepsPerTick: number, stepIntervalSec = 0): void {
    const interval = clampInterval(stepIntervalSec);
    if (interval > 0) {
      this.#stepIntervalSec = interval;
      this.#stepsPerTick = 1;
    } else {
      this.#stepIntervalSec = 0;
      this.#stepsPerTick = clampInt(stepsPerTick, 1, MAX_STEPS_PER_TICK);
    }
    this.#stepElapsed = 0;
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
  tick(dt = 0): boolean {
    if (!this.#running) return false;
    if (this.#stepIntervalSec > 0) {
      this.#stepElapsed += Math.max(0, Number.isFinite(dt) ? dt : 0);
      if (this.#stepElapsed < this.#stepIntervalSec) return false;
      this.#stepElapsed = Math.min(
        this.#stepElapsed - this.#stepIntervalSec,
        this.#stepIntervalSec * 0.5,
      );
      this.#engine.trainStep();
      this.#hooks.onSnapshot?.(this.#engine.snapshot());
      return true;
    }
    for (let i = 0; i < this.#stepsPerTick; i++) this.#engine.trainStep();
    this.#hooks.onSnapshot?.(this.#engine.snapshot());
    return true;
  }

  private emitStatus(): void {
    this.#hooks.onStatus?.({
      running: this.#running,
      stepsPerTick: this.#stepsPerTick,
      stepIntervalSec: this.#stepIntervalSec,
      hyperparameters: this.#engine.getHyperparameters(),
    });
  }
}

function clampInt(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value)) return lo;
  return Math.min(hi, Math.max(lo, Math.round(value)));
}

function clampInterval(seconds: number): number {
  if (!Number.isFinite(seconds) || seconds <= 0) return 0;
  return Math.min(60, seconds);
}
