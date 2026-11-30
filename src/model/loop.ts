import type { TelemetryStore } from '../telemetry/store';
import { Trainer, type TrainerConfig } from './trainer';

export const MIN_LEARNING_RATE = 0.001;
export const MAX_LEARNING_RATE = 2;
export const MAX_STEPS_PER_TICK = 64;

/**
 * Play / pause / step / reset controller around a `Trainer`.
 *
 * `tick()` is meant to be called once per animation frame; when running it
 * performs `stepsPerTick` SGD updates and publishes a single snapshot, so the
 * render rate is decoupled from the training rate.
 *
 * EXTENSION POINT (Antigravity): move the `Trainer` into a WebWorker and have
 * this class post messages instead of calling it directly.
 */
export class TrainingLoop {
  private trainer: Trainer;
  private running = false;
  private stepsPerTick: number;
  private resets = 0;
  private readonly baseConfig: Partial<TrainerConfig>;
  private readonly store: TelemetryStore;

  constructor(store: TelemetryStore, config: Partial<TrainerConfig> = {}, stepsPerTick = 2) {
    this.store = store;
    this.baseConfig = config;
    this.stepsPerTick = clampInt(stepsPerTick, 1, MAX_STEPS_PER_TICK);
    this.trainer = new Trainer(config);
    this.store.setTopology(this.trainer.topology());
    this.store.publish(this.trainer.snapshot());
    this.emitStatus();
  }

  get isRunning(): boolean {
    return this.running;
  }

  get currentTrainer(): Trainer {
    return this.trainer;
  }

  play(): void {
    if (this.running) return;
    this.running = true;
    this.emitStatus();
  }

  pause(): void {
    if (!this.running) return;
    this.running = false;
    this.emitStatus();
  }

  toggle(): void {
    if (this.running) this.pause();
    else this.play();
  }

  /** Performs exactly one SGD step (pausing first) and publishes it. */
  stepOnce(): void {
    this.pause();
    this.trainer.trainStep();
    this.store.publish(this.trainer.snapshot());
  }

  /** Re-initialises the model with a fresh seed, keeping the current learning rate. */
  reset(): void {
    const lr = this.trainer.learningRate;
    this.resets++;
    const seed = (this.baseConfig.seed ?? this.trainer.config.seed) + this.resets;
    this.trainer = new Trainer({ ...this.baseConfig, seed, learningRate: lr });
    this.running = false;
    this.store.reset();
    this.store.setTopology(this.trainer.topology());
    this.store.publish(this.trainer.snapshot());
    this.emitStatus();
  }

  setLearningRate(lr: number): void {
    if (!Number.isFinite(lr)) return;
    this.trainer.learningRate = Math.min(MAX_LEARNING_RATE, Math.max(MIN_LEARNING_RATE, lr));
    this.emitStatus();
  }

  setStepsPerTick(steps: number): void {
    this.stepsPerTick = clampInt(steps, 1, MAX_STEPS_PER_TICK);
    this.emitStatus();
  }

  /** Advance the loop; returns true if a new snapshot was published. */
  tick(): boolean {
    if (!this.running) return false;
    for (let i = 0; i < this.stepsPerTick; i++) this.trainer.trainStep();
    this.store.publish(this.trainer.snapshot());
    return true;
  }

  private emitStatus(): void {
    this.store.setStatus({
      running: this.running,
      learningRate: this.trainer.learningRate,
      stepsPerTick: this.stepsPerTick,
    });
  }
}

function clampInt(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.min(hi, Math.max(lo, Math.round(v)));
}
