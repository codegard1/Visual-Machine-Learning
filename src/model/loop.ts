import type { TelemetryStore } from '../telemetry/store';
import type { NetworkTopology, TrainingSnapshot } from '../telemetry/types';
import type { AlgorithmWeights } from './engine';
import { MAX_STEPS_PER_TICK, SimulationLoop } from './simulationLoop';
import {
  DEFAULT_TRAINER_CONFIG,
  Trainer,
  type TrainerCheckpointState,
  type TrainerConfig,
} from './trainer';

export const MIN_LEARNING_RATE = 0.001;
export const MAX_LEARNING_RATE = 2;
export { MAX_STEPS_PER_TICK };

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
  private readonly store: TelemetryStore;
  private readonly simulation: SimulationLoop<TrainingSnapshot, NetworkTopology, Trainer>;

  constructor(
    store: TelemetryStore,
    config: Partial<TrainerConfig> = {},
    stepsPerTick = 2,
    stepIntervalSec = 0,
  ) {
    this.store = store;
    this.simulation = new SimulationLoop<TrainingSnapshot, NetworkTopology, Trainer>(
      ({ seed, hyperparameters }) => {
        const learningRate =
          typeof hyperparameters.learningRate === 'number'
            ? hyperparameters.learningRate
            : config.learningRate;
        return new Trainer(
          learningRate === undefined
            ? { ...config, seed }
            : { ...config, seed, learningRate },
        );
      },
      {
        seed: config.seed ?? DEFAULT_TRAINER_CONFIG.seed,
        stepsPerTick,
        stepIntervalSec,
        hooks: {
          onEngineChanged: (engine) => store.setTopology(engine.topology()),
          onSnapshot: (snapshot) => store.publish(snapshot),
          onStatus: (status) => {
            const learningRate = status.hyperparameters.learningRate;
            store.setStatus({
              running: status.running,
              learningRate: typeof learningRate === 'number' ? learningRate : 0,
              stepsPerTick: status.stepsPerTick,
              stepIntervalSec: status.stepIntervalSec,
            });
          },
          onReset: () => store.reset(),
        },
      },
    );
  }

  get isRunning(): boolean {
    return this.simulation.isRunning;
  }

  get currentTrainer(): Trainer {
    return this.simulation.currentEngine;
  }

  play(): void {
    this.simulation.play();
  }

  pause(): void {
    this.simulation.pause();
  }

  toggle(): void {
    this.simulation.toggle();
  }

  /** Performs exactly one SGD step (pausing first) and publishes it. */
  stepOnce(): void {
    this.simulation.stepOnce();
  }

  /** Re-initialises the model with a fresh seed, keeping the current learning rate. */
  reset(): void {
    this.simulation.reset();
  }

  setLearningRate(lr: number): void {
    if (!Number.isFinite(lr)) return;
    this.simulation.setHyperparameter(
      'learningRate',
      Math.min(MAX_LEARNING_RATE, Math.max(MIN_LEARNING_RATE, lr)),
    );
  }

  setStepsPerTick(steps: number): void {
    this.simulation.setStepsPerTick(steps);
  }

  setStepInterval(seconds: number): void {
    this.simulation.setStepInterval(seconds);
  }

  setSpeed(stepsPerTick: number, stepIntervalSec = 0): void {
    this.simulation.setSpeed(stepsPerTick, stepIntervalSec);
  }

  getWeights(): AlgorithmWeights {
    return this.simulation.getWeights();
  }

  loadWeights(weights: AlgorithmWeights): void {
    this.simulation.loadWeights(weights);
  }

  /** Pauses training, restores a persisted checkpoint, and broadcasts the hydrated telemetry. */
  restoreCheckpoint(
    checkpoint: TrainerCheckpointState,
    lossHistory?: readonly number[],
  ): void {
    this.pause();
    this.currentTrainer.restoreCheckpoint(checkpoint);
    if (lossHistory) {
      this.store.setLossHistory(lossHistory);
    }
    this.store.setStatus({
      running: this.simulation.isRunning,
      learningRate: this.currentTrainer.learningRate,
      stepsPerTick: this.simulation.stepsPerTick,
      stepIntervalSec: this.simulation.stepIntervalSec,
    });
    this.store.publish(this.currentTrainer.snapshot());
  }

  /** Advance the loop; returns true if a new snapshot was published. */
  tick(dt = 0): boolean {
    return this.simulation.tick(dt);
  }
}
