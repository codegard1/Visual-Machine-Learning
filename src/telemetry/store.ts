import type {
  NetworkTopology,
  TelemetryEvent,
  TelemetryState,
  TrainingSnapshot,
  TrainingStatus,
} from './types';

export type TelemetryListener = (event: TelemetryEvent, state: TelemetryState) => void;

const DEFAULT_STATUS: TrainingStatus = {
  running: false,
  learningRate: 0,
  stepsPerTick: 1,
  stepIntervalSec: 0,
};

/**
 * Minimal synchronous event/state store for training telemetry.
 *
 * Producers call `setTopology` / `publish` / `setStatus` / `reset`; consumers
 * `subscribe` and receive both the event and the resulting state.
 *
 * EXTENSION POINT (Antigravity): swap this for a reactive store or forward
 * events over a MessagePort/WebSocket to drive a remote dashboard.
 */
export class TelemetryStore {
  private readonly listeners = new Set<TelemetryListener>();
  private readonly history: number[] = [];
  private readonly historyLength: number;
  private topology: NetworkTopology | null = null;
  private latest: TrainingSnapshot | null = null;
  private status: TrainingStatus = DEFAULT_STATUS;

  constructor(historyLength = 600) {
    this.historyLength = historyLength;
  }

  getState(): TelemetryState {
    return {
      topology: this.topology,
      latest: this.latest,
      status: this.status,
      lossHistory: this.history,
    };
  }

  /** Subscribe to events. Returns an unsubscribe function. */
  subscribe(listener: TelemetryListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  setTopology(topology: NetworkTopology): void {
    this.topology = topology;
    this.emit({ type: 'topology', topology });
  }

  publish(snapshot: TrainingSnapshot): void {
    this.latest = snapshot;
    this.history.push(snapshot.loss);
    if (this.history.length > this.historyLength) {
      this.history.splice(0, this.history.length - this.historyLength);
    }
    this.emit({ type: 'snapshot', snapshot });
  }

  setStatus(status: TrainingStatus): void {
    this.status = status;
    this.emit({ type: 'status', status });
  }

  /** Clears snapshot and history (topology and status are preserved). */
  reset(): void {
    this.latest = null;
    this.history.length = 0;
    this.emit({ type: 'reset' });
  }

  /** Replaces buffered loss history (e.g. when scrubbing checkpoints). */
  setLossHistory(losses: readonly number[]): void {
    this.history.length = 0;
    const start = Math.max(0, losses.length - this.historyLength);
    for (let i = start; i < losses.length; i++) {
      this.history.push(losses[i]);
    }
  }

  private emit(event: TelemetryEvent): void {
    const state = this.getState();
    for (const listener of this.listeners) listener(event, state);
  }
}
