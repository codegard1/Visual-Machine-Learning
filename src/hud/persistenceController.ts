import type { AlgorithmWeights, TrainingLoop } from '../model';
import {
  parseExportedRunPayload,
  type CheckpointRecord,
  type ExportedRunPayload,
  type RuntimeStorage,
  type TrainingRunConfig,
  type TrainingRunRecord,
} from '../storage';
import type { TokenProbability, TrainingSnapshot } from '../telemetry/types';
import { RunScrubber } from './runScrubber';

export interface PersistableRunMetadata {
  readonly algorithmId: string;
  readonly namePrefix: string;
  readonly corpusName: string;
  readonly vocabSize: number;
  readonly config: TrainingRunConfig;
}

export interface PersistableCheckpoint {
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context: string;
  readonly topPredictions: readonly TokenProbability[];
  readonly weights: AlgorithmWeights;
}

export interface PersistableSimulation {
  readonly currentStep: number;
  pause(): void;
  getRunMetadata(): PersistableRunMetadata;
  captureCheckpoint(): PersistableCheckpoint;
  restoreCheckpoint(
    checkpoint: {
      readonly step: number;
      readonly loss: number;
      readonly learningRate: number;
      readonly context?: string;
      readonly weights: AlgorithmWeights;
    },
    lossHistory?: readonly number[],
  ): void;
  selectAlgorithm?(algorithmId: string): void;
}

export interface PersistenceControllerOptions {
  readonly storage: RuntimeStorage;
  readonly loop?: TrainingLoop;
  readonly simulation?: PersistableSimulation;
  readonly root: HTMLElement;
  readonly autoSaveEvery?: number;
  readonly onCheckpointApplied?: () => void;
  readonly onCheckpointsChanged?: (
    checkpoints: readonly CheckpointRecord[],
    activeIndex: number,
  ) => void;
  readonly downloadUrl?: (url: string, filename: string) => void;
  readonly downloadBlob?: (json: string, filename: string) => void;
}

function adaptTrainingLoop(loop: TrainingLoop): PersistableSimulation {
  return {
    get currentStep() {
      return loop.currentTrainer.step;
    },
    pause: () => loop.pause(),
    getRunMetadata: () => ({
      algorithmId: 'char-mlp',
      namePrefix: 'char-mlp',
      corpusName: 'default',
      vocabSize: loop.currentTrainer.vocab.size,
      config: { ...loop.currentTrainer.config, algorithmId: 'char-mlp' },
    }),
    captureCheckpoint: () => {
      const snap = loop.currentTrainer.snapshot();
      return {
        step: snap.step,
        loss: snap.loss,
        learningRate: snap.learningRate,
        context: snap.prediction.context,
        topPredictions: snap.prediction.topK,
        weights: loop.getWeights(),
      };
    },
    restoreCheckpoint: (checkpoint, lossHistory) => {
      loop.restoreCheckpoint(checkpoint, lossHistory);
    },
  };
}

/**
 * Mediates between `RuntimeStorage` (`/api/*` SQLite or in-memory fallback),
 * a `PersistableSimulation` (or `TrainingLoop`), and the `RunScrubber` HUD widget
 * for checkpoint persistence, timeline scrubbing, JSON export download, and
 * file/drag-and-drop JSON import.
 */
export class PersistenceController {
  private storage: RuntimeStorage;
  private readonly simulation: PersistableSimulation;
  private readonly scrubber: RunScrubber;
  private readonly onCheckpointApplied?: () => void;
  private readonly onCheckpointsChanged?: (
    checkpoints: readonly CheckpointRecord[],
    activeIndex: number,
  ) => void;
  private readonly downloadUrl: (url: string, filename: string) => void;
  private readonly downloadBlob: (json: string, filename: string) => void;

  private runs: TrainingRunRecord[] = [];
  private activeRunId: string | null = null;
  private checkpoints: CheckpointRecord[] = [];
  private activeIndex = 0;
  private liveMode = true;
  private autoSaveEvery: number;
  private lastAutoSavedStep = 0;
  private saveInFlight: Promise<CheckpointRecord | null> | null = null;
  private statusMessage = 'READY';
  private statusError = false;
  private disposed = false;

  constructor(options: PersistenceControllerOptions) {
    this.storage = options.storage;
    if (options.simulation) {
      this.simulation = options.simulation;
    } else if (options.loop) {
      this.simulation = adaptTrainingLoop(options.loop);
    } else {
      throw new Error('PersistenceController requires either simulation or loop');
    }
    this.autoSaveEvery = options.autoSaveEvery ?? 50;
    this.onCheckpointApplied = options.onCheckpointApplied;
    this.onCheckpointsChanged = options.onCheckpointsChanged;
    this.downloadUrl = options.downloadUrl ?? defaultDownloadUrl;
    this.downloadBlob = options.downloadBlob ?? defaultDownloadBlob;

    this.scrubber = new RunScrubber(options.root, {
      onSelectRun: (runId) => {
        void this.selectRun(runId);
      },
      onScrubIndex: (index) => {
        this.scrubToIndex(index);
      },
      onSaveCheckpoint: () => {
        void this.saveCurrentCheckpoint();
      },
      onExportJson: () => {
        void this.exportActiveRun();
      },
      onImportJson: () => {
        // Handled natively via onImportFile file picker + drag-and-drop.
      },
      onAutoSaveChange: (every) => {
        this.setAutoSaveEvery(every);
      },
      onImportFile: (file) => {
        void this.importJsonFile(file);
      },
    });

    this.render();
  }

  async init(): Promise<void> {
    try {
      this.runs = await this.storage.listRuns();
      this.setStatus(
        this.runs.length > 0 ? `${this.runs.length} SAVED RUN(S)` : 'READY',
        false,
      );
    } catch (err) {
      this.setStatus(errorMessage(err), true);
    }
  }

  /**
   * Switches backing storage (e.g. once `/api/health` finishes probing at startup)
   * and reloads persisted runs when no local run has been recorded yet.
   */
  async setStorage(nextStorage: RuntimeStorage): Promise<void> {
    if (this.disposed) return;
    if (this.activeRunId === null) {
      this.storage = nextStorage;
      await this.init();
    }
  }

  onLiveSnapshot(snapshot: Pick<TrainingSnapshot, 'step'>): void {
    if (
      this.disposed ||
      !this.liveMode ||
      this.autoSaveEvery <= 0 ||
      snapshot.step <= 0 ||
      this.saveInFlight !== null ||
      snapshot.step - this.lastAutoSavedStep < this.autoSaveEvery
    ) {
      return;
    }
    this.lastAutoSavedStep = snapshot.step;
    void this.saveCurrentCheckpoint();
  }

  async saveCurrentCheckpoint(): Promise<CheckpointRecord | null> {
    if (this.saveInFlight) return this.saveInFlight;
    this.saveInFlight = this.doSaveCheckpoint().finally(() => {
      this.saveInFlight = null;
    });
    return this.saveInFlight;
  }

  async selectRun(runId: string): Promise<void> {
    this.simulation.pause();
    try {
      const [runRecord, loaded] = await Promise.all([
        this.storage.getRun(runId),
        this.storage.listCheckpoints(runId),
      ]);
      if (this.disposed) return;

      const algId = runRecord?.config?.algorithmId;
      if (typeof algId === 'string') {
        this.simulation.selectAlgorithm?.(algId);
      }

      this.activeRunId = runId;
      this.checkpoints = loaded;
      this.liveMode = false;

      if (loaded.length === 0) {
        this.activeIndex = 0;
        this.setStatus('RUN HAS 0 CHECKPOINTS', false);
        return;
      }

      const targetIndex = loaded.length - 1;
      this.applyCheckpointAtIndex(targetIndex);
      this.setStatus(`LOADED STEP ${loaded[targetIndex].step}`, false);
    } catch (err) {
      this.setStatus(errorMessage(err), true);
    }
  }

  scrubToIndex(index: number): void {
    if (this.checkpoints.length === 0) return;
    this.simulation.pause();
    const clamped = Math.max(0, Math.min(this.checkpoints.length - 1, Math.trunc(index)));
    this.liveMode = false;
    this.applyCheckpointAtIndex(clamped);
    this.setStatus(`REPLAY STEP ${this.checkpoints[clamped].step}`, false);
  }

  async exportActiveRun(): Promise<ExportedRunPayload | null> {
    try {
      if (this.checkpoints.length === 0) {
        const saved = await this.saveCurrentCheckpoint();
        if (!saved) return null;
      }
      const runId = this.activeRunId;
      if (!runId) return null;

      const filename = `run-${safeFilePart(runId)}.json`;
      const downloadUrl = this.storage.getExportDownloadUrl(runId);
      if (downloadUrl !== null) {
        this.downloadUrl(downloadUrl, filename);
        this.setStatus(`EXPORTED ${filename}`, false);
        return null;
      }

      const payload = await this.storage.exportRun(runId);
      this.downloadBlob(JSON.stringify(payload, null, 2), filename);
      this.setStatus(`EXPORTED ${filename}`, false);
      return payload;
    } catch (err) {
      this.setStatus(errorMessage(err), true);
      return null;
    }
  }

  async importJsonFile(file: File): Promise<TrainingRunRecord | null> {
    try {
      const text = await file.text();
      return await this.importJsonText(text);
    } catch (err) {
      this.setStatus(errorMessage(err), true);
      return null;
    }
  }

  async importJsonText(text: string): Promise<TrainingRunRecord | null> {
    this.simulation.pause();
    try {
      const parsed = parseExportedRunPayload(text);
      const latestRuns = await this.storage.listRuns();
      const existingIds = new Set(latestRuns.map((r) => r.id));
      const importOptions = existingIds.has(parsed.run.id)
        ? {
            newRunId: `${parsed.run.id}-import-${Date.now().toString(36)}`,
            newName: `${parsed.run.name} (imported)`,
          }
        : undefined;

      const imported = await this.storage.importRun(parsed, importOptions);
      if (this.disposed) return imported;
      this.runs = await this.storage.listRuns();
      await this.selectRun(imported.id);
      this.setStatus(`IMPORTED ${imported.name}`, false);
      return imported;
    } catch (err) {
      this.setStatus(errorMessage(err), true);
      return null;
    }
  }

  notifyResumed(): void {
    if (!this.liveMode) {
      this.liveMode = true;
      this.lastAutoSavedStep = this.simulation.currentStep;
      this.setStatus('RESUMED LIVE', false);
    }
  }

  notifyReset(): void {
    this.activeRunId = null;
    this.checkpoints = [];
    this.activeIndex = 0;
    this.lastAutoSavedStep = 0;
    this.liveMode = true;
    this.setStatus('NEW SESSION', false);
  }

  setAutoSaveEvery(every: number): void {
    this.autoSaveEvery = Number.isFinite(every) && every >= 0 ? Math.trunc(every) : 0;
    this.lastAutoSavedStep = this.simulation.currentStep;
    this.render();
  }

  getCheckpoints(): readonly CheckpointRecord[] {
    return this.checkpoints;
  }

  getActiveIndex(): number {
    return this.activeIndex;
  }

  getStateSummary(): {
    readonly backend: RuntimeStorage['backend'];
    readonly activeRunId: string | null;
    readonly checkpointCount: number;
    readonly activeIndex: number;
    readonly liveMode: boolean;
    readonly autoSaveEvery: number;
  } {
    return {
      backend: this.storage.backend,
      activeRunId: this.activeRunId,
      checkpointCount: this.checkpoints.length,
      activeIndex: this.activeIndex,
      liveMode: this.liveMode,
      autoSaveEvery: this.autoSaveEvery,
    };
  }

  dispose(): void {
    this.disposed = true;
    this.scrubber.dispose();
  }

  protected async ensureActiveRunId(): Promise<string> {
    if (this.activeRunId) return this.activeRunId;
    const meta = this.simulation.getRunMetadata();
    const timestamp = new Date().toISOString().slice(11, 19);
    const run = await this.storage.createRun({
      name: `${meta.namePrefix} ${timestamp}`,
      corpusName: meta.corpusName,
      vocabSize: meta.vocabSize,
      config: { ...meta.config, algorithmId: meta.algorithmId },
    });
    this.activeRunId = run.id;
    return run.id;
  }

  protected setStatus(message: string, isError: boolean): void {
    this.statusMessage = message;
    this.statusError = isError;
    this.render();
  }

  protected render(): void {
    if (this.disposed) return;
    const storageLabel = this.storage.backend === 'api' ? 'SQLITE' : 'MEM';
    this.scrubber.render({
      runs: this.runs.map((r) => ({ id: r.id, name: r.name })),
      activeRunId: this.activeRunId,
      checkpoints: this.checkpoints.map((c) => ({ step: c.step, loss: c.loss })),
      activeIndex: this.activeIndex,
      liveMode: this.liveMode,
      storageLabel,
      autoSaveEvery: this.autoSaveEvery,
      statusMessage: this.statusMessage,
      statusError: this.statusError,
    });
    this.onCheckpointsChanged?.(this.checkpoints, this.activeIndex);
  }

  protected applyCheckpointAtIndex(index: number): void {
    const cp = this.checkpoints[index];
    this.activeIndex = index;
    const historyPrefix = this.checkpoints.slice(0, index).map((c) => c.loss);
    this.simulation.restoreCheckpoint(
      {
        step: cp.step,
        loss: cp.loss,
        learningRate: cp.learningRate,
        context: cp.context,
        weights: cp.weights,
      },
      historyPrefix,
    );
    this.onCheckpointApplied?.();
  }

  private async doSaveCheckpoint(): Promise<CheckpointRecord | null> {
    try {
      const runId = await this.ensureActiveRunId();
      const cp = this.simulation.captureCheckpoint();

      const saved = await this.storage.saveCheckpoint({
        runId,
        step: cp.step,
        loss: cp.loss,
        learningRate: cp.learningRate,
        context: cp.context,
        topPredictions: cp.topPredictions,
        weights: cp.weights,
      });

      if (this.disposed) return saved;
      this.checkpoints = [...this.checkpoints, saved];
      this.activeIndex = this.checkpoints.length - 1;
      this.lastAutoSavedStep = saved.step;
      this.runs = await this.storage.listRuns();
      this.setStatus(`SAVED STEP ${saved.step}`, false);
      return saved;
    } catch (err) {
      this.setStatus(errorMessage(err), true);
      return null;
    }
  }
}

function safeFilePart(raw: string): string {
  return raw.replace(/[^a-zA-Z0-9._-]+/g, '_');
}

function defaultDownloadUrl(url: string, filename: string): void {
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.rel = 'noopener';
  document.body.appendChild(link);
  link.click();
  link.remove();
}

function defaultDownloadBlob(json: string, filename: string): void {
  const blob = new Blob([json], { type: 'application/json' });
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(objectUrl);
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
