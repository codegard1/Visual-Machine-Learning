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

export interface PersistenceControllerOptions {
  readonly storage: RuntimeStorage;
  /** Optional startup storage probe (e.g. `probeStorageBackend()`) awaited before reads/writes. */
  readonly storagePromise?: Promise<RuntimeStorage>;
  readonly loop: TrainingLoop;
  readonly root: HTMLElement;
  readonly autoSaveEvery?: number;
  readonly onCheckpointApplied?: () => void;
  readonly downloadUrl?: (url: string, filename: string) => void;
  readonly downloadBlob?: (json: string, filename: string) => void;
}

interface CapturedSaveState {
  readonly corpusName: string;
  readonly vocabSize: number;
  readonly config: TrainingRunConfig;
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context: string;
  readonly topPredictions: readonly TokenProbability[];
  readonly weights: AlgorithmWeights;
}

/**
 * Mediates between `RuntimeStorage` (`/api/*` SQLite or in-memory fallback),
 * `TrainingLoop`, and the `RunScrubber` HUD widget for checkpoint persistence,
 * timeline scrubbing, JSON export download, and file/drag-and-drop JSON import.
 */
export class PersistenceController {
  private storage: RuntimeStorage;
  private readyStorage: Promise<RuntimeStorage> | null;
  private storageGeneration = 0;
  private readonly loop: TrainingLoop;
  private readonly scrubber: RunScrubber;
  private readonly onCheckpointApplied?: () => void;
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
  private sessionId = 0;
  private statusMessage = 'READY';
  private statusError = false;
  private disposed = false;

  constructor(options: PersistenceControllerOptions) {
    this.storage = options.storage;
    this.readyStorage = options.storagePromise
      ? this.attachStoragePromise(options.storagePromise)
      : null;
    this.loop = options.loop;
    this.autoSaveEvery = options.autoSaveEvery ?? 50;
    this.onCheckpointApplied = options.onCheckpointApplied;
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
    const session = this.sessionId;
    try {
      const storage = await this.getReadyStorage();
      if (this.disposed || session !== this.sessionId) return;
      const runs = await storage.listRuns();
      if (this.disposed || session !== this.sessionId) return;
      this.runs = runs;
      this.setStatus(
        this.runs.length > 0 ? `${this.runs.length} SAVED RUN(S)` : 'READY',
        false,
      );
    } catch (err) {
      if (!this.disposed && session === this.sessionId) {
        this.setStatus(errorMessage(err), true);
      }
    }
  }

  /**
   * Switches backing storage (e.g. once `/api/health` finishes probing at startup)
   * and reloads persisted runs when no local run has been recorded yet.
   */
  async setStorage(nextStorage: RuntimeStorage): Promise<void> {
    if (this.disposed) return;
    if (this.activeRunId === null) {
      this.storageGeneration++;
      this.readyStorage = null;
      this.storage = nextStorage;
      await this.init();
    }
  }

  onLiveSnapshot(snapshot: TrainingSnapshot): void {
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
    void this.saveCurrentCheckpoint(this.captureSaveState());
  }

  async saveCurrentCheckpoint(captured?: CapturedSaveState): Promise<CheckpointRecord | null> {
    if (this.disposed) return null;
    if (this.saveInFlight) return this.saveInFlight;
    // Capture synchronously before any async storage probe / createRun await mutates the trainer.
    const snapshotToSave = captured ?? this.captureSaveState();
    const session = this.sessionId;
    const pending = this.doSaveCheckpoint(snapshotToSave, session).finally(() => {
      if (this.saveInFlight === pending) {
        this.saveInFlight = null;
      }
    });
    this.saveInFlight = pending;
    return pending;
  }

  async selectRun(runId: string): Promise<void> {
    this.loop.pause();
    this.sessionId++;
    this.saveInFlight = null;
    const session = this.sessionId;
    try {
      const storage = await this.getReadyStorage();
      if (this.disposed || session !== this.sessionId) return;
      const loaded = await storage.listCheckpoints(runId);
      if (this.disposed || session !== this.sessionId) return;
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
      if (!this.disposed && session === this.sessionId) {
        this.setStatus(errorMessage(err), true);
      }
    }
  }

  scrubToIndex(index: number): void {
    if (this.checkpoints.length === 0) return;
    this.loop.pause();
    const clamped = Math.max(0, Math.min(this.checkpoints.length - 1, Math.trunc(index)));
    this.liveMode = false;
    this.applyCheckpointAtIndex(clamped);
    this.setStatus(`REPLAY STEP ${this.checkpoints[clamped].step}`, false);
  }

  async exportActiveRun(): Promise<ExportedRunPayload | null> {
    const session = this.sessionId;
    try {
      if (this.checkpoints.length === 0) {
        const saved = await this.saveCurrentCheckpoint();
        if (!saved || this.disposed || session !== this.sessionId) return null;
      }
      const runId = this.activeRunId;
      if (!runId || session !== this.sessionId) return null;

      const storage = await this.getReadyStorage();
      if (this.disposed || session !== this.sessionId) return null;

      const filename = `run-${safeFilePart(runId)}.json`;
      const downloadUrl = storage.getExportDownloadUrl(runId);
      if (downloadUrl !== null) {
        this.downloadUrl(downloadUrl, filename);
        this.setStatus(`EXPORTED ${filename}`, false);
        return null;
      }

      const payload = await storage.exportRun(runId);
      if (this.disposed || session !== this.sessionId) return null;
      this.downloadBlob(JSON.stringify(payload, null, 2), filename);
      this.setStatus(`EXPORTED ${filename}`, false);
      return payload;
    } catch (err) {
      if (!this.disposed && session === this.sessionId) {
        this.setStatus(errorMessage(err), true);
      }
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
    this.loop.pause();
    this.sessionId++;
    this.saveInFlight = null;
    const session = this.sessionId;
    try {
      const storage = await this.getReadyStorage();
      if (this.disposed || session !== this.sessionId) return null;
      const parsed = parseExportedRunPayload(text);
      const latestRuns = await storage.listRuns();
      if (this.disposed || session !== this.sessionId) return null;
      const existingIds = new Set(latestRuns.map((r) => r.id));
      const importOptions = existingIds.has(parsed.run.id)
        ? {
            newRunId: `${parsed.run.id}-import-${Date.now().toString(36)}`,
            newName: `${parsed.run.name} (imported)`,
          }
        : undefined;

      const imported = await storage.importRun(parsed, importOptions);
      if (this.disposed || session !== this.sessionId) return imported;
      this.runs = await storage.listRuns();
      if (this.disposed || session !== this.sessionId) return imported;
      await this.selectRun(imported.id);
      if (!this.disposed) {
        this.setStatus(`IMPORTED ${imported.name}`, false);
      }
      return imported;
    } catch (err) {
      if (!this.disposed && session === this.sessionId) {
        this.setStatus(errorMessage(err), true);
      }
      return null;
    }
  }

  notifyResumed(): void {
    if (!this.liveMode) {
      this.liveMode = true;
      this.lastAutoSavedStep = this.loop.currentTrainer.step;
      this.setStatus('RESUMED LIVE', false);
    }
  }

  notifyReset(): void {
    this.sessionId++;
    this.saveInFlight = null;
    this.activeRunId = null;
    this.checkpoints = [];
    this.activeIndex = 0;
    this.lastAutoSavedStep = 0;
    this.liveMode = true;
    this.setStatus('NEW SESSION', false);
  }

  setAutoSaveEvery(every: number): void {
    this.autoSaveEvery = Number.isFinite(every) && every >= 0 ? Math.trunc(every) : 0;
    this.lastAutoSavedStep = this.loop.currentTrainer.step;
    this.render();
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
    this.sessionId++;
    this.saveInFlight = null;
    this.scrubber.dispose();
  }

  private attachStoragePromise(promise: Promise<RuntimeStorage>): Promise<RuntimeStorage> {
    const gen = this.storageGeneration;
    const pending = promise
      .then(
        (nextStorage) => {
          if (!this.disposed && gen === this.storageGeneration && this.activeRunId === null) {
            this.storage = nextStorage;
          }
          return this.storage;
        },
        () => this.storage,
      )
      .finally(() => {
        if (this.readyStorage === pending) {
          this.readyStorage = null;
        }
      });
    return pending;
  }

  private async getReadyStorage(): Promise<RuntimeStorage> {
    if (this.readyStorage) {
      return this.readyStorage;
    }
    return this.storage;
  }

  private captureSaveState(): CapturedSaveState {
    const trainer = this.loop.currentTrainer;
    const snap = trainer.snapshot();
    return {
      corpusName: 'default',
      vocabSize: trainer.vocab.size,
      config: { ...trainer.config },
      step: snap.step,
      loss: snap.loss,
      learningRate: snap.learningRate,
      context: snap.prediction.context,
      topPredictions: snap.prediction.topK,
      weights: this.loop.getWeights(),
    };
  }

  protected async ensureActiveRunId(
    storage: RuntimeStorage,
    captured: CapturedSaveState,
    session: number,
  ): Promise<string | null> {
    if (this.activeRunId) return this.activeRunId;
    const timestamp = new Date().toISOString().slice(11, 19);
    const run = await storage.createRun({
      name: `char-mlp ${timestamp}`,
      corpusName: captured.corpusName,
      vocabSize: captured.vocabSize,
      config: captured.config,
    });
    if (this.disposed || session !== this.sessionId) return null;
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
  }

  protected applyCheckpointAtIndex(index: number): void {
    const cp = this.checkpoints[index];
    this.activeIndex = index;
    const historyPrefix = this.checkpoints.slice(0, index).map((c) => c.loss);
    this.loop.restoreCheckpoint(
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

  private async doSaveCheckpoint(
    captured: CapturedSaveState,
    session: number,
  ): Promise<CheckpointRecord | null> {
    try {
      const storage = await this.getReadyStorage();
      if (this.disposed || session !== this.sessionId) return null;
      const runId = await this.ensureActiveRunId(storage, captured, session);
      if (!runId || this.disposed || session !== this.sessionId) return null;

      const saved = await storage.saveCheckpoint({
        runId,
        step: captured.step,
        loss: captured.loss,
        learningRate: captured.learningRate,
        context: captured.context,
        topPredictions: captured.topPredictions,
        weights: captured.weights,
      });

      if (this.disposed || session !== this.sessionId) return null;
      const sorted = [...this.checkpoints, saved].sort(
        (a, b) => a.step - b.step || a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id),
      );
      this.checkpoints = sorted;
      const nextIndex = sorted.findIndex((c) => c.id === saved.id);
      this.activeIndex = nextIndex >= 0 ? nextIndex : sorted.length - 1;
      this.lastAutoSavedStep = saved.step;
      const runs = await storage.listRuns();
      if (this.disposed || session !== this.sessionId) return null;
      this.runs = runs;
      this.setStatus(`SAVED STEP ${saved.step}`, false);
      return saved;
    } catch (err) {
      if (!this.disposed && session === this.sessionId) {
        this.setStatus(errorMessage(err), true);
      }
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
