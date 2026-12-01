import type { TrainingLoop } from '../model';
import {
  parseExportedRunPayload,
  type CheckpointRecord,
  type ExportedRunPayload,
  type RuntimeStorage,
  type TrainingRunRecord,
} from '../storage';
import type { TrainingSnapshot } from '../telemetry/types';
import { RunScrubber } from './runScrubber';

export interface PersistenceControllerOptions {
  readonly storage: RuntimeStorage;
  readonly loop: TrainingLoop;
  readonly root: HTMLElement;
  readonly autoSaveEvery?: number;
  readonly onCheckpointApplied?: () => void;
  readonly downloadUrl?: (url: string, filename: string) => void;
  readonly downloadBlob?: (json: string, filename: string) => void;
}

/**
 * Mediates between `RuntimeStorage` (`/api/*` SQLite or in-memory fallback),
 * `TrainingLoop`, and the `RunScrubber` HUD widget for checkpoint persistence,
 * timeline scrubbing, JSON export download, and file/drag-and-drop JSON import.
 */
export class PersistenceController {
  private storage: RuntimeStorage;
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
  private statusMessage = 'READY';
  private statusError = false;
  private disposed = false;

  constructor(options: PersistenceControllerOptions) {
    this.storage = options.storage;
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
    this.loop.pause();
    try {
      const loaded = await this.storage.listCheckpoints(runId);
      if (this.disposed) return;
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
    this.loop.pause();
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
    this.loop.pause();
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
      this.lastAutoSavedStep = this.loop.currentTrainer.step;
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
    this.scrubber.dispose();
  }

  protected async ensureActiveRunId(): Promise<string> {
    if (this.activeRunId) return this.activeRunId;
    const trainer = this.loop.currentTrainer;
    const timestamp = new Date().toISOString().slice(11, 19);
    const run = await this.storage.createRun({
      name: `char-mlp ${timestamp}`,
      corpusName: 'default',
      vocabSize: trainer.vocab.size,
      config: { ...trainer.config },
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

  private async doSaveCheckpoint(): Promise<CheckpointRecord | null> {
    try {
      const runId = await this.ensureActiveRunId();
      const trainer = this.loop.currentTrainer;
      const snap = trainer.snapshot();
      const weights = this.loop.getWeights();

      const saved = await this.storage.saveCheckpoint({
        runId,
        step: snap.step,
        loss: snap.loss,
        learningRate: snap.learningRate,
        context: snap.prediction.context,
        topPredictions: snap.prediction.topK,
        weights,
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
