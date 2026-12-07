import type { AlgorithmWeights, TrainingLoop } from '../model';
import {
  ApiClientError,
  computeWeightByteLength,
  parseExportedRunPayload,
  serializeCheckpoint,
  type CheckpointRecord,
  type CheckpointSummaryRecord,
  type ExportedRunPayload,
  type RuntimeStorage,
  type TrainingRunConfig,
  type TrainingRunRecord,
} from '../storage';
import type { TokenProbability, TrainingSnapshot } from '../telemetry/types';
import { RunScrubber } from './runScrubber';

const MAX_CACHED_CHECKPOINTS = 25;
const MIN_CLOUD_AUTOSAVE_SEC = 30;
const DEFAULT_CLOUD_AUTOSAVE_SEC = 30;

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
  /** Restores saved run hyperparameters (e.g. corpus, optimizer, activation) before loading weights. */
  applyRunConfig?(config: TrainingRunConfig): void;
}

export interface PersistenceControllerOptions {
  readonly storage: RuntimeStorage;
  /** Optional startup storage probe (e.g. `probeStorageBackend()`) awaited before reads/writes. */
  readonly storagePromise?: Promise<RuntimeStorage>;
  readonly loop?: TrainingLoop;
  readonly simulation?: PersistableSimulation;
  readonly root: HTMLElement;
  readonly autoSaveEvery?: number;
  readonly onCheckpointApplied?: () => void;
  readonly onCheckpointsChanged?: (
    checkpoints: readonly CheckpointSummaryRecord[],
    activeIndex: number,
  ) => void;
  readonly onSignIn?: () => void;
  readonly onSignOut?: () => void;
  readonly downloadUrl?: (url: string, filename: string) => void;
  readonly downloadBlob?: (json: string, filename: string) => void;
}

interface CapturedSaveState {
  readonly algorithmId: string;
  readonly namePrefix: string;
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
  private readyStorage: Promise<RuntimeStorage> | null;
  private storageGeneration = 0;
  private readonly simulation: PersistableSimulation;
  private readonly scrubber: RunScrubber;
  private readonly onCheckpointApplied?: () => void;
  private readonly onCheckpointsChanged?: (
    checkpoints: readonly CheckpointSummaryRecord[],
    activeIndex: number,
  ) => void;
  private readonly downloadUrl: (url: string, filename: string) => void;
  private readonly downloadBlob: (json: string, filename: string) => void;

  private runs: TrainingRunRecord[] = [];
  private activeRunId: string | null = null;
  private checkpointSummaries: CheckpointSummaryRecord[] = [];
  private readonly checkpointCache = new Map<string, CheckpointRecord>();
  private activeIndex = 0;
  private liveMode = true;
  private autoSaveEvery: number;
  private autoSaveSeconds = DEFAULT_CLOUD_AUTOSAVE_SEC;
  private lastAutoSavedStep = 0;
  private lastCloudAutoSaveAt = Date.now();
  private saveInFlight: Promise<CheckpointRecord | null> | null = null;
  private sessionId = 0;
  private scrubRequestId = 0;
  private authMode: 'disabled' | 'signed-out' | 'signed-in' = 'disabled';
  private authUserLabel: string | undefined = undefined;
  private statusMessage = 'READY';
  private statusError = false;
  private disposed = false;

  constructor(options: PersistenceControllerOptions) {
    this.storage = options.storage;
    this.readyStorage = options.storagePromise
      ? this.attachStoragePromise(options.storagePromise)
      : null;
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
      onSignIn: options.onSignIn,
      onSignOut: options.onSignOut,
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

  /** Updates HUD auth display state (for Netlify Identity sign-in/sign-out). */
  setAuthState(mode: 'disabled' | 'signed-out' | 'signed-in', userLabel?: string): void {
    if (this.disposed) return;
    this.authMode = mode;
    this.authUserLabel = userLabel;
    this.render();
  }

  /**
   * Hard-resets all in-memory run/checkpoint caches and switches storage on account
   * sign-in or sign-out so zero data leaks between accounts or sessions.
   */
  async resetForAccountSwitch(
    nextStorage: RuntimeStorage,
    authMode: 'disabled' | 'signed-out' | 'signed-in',
    userLabel?: string,
  ): Promise<void> {
    if (this.disposed) return;
    this.sessionId++;
    this.scrubRequestId++;
    this.storageGeneration++;
    this.readyStorage = null;
    this.saveInFlight = null;
    this.runs = [];
    this.activeRunId = null;
    this.checkpointSummaries = [];
    this.checkpointCache.clear();
    this.activeIndex = 0;
    this.lastAutoSavedStep = this.simulation.currentStep;
    this.lastCloudAutoSaveAt = Date.now();
    this.liveMode = true;
    this.storage = nextStorage;
    this.authMode = authMode;
    this.authUserLabel = userLabel;
    await this.init();
  }

  onLiveSnapshot(snapshot: Pick<TrainingSnapshot, 'step'>): void {
    if (
      this.disposed ||
      !this.liveMode ||
      snapshot.step <= 0 ||
      this.saveInFlight !== null
    ) {
      return;
    }

    if (this.isTimeBasedAutoSave()) {
      if (this.autoSaveSeconds <= 0 || snapshot.step <= this.lastAutoSavedStep) {
        return;
      }
      const now = Date.now();
      if (now - this.lastCloudAutoSaveAt < this.autoSaveSeconds * 1000) {
        return;
      }
      this.lastCloudAutoSaveAt = now;
      this.lastAutoSavedStep = snapshot.step;
      void this.saveCurrentCheckpoint(this.captureSaveState());
      return;
    }

    if (
      this.autoSaveEvery <= 0 ||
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
    this.simulation.pause();
    this.sessionId++;
    this.scrubRequestId++;
    this.saveInFlight = null;
    const session = this.sessionId;
    try {
      const storage = await this.getReadyStorage();
      if (this.disposed || session !== this.sessionId) return;
      const [runRecord, summaries] = await Promise.all([
        storage.getRun(runId),
        storage.listCheckpointSummaries(runId),
      ]);
      if (this.disposed || session !== this.sessionId) return;

      const algId = runRecord?.config?.algorithmId;
      if (typeof algId === 'string') {
        this.simulation.selectAlgorithm?.(algId);
      }
      if (runRecord?.config) {
        this.simulation.applyRunConfig?.(runRecord.config);
      }
      this.activeRunId = runId;
      this.checkpointSummaries = summaries;
      this.checkpointCache.clear();
      this.liveMode = false;

      if (summaries.length === 0) {
        this.activeIndex = 0;
        this.setStatus('RUN HAS 0 CHECKPOINTS', false);
        return;
      }

      const targetIndex = summaries.length - 1;
      this.activeIndex = targetIndex;
      const hydrated = await this.hydrateCheckpointAtIndex(targetIndex);
      if (this.disposed || session !== this.sessionId || !hydrated) return;
      this.applyHydratedCheckpoint(targetIndex, hydrated);
      this.setStatus(`LOADED STEP ${hydrated.step}`, false);
    } catch (err) {
      if (!this.disposed && session === this.sessionId) {
        this.setStatus(errorMessage(err), true);
      }
    }
  }

  scrubToIndex(index: number): void {
    if (this.checkpointSummaries.length === 0) return;
    this.simulation.pause();
    const clamped = Math.max(0, Math.min(this.checkpointSummaries.length - 1, Math.trunc(index)));
    this.liveMode = false;
    this.activeIndex = clamped;

    const summary = this.checkpointSummaries[clamped];
    const cached = this.checkpointCache.get(summary.id);
    if (cached) {
      this.scrubRequestId++;
      this.applyHydratedCheckpoint(clamped, cached);
      this.setStatus(`REPLAY STEP ${cached.step}`, false);
      return;
    }

    const reqId = ++this.scrubRequestId;
    const session = this.sessionId;
    this.setStatus(`LOADING STEP ${summary.step}...`, false);
    void this.hydrateCheckpointAtIndex(clamped)
      .then((hydrated) => {
        if (this.disposed || session !== this.sessionId || reqId !== this.scrubRequestId || !hydrated) {
          return;
        }
        this.applyHydratedCheckpoint(clamped, hydrated);
        this.setStatus(`REPLAY STEP ${hydrated.step}`, false);
      })
      .catch((err) => {
        if (!this.disposed && session === this.sessionId && reqId === this.scrubRequestId) {
          this.setStatus(errorMessage(err), true);
        }
      });
  }

  /** Lazily fetches and caches a single checkpoint's full weights by timeline index. */
  async hydrateCheckpointAtIndex(index: number): Promise<CheckpointRecord | null> {
    const summary = this.checkpointSummaries[index];
    if (!summary) return null;
    const cached = this.checkpointCache.get(summary.id);
    if (cached) return cached;

    const storage = await this.getReadyStorage();
    const loaded = await storage.getCheckpoint(summary.runId, summary.id);
    if (!loaded) return null;
    this.cacheCheckpoint(loaded);
    return loaded;
  }

  async exportActiveRun(): Promise<ExportedRunPayload | null> {
    const session = this.sessionId;
    try {
      if (this.checkpointSummaries.length === 0) {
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

      let payload: ExportedRunPayload;
      try {
        payload = await storage.exportRun(runId);
      } catch (err) {
        // Fallback: assemble export client-side in small batches if run exceeds single-response cap (413)
        if (err instanceof ApiClientError && err.status === 413) {
          this.setStatus('ASSEMBLING LARGE EXPORT...', false);
          payload = await this.assembleExportClientSide(storage, runId);
        } else {
          throw err;
        }
      }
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
    this.simulation.pause();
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
      this.lastAutoSavedStep = this.simulation.currentStep;
      this.lastCloudAutoSaveAt = Date.now();
      this.setStatus('RESUMED LIVE', false);
    }
  }

  notifyReset(): void {
    this.sessionId++;
    this.scrubRequestId++;
    this.saveInFlight = null;
    this.activeRunId = null;
    this.checkpointSummaries = [];
    this.checkpointCache.clear();
    this.activeIndex = 0;
    this.lastAutoSavedStep = 0;
    this.lastCloudAutoSaveAt = Date.now();
    this.liveMode = true;
    this.setStatus('NEW SESSION', false);
  }

  setAutoSaveEvery(every: number): void {
    const normalized = Number.isFinite(every) && every >= 0 ? Math.trunc(every) : 0;
    if (this.isTimeBasedAutoSave()) {
      this.autoSaveSeconds =
        normalized <= 0 ? 0 : Math.max(MIN_CLOUD_AUTOSAVE_SEC, normalized);
      this.lastCloudAutoSaveAt = Date.now();
    } else {
      this.autoSaveEvery = normalized;
    }
    this.lastAutoSavedStep = this.simulation.currentStep;
    this.render();
  }

  getCheckpointSummaries(): readonly CheckpointSummaryRecord[] {
    return this.checkpointSummaries;
  }

  getHydratedCheckpoint(index: number): CheckpointRecord | null {
    const summary = this.checkpointSummaries[index];
    if (!summary) return null;
    return this.checkpointCache.get(summary.id) ?? null;
  }

  getCheckpoints(): readonly CheckpointSummaryRecord[] {
    return this.checkpointSummaries;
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
      checkpointCount: this.checkpointSummaries.length,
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
    const meta = this.simulation.getRunMetadata();
    const cp = this.simulation.captureCheckpoint();
    return {
      algorithmId: meta.algorithmId,
      namePrefix: meta.namePrefix,
      corpusName: meta.corpusName,
      vocabSize: meta.vocabSize,
      config: { ...meta.config, algorithmId: meta.algorithmId },
      step: cp.step,
      loss: cp.loss,
      learningRate: cp.learningRate,
      context: cp.context,
      topPredictions: cp.topPredictions,
      weights: cp.weights,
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
      name: `${captured.namePrefix} ${timestamp}`,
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
    const storageLabel =
      this.storage.backendLabel ?? (this.storage.backend === 'api' ? 'SQLITE' : 'MEM');
    const timeBased = this.isTimeBasedAutoSave();
    this.scrubber.render({
      runs: this.runs.map((r) => ({ id: r.id, name: r.name })),
      activeRunId: this.activeRunId,
      checkpoints: this.checkpointSummaries.map((c) => ({ step: c.step, loss: c.loss })),
      activeIndex: this.activeIndex,
      liveMode: this.liveMode,
      storageLabel,
      autoSaveMode: timeBased ? 'seconds' : 'steps',
      autoSaveEvery: timeBased ? this.autoSaveSeconds : this.autoSaveEvery,
      statusMessage: this.statusMessage,
      statusError: this.statusError,
      authMode: this.authMode,
      authUserLabel: this.authUserLabel,
    });
    this.onCheckpointsChanged?.(this.checkpointSummaries, this.activeIndex);
  }

  private isTimeBasedAutoSave(): boolean {
    return this.storage.backend === 'api' && Boolean(this.storage.authRequired);
  }

  protected applyHydratedCheckpoint(index: number, cp: CheckpointRecord): void {
    this.activeIndex = index;
    const historyPrefix = this.checkpointSummaries.slice(0, index).map((c) => c.loss);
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

  private cacheCheckpoint(cp: CheckpointRecord): void {
    if (this.checkpointCache.has(cp.id)) {
      this.checkpointCache.delete(cp.id);
    }
    this.checkpointCache.set(cp.id, cp);
    while (this.checkpointCache.size > MAX_CACHED_CHECKPOINTS) {
      const oldestKey = this.checkpointCache.keys().next().value;
      if (oldestKey !== undefined) {
        this.checkpointCache.delete(oldestKey);
      } else {
        break;
      }
    }
  }

  private async assembleExportClientSide(
    storage: RuntimeStorage,
    runId: string,
  ): Promise<ExportedRunPayload> {
    const run = await storage.getRun(runId);
    if (!run) {
      throw new Error(`Training run "${runId}" not found`);
    }
    const summaries = await storage.listCheckpointSummaries(runId);
    const checkpoints = [];
    for (const summary of summaries) {
      const cp = this.checkpointCache.get(summary.id) ?? (await storage.getCheckpoint(runId, summary.id));
      if (cp) {
        checkpoints.push(serializeCheckpoint(cp));
      }
    }
    return {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      run,
      checkpoints,
      savedPredictions: [],
    };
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
      this.cacheCheckpoint(saved);
      const summary: CheckpointSummaryRecord = {
        id: saved.id,
        runId: saved.runId,
        step: saved.step,
        loss: saved.loss,
        learningRate: saved.learningRate,
        context: saved.context,
        topPredictions: saved.topPredictions,
        weightByteLength: computeWeightByteLength(saved.weights),
        createdAt: saved.createdAt,
      };
      const sorted = [...this.checkpointSummaries, summary].sort(
        (a, b) => a.step - b.step || a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id),
      );
      this.checkpointSummaries = sorted;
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
