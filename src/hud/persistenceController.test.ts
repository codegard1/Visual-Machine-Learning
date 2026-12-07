// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { TrainingLoop } from '../model';
import {
  areFloat32ArraysBitEqual,
  createMemoryRuntimeStorage,
  InMemoryStorageRepository,
  parseExportedRunPayload,
} from '../storage';
import { SqliteStorageRepository } from '../storage/sqliteRepository';
import { TelemetryStore } from '../telemetry';
import { PersistenceController } from './persistenceController';

describe('PersistenceController (#23)', () => {
  afterEach(() => {
    document.body.replaceChildren();
  });

  it('saves checkpoints manually and automatically every N steps, scrubs with exact weights, and resumes', async () => {
    const repo = new InMemoryStorageRepository();
    const storage = createMemoryRuntimeStorage(repo);
    const store = new TelemetryStore(50);
    const loop = new TrainingLoop(store, { seed: 42 }, 1);
    const root = document.createElement('section');
    document.body.appendChild(root);

    const onCheckpointApplied = vi.fn();
    const controller = new PersistenceController({
      storage,
      loop,
      root,
      autoSaveEvery: 4,
      onCheckpointApplied,
    });
    await controller.init();

    const off = store.subscribe((ev) => {
      if (ev.type === 'snapshot') controller.onLiveSnapshot(ev.snapshot);
    });

    // Save initial step 0 checkpoint manually.
    const ckpt0 = await controller.saveCurrentCheckpoint();
    expect(ckpt0?.step).toBe(0);
    const step0W1 = loop.getWeights().W1;

    // Auto-save fires every 4 steps (at step 4 and step 8).
    loop.play();
    for (let i = 0; i < 4; i++) loop.tick();
    await new Promise((r) => setTimeout(r, 5));
    for (let i = 0; i < 5; i++) loop.tick();
    await new Promise((r) => setTimeout(r, 5));

    expect(controller.getStateSummary().checkpointCount).toBe(3); // steps 0, 4, 8
    expect(loop.currentTrainer.step).toBe(9);
    expect(loop.isRunning).toBe(true);

    // Scrub back to index 0 (step 0). Playback must pause and exact weights hydrate.
    controller.scrubToIndex(0);
    expect(loop.isRunning).toBe(false);
    expect(loop.currentTrainer.step).toBe(0);
    expect(areFloat32ArraysBitEqual(loop.getWeights().W1, step0W1)).toBe(true);
    expect(onCheckpointApplied).toHaveBeenCalledTimes(1);
    expect(root.querySelector('.widget-badge')?.textContent).toBe('REPLAY');

    // Resume live training from the scrubbed step.
    controller.notifyResumed();
    loop.play();
    loop.tick();
    expect(loop.currentTrainer.step).toBe(1);
    expect(root.querySelector('.widget-badge')?.textContent).toBe('LIVE');

    off();
    controller.dispose();
  });

  it('switches between saved runs and updates storage backend when API becomes ready', async () => {
    const memStorage = createMemoryRuntimeStorage();
    const apiRepo = new InMemoryStorageRepository();
    const seededRun = apiRepo.createRun({
      name: 'persisted-sqlite-run',
      corpusName: 'default',
      vocabSize: 10,
      config: { hiddenSize: 24 },
    });
    const probeTrainer = new TrainingLoop(new TelemetryStore(10), { seed: 7 }, 1);
    probeTrainer.stepOnce();
    probeTrainer.stepOnce();
    const wAt2 = probeTrainer.getWeights();
    const sAt2 = probeTrainer.currentTrainer.snapshot();
    apiRepo.saveCheckpoint({
      runId: seededRun.id,
      step: sAt2.step,
      loss: sAt2.loss,
      learningRate: sAt2.learningRate,
      context: sAt2.prediction.context,
      topPredictions: sAt2.prediction.topK,
      weights: wAt2,
    });

    const store = new TelemetryStore(20);
    const loop = new TrainingLoop(store, { seed: 99 }, 1);
    const root = document.createElement('section');
    document.body.appendChild(root);

    const controller = new PersistenceController({ storage: memStorage, loop, root });
    await controller.init();
    expect(root.querySelector('[data-scrubber-status]')?.textContent).toContain('[MEM]');

    const apiStorage = { ...createMemoryRuntimeStorage(apiRepo), backend: 'api' as const };
    await controller.setStorage(apiStorage);
    expect(root.querySelector('[data-scrubber-status]')?.textContent).toContain('[SQLITE]');

    await controller.selectRun(seededRun.id);
    expect(loop.currentTrainer.step).toBe(2);
    expect(areFloat32ArraysBitEqual(loop.getWeights().W1, wAt2.W1)).toBe(true);

    controller.dispose();
  });

  it('exports valid JSON payloads compatible with SqliteStorageRepository and imports via file/drop (#24)', async () => {
    const repo = new InMemoryStorageRepository();
    const memStorage = createMemoryRuntimeStorage(repo);
    const store = new TelemetryStore(20);
    const loop = new TrainingLoop(store, { seed: 15 }, 1);
    const root = document.createElement('section');
    document.body.appendChild(root);

    const downloadBlob = vi.fn();
    const downloadUrl = vi.fn();

    const controller = new PersistenceController({
      storage: memStorage,
      loop,
      root,
      downloadBlob,
      downloadUrl,
    });
    await controller.init();

    loop.stepOnce();
    loop.stepOnce();
    const exported = await controller.exportActiveRun();
    expect(exported).not.toBeNull();
    expect(downloadBlob).toHaveBeenCalledTimes(1);
    const [exportedJson, exportedFilename] = downloadBlob.mock.calls[0] as [string, string];
    expect(exportedFilename).toMatch(/^run-.*\.json$/);

    // Verify db:import (SqliteStorageRepository.importRunFromJson) accepts the exported payload cleanly.
    const parsed = parseExportedRunPayload(exportedJson);
    const sqlite = new SqliteStorageRepository(':memory:');
    const dbRun = sqlite.importRunFromJson(exportedJson);
    expect(sqlite.listCheckpoints(dbRun.id)).toHaveLength(parsed.checkpoints.length);
    sqlite.close();

    // Advance trainer past exported step, then import via File and scrub back.
    const savedWeights = loop.getWeights();
    loop.stepOnce();
    loop.stepOnce();
    expect(loop.currentTrainer.step).toBe(4);

    const file = new File([exportedJson], exportedFilename, { type: 'application/json' });
    const importedRun = await controller.importJsonFile(file);
    expect(importedRun).not.toBeNull();
    expect(loop.isRunning).toBe(false);
    expect(loop.currentTrainer.step).toBe(2);
    expect(areFloat32ArraysBitEqual(loop.getWeights().W1, savedWeights.W1)).toBe(true);

    // Malformed JSON surfaces an error without crashing.
    const badFile = new File(['{bad json'], 'broken.json', { type: 'application/json' });
    const failed = await controller.importJsonFile(badFile);
    expect(failed).toBeNull();
    expect(
      root.querySelector('[data-scrubber-status]')?.classList.contains('is-error'),
    ).toBe(true);

    // In API backend mode, export triggers `/api/runs/:id/export?download=1`.
    const apiStorage = {
      ...memStorage,
      backend: 'api' as const,
      getExportDownloadUrl: (id: string) => `/api/runs/${encodeURIComponent(id)}/export?download=1`,
    };
    const apiRoot = document.createElement('section');
    document.body.appendChild(apiRoot);
    const apiCtrl = new PersistenceController({
      storage: apiStorage,
      loop,
      root: apiRoot,
      downloadUrl,
      downloadBlob,
    });
    await apiCtrl.init();
    await apiCtrl.exportActiveRun();
    expect(downloadUrl).toHaveBeenCalledWith(
      expect.stringMatching(/^\/api\/runs\/.*\/export\?download=1$/),
      expect.stringMatching(/^run-.*\.json$/),
    );

    controller.dispose();
    apiCtrl.dispose();
  });

  it('waits for storagePromise, captures save state synchronously, sorts checkpoints chronologically, and invalidates stale saves on reset', async () => {
    const apiRepo = new InMemoryStorageRepository();
    const baseApi = { ...createMemoryRuntimeStorage(apiRepo), backend: 'api' as const };
    let resolveProbe!: (storage: typeof baseApi) => void;
    const storagePromise = new Promise<typeof baseApi>((resolve) => {
      resolveProbe = resolve;
    });

    let releaseCreateRun!: () => void;
    const delayedApi = {
      ...baseApi,
      createRun: async (input: Parameters<typeof baseApi.createRun>[0]) => {
        await new Promise<void>((resolve) => {
          releaseCreateRun = resolve;
        });
        return baseApi.createRun(input);
      },
    };

    const store = new TelemetryStore(20);
    const loop = new TrainingLoop(store, { seed: 21 }, 1);
    const root = document.createElement('section');
    document.body.appendChild(root);

    const controller = new PersistenceController({
      storage: createMemoryRuntimeStorage(),
      storagePromise,
      loop,
      root,
      autoSaveEvery: 0,
    });

    const initPromise = controller.init();
    loop.stepOnce();
    loop.stepOnce();
    const step2Weights = loop.getWeights();

    // Trigger save before storagePromise resolves; advance loop before createRun finishes.
    const savePromise = controller.saveCurrentCheckpoint();
    loop.stepOnce();
    loop.stepOnce();
    expect(loop.currentTrainer.step).toBe(4);

    resolveProbe(delayedApi);
    await new Promise((r) => setTimeout(r, 0));
    releaseCreateRun();

    const savedAt2 = await savePromise;
    await initPromise;

    expect(savedAt2?.step).toBe(2);
    expect(areFloat32ArraysBitEqual(savedAt2!.weights.W1, step2Weights.W1)).toBe(true);
    expect(controller.getStateSummary().backend).toBe('api');

    // Save a second checkpoint at step 4, then scrub back to step 2 and save step 1 (out of order).
    await controller.saveCurrentCheckpoint();
    controller.scrubToIndex(0);
    loop.restoreCheckpoint({
      step: 1,
      loss: 1.5,
      learningRate: 0.2,
      weights: step2Weights,
    });
    await controller.saveCurrentCheckpoint();
    expect(controller.getStateSummary().activeIndex).toBe(0);
    expect(controller.getStateSummary().checkpointCount).toBe(3);

    // An in-flight save interrupted by notifyReset() must not clobber the new session.
    const memStorage = createMemoryRuntimeStorage();
    let releaseResetSave!: () => void;
    const slowStorage = {
      ...memStorage,
      saveCheckpoint: async (input: Parameters<typeof memStorage.saveCheckpoint>[0]) => {
        await new Promise<void>((resolve) => {
          releaseResetSave = resolve;
        });
        return memStorage.saveCheckpoint(input);
      },
    };
    const resetRoot = document.createElement('section');
    document.body.appendChild(resetRoot);
    const resetCtrl = new PersistenceController({
      storage: slowStorage,
      loop,
      root: resetRoot,
      autoSaveEvery: 0,
    });
    const staleSave = resetCtrl.saveCurrentCheckpoint();
    await new Promise((r) => setTimeout(r, 0));
    resetCtrl.notifyReset();
    releaseResetSave();
    expect(await staleSave).toBeNull();
    expect(resetCtrl.getStateSummary().activeRunId).toBeNull();
    expect(resetCtrl.getStateSummary().checkpointCount).toBe(0);

    controller.dispose();
    resetCtrl.dispose();
  });

  it('lazy-loads checkpoint weights on selectRun/scrubToIndex and wipes state on account switch', async () => {
    const repo = new InMemoryStorageRepository();
    const store = new TelemetryStore(20);
    const loop = new TrainingLoop(store, { seed: 33 }, 1);
    const run = repo.createRun({
      id: 'lazy-run',
      name: 'Lazy Run',
      corpusName: 'default',
      vocabSize: loop.currentTrainer.vocab.size,
      config: { algorithmId: 'char-mlp' },
    });

    loop.stepOnce();
    const w1 = loop.getWeights();
    const cp1 = repo.saveCheckpoint({
      id: 'lazy-cp-1',
      runId: run.id,
      step: 1,
      loss: 2.5,
      learningRate: 0.1,
      context: 'a',
      topPredictions: [],
      weights: w1,
    });

    loop.stepOnce();
    loop.stepOnce();
    const w3 = loop.getWeights();
    const cp2 = repo.saveCheckpoint({
      id: 'lazy-cp-2',
      runId: run.id,
      step: 3,
      loss: 1.9,
      learningRate: 0.1,
      context: 'b',
      topPredictions: [],
      weights: w3,
    });

    const base = createMemoryRuntimeStorage(repo, { backendLabel: 'ATLAS', authRequired: true });
    const getCheckpointSpy = vi.fn(base.getCheckpoint);
    const listCheckpointsSpy = vi.fn(base.listCheckpoints);
    const listSummariesSpy = vi.fn(base.listCheckpointSummaries);

    const root = document.createElement('section');
    document.body.appendChild(root);
    const controller = new PersistenceController({
      storage: {
        ...base,
        backend: 'api',
        getCheckpoint: getCheckpointSpy,
        listCheckpoints: listCheckpointsSpy,
        listCheckpointSummaries: listSummariesSpy,
      },
      loop,
      root,
      autoSaveEvery: 0,
    });

    await controller.init();
    await controller.selectRun(run.id);

    // Must use lightweight summaries and fetch ONLY the latest checkpoint weights
    expect(listSummariesSpy).toHaveBeenCalledWith(run.id);
    expect(listCheckpointsSpy).not.toHaveBeenCalled();
    expect(getCheckpointSpy).toHaveBeenCalledTimes(1);
    expect(getCheckpointSpy).toHaveBeenCalledWith(run.id, cp2.id);
    expect(areFloat32ArraysBitEqual(loop.getWeights().W1, w3.W1)).toBe(true);

    // Scrubbing to index 0 lazily fetches cp1
    controller.scrubToIndex(0);
    await new Promise((r) => setTimeout(r, 10));
    expect(getCheckpointSpy).toHaveBeenCalledTimes(2);
    expect(getCheckpointSpy).toHaveBeenCalledWith(run.id, cp1.id);
    expect(areFloat32ArraysBitEqual(loop.getWeights().W1, w1.W1)).toBe(true);

    // Signing out wipes all cached runs & checkpoints immediately
    await controller.resetForAccountSwitch(
      createMemoryRuntimeStorage(undefined, { backendLabel: 'LOCAL', authRequired: true }),
      'signed-out',
    );
    expect(controller.getStateSummary().activeRunId).toBeNull();
    expect(controller.getStateSummary().checkpointCount).toBe(0);
    expect(controller.getHydratedCheckpoint(0)).toBeNull();

    controller.dispose();
  });

  it('uses time-based auto-save cadence (30s–30m) in authenticated cloud mode', async () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date('2026-12-07T17:00:00Z'));
      const repo = new InMemoryStorageRepository();
      const base = createMemoryRuntimeStorage(repo, { backendLabel: 'ATLAS', authRequired: true });
      const saveSpy = vi.fn(base.saveCheckpoint);
      const store = new TelemetryStore(20);
      const loop = new TrainingLoop(store, { seed: 44 }, 1);
      const root = document.createElement('section');
      document.body.appendChild(root);

      const controller = new PersistenceController({
        storage: { ...base, backend: 'api', saveCheckpoint: saveSpy },
        loop,
        root,
      });

      const autoSelect = root.querySelector<HTMLSelectElement>('[data-scrubber-autosave]');
      const optionValues = Array.from(autoSelect?.options ?? []).map((o) => o.value);
      expect(optionValues).toEqual(['0', '30', '60', '300', '900', '1800']);
      expect(autoSelect?.value).toBe('30');

      // Advance many steps within 10s — should NOT trigger cloud auto-save yet
      loop.stepOnce();
      vi.advanceTimersByTime(10_000);
      controller.onLiveSnapshot({ step: 100 });
      expect(saveSpy).not.toHaveBeenCalled();

      // Advance past 30s — should trigger cloud auto-save
      vi.advanceTimersByTime(21_000);
      controller.onLiveSnapshot({ step: 101 });
      await vi.runAllTimersAsync();
      expect(saveSpy).toHaveBeenCalledTimes(1);

      // Switching to 5m (300s) prevents saving after 60s
      controller.setAutoSaveEvery(300);
      expect(autoSelect?.value).toBe('300');
      vi.advanceTimersByTime(60_000);
      controller.onLiveSnapshot({ step: 200 });
      expect(saveSpy).toHaveBeenCalledTimes(1);

      controller.dispose();
    } finally {
      vi.useRealTimers();
    }
  });

  it('restores saved run config before restoring checkpoint weights on selectRun', async () => {
    const repo = new InMemoryStorageRepository();
    const run = repo.createRun({
      id: 'cfg-run',
      name: 'Names Corpus Run',
      corpusName: 'names',
      vocabSize: 27,
      config: { algorithmId: 'char-mlp', corpus: 'names', optimizer: 'adam', learningRate: 0.05 },
    });
    repo.saveCheckpoint({
      id: 'cfg-cp-1',
      runId: run.id,
      step: 10,
      loss: 2.0,
      learningRate: 0.05,
      context: 'ab',
      topPredictions: [],
      weights: { W1: new Float32Array([1, 2]) },
    });

    const callOrder: string[] = [];
    const applyRunConfig = vi.fn((cfg) => {
      callOrder.push(`config:${String(cfg.corpus)}`);
    });
    const restoreCheckpoint = vi.fn(() => {
      callOrder.push('restore');
    });

    const root = document.createElement('section');
    document.body.appendChild(root);
    const controller = new PersistenceController({
      storage: createMemoryRuntimeStorage(repo),
      simulation: {
        currentStep: 0,
        pause: vi.fn(),
        getRunMetadata: () => ({
          algorithmId: 'char-mlp',
          namePrefix: 'char-mlp',
          corpusName: 'cad-manual',
          vocabSize: 27,
          config: { algorithmId: 'char-mlp' },
        }),
        captureCheckpoint: () => ({
          step: 0,
          loss: 3,
          learningRate: 0.1,
          context: '',
          topPredictions: [],
          weights: { W1: new Float32Array([0, 0]) },
        }),
        restoreCheckpoint,
        applyRunConfig,
      },
      root,
    });

    await controller.selectRun(run.id);
    expect(applyRunConfig).toHaveBeenCalledWith(run.config);
    expect(callOrder).toEqual(['config:names', 'restore']);

    controller.dispose();
  });
});
