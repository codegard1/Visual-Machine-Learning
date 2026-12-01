// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { TrainingLoop } from '../model';
import { areFloat32ArraysBitEqual, createMemoryRuntimeStorage, InMemoryStorageRepository } from '../storage';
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
});
