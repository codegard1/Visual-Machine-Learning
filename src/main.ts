/**
 * Composition root: wires the training loop -> telemetry store -> (scene, HUD).
 *
 *   TrainingLoop ──publish──▶ TelemetryStore ──events──▶ SceneController
 *        ▲                                       └─────▶ Hud
 *        └──────────────── HudActions ◀────────────────────┘
 *
 * Modules never import each other directly except through `telemetry/types`,
 * which keeps them individually replaceable.
 *
 * EXTENSION POINT (Antigravity): this file is the only place that knows about
 * concrete implementations; swap any of them (e.g. a worker-backed trainer or
 * a remote telemetry source) here.
 */
import './style.css';
import { EmbeddingInspector, Hud, type HudActions, PersistenceController } from './hud';
import { MAX_LEARNING_RATE, MAX_STEPS_PER_TICK, MIN_LEARNING_RATE, TrainingLoop } from './model';
import { DEFAULT_VIEW_OPTIONS, SceneController, type ViewPreset } from './scene';
import { createMemoryRuntimeStorage, probeStorageBackend } from './storage';
import { TelemetryStore } from './telemetry';

const app = document.querySelector<HTMLDivElement>('#app');
if (!app) throw new Error('#app container missing');

const searchParams = new URLSearchParams(window.location.search);
const benchId = searchParams.get('bench');

if (benchId) {
  let teardown: (() => void) | null = null;
  let disposed = false;

  void import('./bench/workbench').then(({ mountWorkbench }) => {
    if (disposed) return;
    const stepParam = searchParams.get('step');
    const viewParam = searchParams.get('view') as ViewPreset | null;
    teardown = mountWorkbench(app, benchId, {
      fixture: searchParams.get('fixture') ?? undefined,
      step: stepParam !== null ? Number(stepParam) : undefined,
      view: viewParam ?? undefined,
    });
  });

  if (import.meta.hot) {
    import.meta.hot.dispose(() => {
      disposed = true;
      teardown?.();
    });
  }
} else {
  const viewport = document.createElement('div');
  viewport.className = 'viewport';
  const hudRoot = document.createElement('div');
  app.replaceChildren(viewport, hudRoot);

  const store = new TelemetryStore();
  const scene = new SceneController(viewport);

  // `loop` and `persistence` are created after subscribers are attached so
  // they receive the initial topology/snapshot cleanly.
  let loop: TrainingLoop | null = null;
  let persistence: PersistenceController | null = null;
  const actions: HudActions = {
    togglePlay: () => {
      if (!loop) return;
      const wasRunning = loop.isRunning;
      loop.toggle();
      if (!wasRunning) persistence?.notifyResumed();
    },
    step: () => {
      persistence?.notifyResumed();
      scene.triggerStagedStep(3.0);
      loop?.stepOnce();
    },
    reset: () => {
      loop?.reset();
      persistence?.notifyReset();
    },
    setLearningRate: (lr) => loop?.setLearningRate(lr),
    setSpeed: (stepsPerTick, stepIntervalSec) => loop?.setSpeed(stepsPerTick, stepIntervalSec),
    setView: (preset) => scene.setView(preset),
    setOption: (key, value) => scene.setOption(key, value),
  };

  const hud = new Hud(
    hudRoot,
    actions,
    {
      minLearningRate: MIN_LEARNING_RATE,
      maxLearningRate: MAX_LEARNING_RATE,
      maxStepsPerTick: MAX_STEPS_PER_TICK,
    },
    DEFAULT_VIEW_OPTIONS,
  );

  const scrubberRoot = document.createElement('section');
  hudRoot.appendChild(scrubberRoot);

  const inspectorRoot = document.createElement('section');
  hudRoot.appendChild(inspectorRoot);
  const inspector = new EmbeddingInspector(inspectorRoot, {
    onSelectRow: (row) => {
      scene.setSelectedEmbeddingRow(row);
      inspector.setSelectedRow(row);
    },
  });
  scene.setOnEmbeddingRowSelect((row) => inspector.setSelectedRow(row));

  const unsubscribe = store.subscribe((event, state) => {
    switch (event.type) {
      case 'topology':
        scene.setTopology(event.topology);
        break;
      case 'snapshot':
        scene.applySnapshot(event.snapshot);
        persistence?.onLiveSnapshot(event.snapshot);
        break;
      case 'reset':
        scene.clearTransient();
        break;
      case 'status':
        scene.setStepInterval(event.status.stepIntervalSec ?? 0);
        break;
    }
    hud.render(event, state);
    inspector.render(state);
  });

  // Start in slow-mo (0.5 steps/s = 2.0s/step) so the staged embedding lookup is clearly visible.
  loop = new TrainingLoop(store, {}, 1, 2.0);
  persistence = new PersistenceController({
    storage: createMemoryRuntimeStorage(),
    loop,
    root: scrubberRoot,
    autoSaveEvery: 50,
    onCheckpointApplied: () => scene.clearTransient(),
  });
  loop.play();

  let disposed = false;
  void probeStorageBackend().then((storage) => {
    if (!disposed) void persistence?.setStorage(storage);
  });

  const onWindowDragOver = (e: DragEvent): void => {
    if (e.dataTransfer?.types.includes('Files')) {
      e.preventDefault();
      scrubberRoot.classList.add('is-drag-over');
    }
  };
  const onWindowDragLeave = (e: DragEvent): void => {
    if (e.relatedTarget === null) {
      scrubberRoot.classList.remove('is-drag-over');
    }
  };
  const onWindowDrop = (e: DragEvent): void => {
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    e.preventDefault();
    scrubberRoot.classList.remove('is-drag-over');
    if (e.target instanceof Node && scrubberRoot.contains(e.target)) return;
    void persistence?.importJsonFile(file);
  };
  app.addEventListener('dragover', onWindowDragOver);
  app.addEventListener('dragleave', onWindowDragLeave);
  app.addEventListener('drop', onWindowDrop);

  let last = performance.now();
  let rafId = requestAnimationFrame(function frame(now: number) {
    const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
    last = now;
    loop?.tick(dt);
    scene.update(dt);
    scene.render();
    rafId = requestAnimationFrame(frame);
  });

  // Clean teardown so Vite HMR doesn't leak WebGL contexts or listeners.
  if (import.meta.hot) {
    import.meta.hot.dispose(() => {
      disposed = true;
      cancelAnimationFrame(rafId);
      app.removeEventListener('dragover', onWindowDragOver);
      app.removeEventListener('dragleave', onWindowDragLeave);
      app.removeEventListener('drop', onWindowDrop);
      unsubscribe();
      loop?.pause();
      inspector.dispose();
      persistence?.dispose();
      hud.dispose();
      scene.dispose();
    });
  }
}
