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
import { Hud, type HudActions, PersistenceController } from './hud';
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
      loop?.stepOnce();
    },
    reset: () => {
      loop?.reset();
      persistence?.notifyReset();
    },
    setLearningRate: (lr) => loop?.setLearningRate(lr),
    setStepsPerTick: (n) => loop?.setStepsPerTick(n),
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
        break;
    }
    hud.render(event, state);
  });

  loop = new TrainingLoop(store);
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
    loop?.tick();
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
      persistence?.dispose();
      hud.dispose();
      scene.dispose();
    });
  }
}
