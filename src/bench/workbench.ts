import type { ViewPreset } from '../scene/cameraRig';
import { type RendererStats, SceneController } from '../scene/sceneController';
import { BENCH_REGISTRY, getBenchEntry, type BenchInstance } from './registry';

export interface WorkbenchParams {
  readonly fixture?: string;
  readonly step?: number;
  readonly view?: ViewPreset;
}

export interface WorkbenchHandle {
  readonly benchId: string;
  setStep(step: number): void;
  setFixture(fixtureId: string): void;
  setView(preset: ViewPreset): void;
  getStats(): RendererStats;
}

const VALID_VIEWS: readonly ViewPreset[] = ['iso', 'top', 'front', 'side'];

/**
 * Mounts the isolated Visualization Workbench (`?bench=<id>`) on `root`
 * and returns a clean `dispose()` teardown function.
 */
export function mountWorkbench(
  root: HTMLElement,
  benchId: string,
  params: WorkbenchParams = {},
): () => void {
  delete root.dataset.benchReady;

  const viewport = document.createElement('div');
  viewport.className = 'viewport';
  const stageOverlay = document.createElement('div');
  stageOverlay.className = 'bench-stage-hud';
  const panel = document.createElement('aside');
  panel.className = 'panel bench-panel';
  root.replaceChildren(viewport, stageOverlay, panel);

  const scene = new SceneController(viewport);
  let activeEntry = getBenchEntry(benchId);
  let instance: BenchInstance = activeEntry.mount({
    scene,
    stageOverlay,
    initialFixtureId: params.fixture,
  });

  let currentStep = clampStep(params.step ?? 0, instance.stepCount);
  let currentView: ViewPreset = VALID_VIEWS.includes(params.view ?? 'iso')
    ? (params.view ?? 'iso')
    : 'iso';

  panel.innerHTML = /* html */ `
    <div class="bench-header">
      <span class="title">VML<span class="sep">//</span>WORKBENCH</span>
      <span class="bench-badge">ISOLATION HARNESS</span>
    </div>
    <label class="bench-field">
      <span>BENCH</span>
      <select class="bench-select" data-bench-select>
        ${BENCH_REGISTRY.map((b) => `<option value="${b.id}">${b.label}</option>`).join('')}
      </select>
    </label>
    <label class="bench-field">
      <span>FIXTURE</span>
      <select class="bench-select" data-fixture-select></select>
    </label>
    <label class="bench-field">
      <span>STEP</span>
      <div class="bench-step-controls">
        <button type="button" data-step-delta="-1">PREV</button>
        <input type="range" min="0" max="0" value="0" data-step-range />
        <button type="button" data-step-delta="1">NEXT</button>
        <output data-step-out>0</output>
      </div>
    </label>
    <div class="bench-row">
      ${VALID_VIEWS.map((v) => `<button type="button" data-view="${v}">${v.toUpperCase()}</button>`).join('')}
    </div>
    <div class="bench-row">
      <button type="button" data-toggle="grid" class="active">GRID</button>
      <button type="button" data-toggle="links" class="active">LINKS</button>
      <button type="button" data-toggle="pulses" class="active">PULSES</button>
      <button type="button" data-toggle="orbit">ORBIT</button>
    </div>
    <dl class="bench-stats">
      <dt>FPS</dt><dd data-stat="fps">0</dd>
      <dt>CALLS</dt><dd data-stat="calls">0</dd>
      <dt>TRIS</dt><dd data-stat="tris">0</dd>
      <dt>GEOM</dt><dd data-stat="geom">0</dd>
      <dt>TEX</dt><dd data-stat="tex">0</dd>
    </dl>
  `;

  const benchSelect = query<HTMLSelectElement>(panel, '[data-bench-select]');
  const fixtureSelect = query<HTMLSelectElement>(panel, '[data-fixture-select]');
  const stepRange = query<HTMLInputElement>(panel, '[data-step-range]');
  const stepOut = query<HTMLElement>(panel, '[data-step-out]');
  const statFields = {
    fps: query<HTMLElement>(panel, '[data-stat="fps"]'),
    calls: query<HTMLElement>(panel, '[data-stat="calls"]'),
    tris: query<HTMLElement>(panel, '[data-stat="tris"]'),
    geom: query<HTMLElement>(panel, '[data-stat="geom"]'),
    tex: query<HTMLElement>(panel, '[data-stat="tex"]'),
  };

  const toggleState = { grid: true, links: true, pulses: true, orbit: false };

  const syncFixtureOptions = (): void => {
    fixtureSelect.replaceChildren();
    for (const f of instance.fixtures) {
      const opt = document.createElement('option');
      opt.value = f.id;
      opt.textContent = f.label;
      fixtureSelect.appendChild(opt);
    }
    fixtureSelect.value = instance.activeFixtureId;
    const maxStep = Math.max(0, instance.stepCount - 1);
    stepRange.max = String(maxStep);
    stepRange.disabled = maxStep === 0;
  };

  const syncViewButtons = (): void => {
    panel.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === currentView);
    });
    panel.querySelectorAll<HTMLButtonElement>('[data-toggle]').forEach((btn) => {
      const key = btn.dataset.toggle as keyof typeof toggleState;
      btn.classList.toggle('active', toggleState[key]);
    });
  };

  const updateStatsDisplay = (fps: number): void => {
    const stats = scene.getStats();
    statFields.fps.textContent = String(Math.round(fps));
    statFields.calls.textContent = String(stats.drawCalls);
    statFields.tris.textContent = String(stats.triangles);
    statFields.geom.textContent = String(stats.geometries);
    statFields.tex.textContent = String(stats.textures);
  };

  const applyStep = (step: number): void => {
    currentStep = clampStep(step, instance.stepCount);
    stepRange.value = String(currentStep);
    stepOut.textContent = `${currentStep}/${Math.max(0, instance.stepCount - 1)}`;
    instance.applyStep(currentStep);
    scene.render();
    updateStatsDisplay(0);
  };

  const switchFixture = (fixtureId: string): void => {
    instance.setFixture(fixtureId);
    syncFixtureOptions();
    applyStep(currentStep);
  };

  const switchBench = (nextId: string): void => {
    instance.dispose();
    stageOverlay.replaceChildren();
    scene.mountScene(null);
    activeEntry = getBenchEntry(nextId);
    instance = activeEntry.mount({ scene, stageOverlay });
    benchSelect.value = activeEntry.id;
    syncFixtureOptions();
    applyStep(0);
    const url = new URL(window.location.href);
    url.searchParams.set('bench', activeEntry.id);
    window.history.replaceState(null, '', url);
  };

  const setView = (preset: ViewPreset): void => {
    currentView = preset;
    scene.setView(preset);
    scene.update(5);
    scene.render();
    syncViewButtons();
  };

  benchSelect.value = activeEntry.id;
  syncFixtureOptions();
  setView(currentView);
  applyStep(currentStep);

  const onBenchChange = (): void => switchBench(benchSelect.value);
  const onFixtureChange = (): void => switchFixture(fixtureSelect.value);
  const onStepInput = (): void => applyStep(Number(stepRange.value));
  const onClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!btn) return;
    btn.blur();
    if (btn.dataset.stepDelta) {
      applyStep(currentStep + Number(btn.dataset.stepDelta));
    } else if (btn.dataset.view && VALID_VIEWS.includes(btn.dataset.view as ViewPreset)) {
      setView(btn.dataset.view as ViewPreset);
    } else if (btn.dataset.toggle) {
      const key = btn.dataset.toggle as keyof typeof toggleState;
      toggleState[key] = !toggleState[key];
      scene.setOption(key, toggleState[key]);
      scene.render();
      syncViewButtons();
    }
  };

  benchSelect.addEventListener('change', onBenchChange);
  fixtureSelect.addEventListener('change', onFixtureChange);
  stepRange.addEventListener('input', onStepInput);
  panel.addEventListener('click', onClick);

  const handle: WorkbenchHandle = {
    get benchId() {
      return activeEntry.id;
    },
    setStep: applyStep,
    setFixture: switchFixture,
    setView,
    getStats: () => scene.getStats(),
  };
  (window as unknown as { __VML_BENCH__?: WorkbenchHandle }).__VML_BENCH__ = handle;

  let frames = 0;
  let last = performance.now();
  let lastStatAt = last;
  let frameCounter = 0;
  let rafId = requestAnimationFrame(function frame(now: number) {
    const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
    last = now;
    scene.update(dt);
    scene.render();
    frames++;
    frameCounter++;
    if (frames === 2) {
      root.dataset.benchReady = 'true';
    }
    if (now - lastStatAt >= 250) {
      const fps = (frameCounter * 1000) / (now - lastStatAt);
      updateStatsDisplay(fps);
      frameCounter = 0;
      lastStatAt = now;
    }
    rafId = requestAnimationFrame(frame);
  });

  return () => {
    cancelAnimationFrame(rafId);
    benchSelect.removeEventListener('change', onBenchChange);
    fixtureSelect.removeEventListener('change', onFixtureChange);
    stepRange.removeEventListener('input', onStepInput);
    panel.removeEventListener('click', onClick);
    delete (window as unknown as { __VML_BENCH__?: WorkbenchHandle }).__VML_BENCH__;
    delete root.dataset.benchReady;
    instance.dispose();
    scene.dispose();
    root.replaceChildren();
  };
}

function clampStep(step: number, stepCount: number): number {
  const max = Math.max(0, stepCount - 1);
  if (!Number.isFinite(step)) return 0;
  return Math.max(0, Math.min(max, Math.trunc(step)));
}

function query<T extends Element>(root: ParentNode, selector: string): T {
  const el = root.querySelector<T>(selector);
  if (!el) throw new Error(`Workbench element not found: ${selector}`);
  return el;
}
