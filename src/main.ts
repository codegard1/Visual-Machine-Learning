/**
 * Composition root: boots either the Isolated Visualization Workbench (`?bench=`)
 * or the unified Multi-Algorithm Workstation (`WorkstationController`).
 *
 * EXTENSION POINT (Antigravity): swap or extend registered algorithms in
 * `src/model/registry.ts` without touching the scene or HUD primitives.
 */
import './style.css';
import type { ViewPreset } from './scene';
import { WorkstationController, type WorkstationHandle } from './workstation';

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
  const stepParam = searchParams.get('step');
  const pausedParam = searchParams.get('paused');
  const viewParam = searchParams.get('view') as ViewPreset | null;

  const workstation = new WorkstationController({
    root: app,
    initialAlgorithmId: searchParams.get('algo') ?? undefined,
    initialStep: stepParam !== null ? Number(stepParam) : undefined,
    initialPaused: pausedParam === '1' || pausedParam === 'true',
    initialView: viewParam ?? undefined,
    initialStage: parseStageParam(searchParams.get('stage')),
  });

  (window as unknown as { __VML_WORKSTATION__?: WorkstationHandle }).__VML_WORKSTATION__ =
    workstation.createHandle();

  if (import.meta.hot) {
    import.meta.hot.dispose(() => {
      delete (window as unknown as { __VML_WORKSTATION__?: WorkstationHandle })
        .__VML_WORKSTATION__;
      workstation.dispose();
    });
  }
}

/** Parses `?stage=optimizer:adam,activation:relu` from a shared stage link. */
function parseStageParam(raw: string | null): Record<string, string> | undefined {
  if (!raw) return undefined;
  const out: Record<string, string> = {};
  for (const pair of raw.split(',')) {
    const [key, value] = pair.split(':');
    if (key && value && /^[\w-]+$/.test(key) && /^[\w-]+$/.test(value)) out[key] = value;
  }
  return Object.keys(out).length > 0 ? out : undefined;
}
