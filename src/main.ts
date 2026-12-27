/**
 * Composition root:
 * - `?bench=<id>` boots the Isolated Visualization Workbench.
 * - `?lab=1` (or deep links carrying `?algo=`, `?stage=`, `?paused=`, `?step=` without `?chapter=`)
 *   boots the full multi-algorithm CAD Lab (`WorkstationController`).
 * - Bare `/` or `?chapter=01` boots guided Monograph Mode (`ChapterController`),
 *   with seamless in-place switching to and from the full CAD Lab.
 */
import './style.css';
import {
  CHAPTER_01_BEATS,
  ChapterController,
  type ChapterBeatId,
  type ChapterHandle,
} from './chapters';
import type { ViewPreset } from './scene';
import { WorkstationController, type WorkstationHandle } from './workstation';

declare global {
  interface Window {
    __VML_WORKSTATION__?: WorkstationHandle;
    __VML_CHAPTER__?: ChapterHandle;
  }
}

const app = document.querySelector<HTMLDivElement>('#app');
if (!app) throw new Error('#app container missing');
const appRoot: HTMLDivElement = app;

const searchParams = new URLSearchParams(window.location.search);
const benchId = searchParams.get('bench');

if (benchId) {
  let teardown: (() => void) | null = null;
  let disposed = false;

  void import('./bench/workbench').then(({ mountWorkbench }) => {
    if (disposed) return;
    const stepParam = searchParams.get('step');
    const viewParam = searchParams.get('view') as ViewPreset | null;
    teardown = mountWorkbench(appRoot, benchId, {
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
  let activeDispose: (() => void) | null = null;

  const teardownActive = (): void => {
    delete window.__VML_WORKSTATION__;
    delete window.__VML_CHAPTER__;
    if (activeDispose) {
      const fn = activeDispose;
      activeDispose = null;
      fn();
    }
  };

  const mountChapterMode = (opts: {
    readonly beatId?: ChapterBeatId;
    readonly step?: number;
    readonly paused?: boolean;
    readonly view?: ViewPreset;
    readonly updateUrl?: boolean;
  } = {}): void => {
    teardownActive();
    if (opts.updateUrl) {
      window.history.replaceState(null, '', window.location.pathname);
    }
    const chapter = new ChapterController({
      root: appRoot,
      initialBeatId: opts.beatId,
      initialStep: opts.step,
      initialPaused: opts.paused,
      initialView: opts.view,
      onOpenLab: () => mountLabMode({ updateUrl: true }),
    });
    window.__VML_CHAPTER__ = chapter.createHandle();
    activeDispose = () => chapter.dispose();
  };

  const mountLabMode = (opts: {
    readonly algo?: string;
    readonly step?: number;
    readonly paused?: boolean;
    readonly view?: ViewPreset;
    readonly stage?: Record<string, string>;
    readonly updateUrl?: boolean;
  } = {}): void => {
    teardownActive();
    if (opts.updateUrl) {
      window.history.replaceState(null, '', `${window.location.pathname}?lab=1`);
    }
    const workstation = new WorkstationController({
      root: appRoot,
      initialAlgorithmId: opts.algo,
      initialStep: opts.step,
      initialPaused: opts.paused,
      initialView: opts.view,
      initialStage: opts.stage,
      onOpenMonograph: () => mountChapterMode({ updateUrl: true }),
    });
    window.__VML_WORKSTATION__ = workstation.createHandle();
    activeDispose = () => workstation.dispose();
  };

  const stepParam = searchParams.get('step');
  const pausedParam = searchParams.get('paused');
  const viewParam = searchParams.get('view') as ViewPreset | null;
  const beatParam = parseBeatParam(searchParams.get('beat'));
  const explicitChapter = searchParams.has('chapter') || beatParam !== undefined;
  const explicitLab =
    !explicitChapter &&
    (searchParams.get('lab') === '1' ||
      searchParams.has('algo') ||
      searchParams.has('stage') ||
      searchParams.has('paused') ||
      searchParams.has('step'));

  if (explicitLab) {
    mountLabMode({
      algo: searchParams.get('algo') ?? undefined,
      step: stepParam !== null ? Number(stepParam) : undefined,
      paused: pausedParam === '1' || pausedParam === 'true',
      view: viewParam ?? undefined,
      stage: parseStageParam(searchParams.get('stage')),
    });
  } else {
    mountChapterMode({
      beatId: beatParam,
      step: stepParam !== null ? Number(stepParam) : undefined,
      paused: pausedParam === '1' || pausedParam === 'true',
      view: viewParam ?? undefined,
    });
  }

  if (import.meta.hot) {
    import.meta.hot.dispose(() => {
      teardownActive();
    });
  }
}

function parseBeatParam(raw: string | null): ChapterBeatId | undefined {
  if (!raw) return undefined;
  const match = CHAPTER_01_BEATS.find((b) => b.id === raw || b.code === raw);
  return match?.id;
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
