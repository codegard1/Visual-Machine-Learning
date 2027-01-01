/**
 * Composition root:
 * - `?bench=<id>` boots the Isolated Visualization Workbench.
 * - `?lab=1` (or deep links carrying `?algo=`, `?stage=`, `?paused=`, `?step=` without `?chapter=`)
 *   boots the full multi-algorithm CAD Lab (`WorkstationController`). Its code is a chunk of its
 *   own, fetched when the Lab is first opened, so the Monograph does not wait for it.
 * - Bare `/` or `?chapter=01|02` boots guided Monograph Mode (`ChapterController`),
 *   with seamless in-place switching between chapters and the full CAD Lab.
 */
import './style.css';
import {
  beatsForChapter,
  ChapterController,
  inferChapterFromBeat,
  MONOGRAPH_CHAPTERS,
  type ChapterBeatId,
  type ChapterHandle,
  type ChapterId,
} from './chapters';
import { DeferredMode } from './deferredMode';
import type { ViewPreset } from './scene';
import type { WorkstationHandle } from './workstation';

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
  let lastChapterId: ChapterId = '01';

  const lab = new DeferredMode({
    root: appRoot,
    label: 'THE CAD LAB',
    load: () => import('./workstation'),
    backLabel: '◂ BACK TO THE MONOGRAPH',
    onBack: () => mountChapterMode({ chapterId: lastChapterId, updateUrl: true }),
  });
  // Pointing at the CAD LAB button starts the fetch, so the click seldom has to wait for it.
  const stopWarming = lab.warmOnIntent('[data-chapter-action="open-lab"]');

  const teardownActive = (): void => {
    lab.cancel();
    delete window.__VML_WORKSTATION__;
    delete window.__VML_CHAPTER__;
    if (activeDispose) {
      const fn = activeDispose;
      activeDispose = null;
      fn();
    }
  };

  const syncChapterUrl = (chapterId: ChapterId): void => {
    lastChapterId = chapterId;
    const suffix = chapterId === '01' ? '' : `?chapter=${chapterId}`;
    window.history.replaceState(null, '', `${window.location.pathname}${suffix}`);
  };

  const mountChapterMode = (opts: {
    readonly chapterId?: ChapterId;
    readonly beatId?: ChapterBeatId;
    readonly step?: number;
    readonly paused?: boolean;
    readonly view?: ViewPreset;
    readonly updateUrl?: boolean;
  } = {}): void => {
    teardownActive();
    const targetChapter = opts.chapterId ?? inferChapterFromBeat(opts.beatId) ?? lastChapterId;
    lastChapterId = targetChapter;
    if (opts.updateUrl) {
      syncChapterUrl(targetChapter);
    }
    const chapter = new ChapterController({
      root: appRoot,
      initialChapterId: targetChapter,
      initialBeatId: opts.beatId,
      initialStep: opts.step,
      initialPaused: opts.paused,
      initialView: opts.view,
      onOpenLab: () => mountLabMode({ updateUrl: true }),
      onChapterChange: (nextChapter) => syncChapterUrl(nextChapter),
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
    lab.open(({ WorkstationController }) => {
      const workstation = new WorkstationController({
        root: appRoot,
        initialAlgorithmId: opts.algo,
        initialStep: opts.step,
        initialPaused: opts.paused,
        initialView: opts.view,
        initialStage: opts.stage,
        onOpenMonograph: () => mountChapterMode({ chapterId: lastChapterId, updateUrl: true }),
      });
      window.__VML_WORKSTATION__ = workstation.createHandle();
      activeDispose = () => workstation.dispose();
    });
  };

  const stepParam = searchParams.get('step');
  const pausedParam = searchParams.get('paused');
  const viewParam = searchParams.get('view') as ViewPreset | null;
  const chapterParam = parseChapterParam(searchParams.get('chapter'));
  const beatParam = parseBeatParam(searchParams.get('beat'), chapterParam);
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
      chapterId: chapterParam,
      beatId: beatParam,
      step: stepParam !== null ? Number(stepParam) : undefined,
      paused: pausedParam === '1' || pausedParam === 'true',
      view: viewParam ?? undefined,
    });
  }

  if (import.meta.hot) {
    import.meta.hot.dispose(() => {
      stopWarming();
      teardownActive();
    });
  }
}

/** Accepts `3`, `03`, `ch03` or `dwg-003` for chapter 03, and likewise for every chapter. */
function parseChapterParam(raw: string | null): ChapterId | undefined {
  if (!raw) return undefined;
  const clean = raw.trim().toLowerCase();
  return MONOGRAPH_CHAPTERS.find(
    (chapter) =>
      clean === chapter.id ||
      clean === String(Number(chapter.id)) ||
      clean === `ch${chapter.id}` ||
      clean === chapter.dwg.toLowerCase(),
  )?.id;
}

function parseBeatParam(raw: string | null, chapterId?: ChapterId): ChapterBeatId | undefined {
  if (!raw) return undefined;
  const candidates = chapterId
    ? beatsForChapter(chapterId)
    : MONOGRAPH_CHAPTERS.flatMap((chapter) => beatsForChapter(chapter.id));
  const match = candidates.find((b) => b.id === raw || b.code === raw);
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
