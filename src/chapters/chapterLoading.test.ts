// @vitest-environment happy-dom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ChapterController, type ChapterControllerOptions, type ChapterSceneHost } from './chapterController';
import type { ChapterHandle, ChapterId } from './types';

/** Lets a test decide when each chapter's code arrives, and whether it does. */
function manualSource() {
  const waiting = new Map<ChapterId, { arrive: () => Promise<void>; fail: () => Promise<void> }>();
  const asked: ChapterId[] = [];
  const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));
  const real = {
    '02': () => import('./ch02LossLandscapes/lossLandscapesChapter'),
    '03': () => import('./ch03Backprop/backpropChapter'),
    '04': () => import('./ch04DeepLearning/deepLearningChapter'),
    '05': () => import('./ch05AlexNet/alexNetChapter'),
  } as Record<ChapterId, () => Promise<unknown>>;
  const source: ChapterControllerOptions['chapterCode'] = (id) => {
    asked.push(id);
    return new Promise((resolve, reject) => {
      waiting.set(id, {
        arrive: async () => {
          resolve(await real[id]());
          await settle();
        },
        fail: async () => {
          reject(new Error('offline'));
          await settle();
        },
      });
    });
  };
  return { source, asked, arrive: (id: ChapterId) => waiting.get(id)!.arrive(), fail: (id: ChapterId) => waiting.get(id)!.fail() };
}

describe('chapters fetched when they are opened', () => {
  let root: HTMLElement;
  let mounted: string[];
  let controller: ChapterController | null = null;

  beforeEach(() => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      clearRect: () => {},
      fillText: () => {},
      measureText: (text: string) => ({ width: text.length * 14 }),
    } as unknown as CanvasRenderingContext2D);
    root = document.createElement('div');
    document.body.appendChild(root);
    mounted = [];
  });

  afterEach(() => {
    controller?.dispose();
    controller = null;
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  const open = (options: Partial<ChapterControllerOptions>): ChapterHandle => {
    const scene: ChapterSceneHost = {
      mountScene: (view) => mounted.push(view?.root.name ?? 'none'),
      setView() {},
      focusPoint() {},
      setOption() {},
      update() {},
      render() {},
      getStats: () => ({ drawCalls: 1, triangles: 1, lines: 1, points: 0, geometries: 1, textures: 1 }),
      dispose() {},
    };
    controller = new ChapterController({ root, createSceneController: () => scene, loadPhotoSet: async () => null, ...options });
    return controller.createHandle();
  };
  const text = (field: string): string => root.querySelector(`[data-ch-field="${field}"]`)!.textContent ?? '';
  const press = (selector: string): void => root.querySelector<HTMLButtonElement>(selector)!.click();

  it('opens Chapter 01 without fetching anything', () => {
    const code = manualSource();
    const handle = open({ chapterCode: code.source });
    expect(handle.chapterReady).toBe(true);
    expect(code.asked).toEqual([]);
  });

  it('shows the text at once and the stage when the code arrives', async () => {
    const code = manualSource();
    const handle = open({ chapterCode: code.source });
    press('[data-chapter-tab="03"]');

    expect(handle.chapterReady).toBe(false);
    expect(handle.activeBeatId).toBe('01-credit');
    expect(text('prose').length).toBeGreaterThan(50);
    expect(text('liveHint')).toBe('Loading the stage of Chapter 03…');
    expect(mounted.at(-1)).toBe('pending-chapter');
    // Nothing the reader presses meanwhile may throw or start a run.
    press('[data-chapter-action="step"]');
    press('[data-chapter-action="reset"]');
    expect(handle.step).toBe(0);
    // Moving on inside the chapter is remembered.
    press('[data-beat-tab="03-vanish"]');

    await code.arrive('03');
    expect(handle.chapterReady).toBe(true);
    expect(mounted.at(-1)).not.toBe('pending-chapter');
    expect(handle.activeBeatId).toBe('03-vanish');
    expect(handle.saturationDrive).toBeGreaterThan(0);
    expect(text('liveHint')).not.toContain('Loading');
    expect(root.querySelectorAll('[data-ch-field="contextControls"] button').length).toBeGreaterThan(0);
  });

  it('keeps what a deep link asked for until the chapter is there', async () => {
    const code = manualSource();
    const handle = open({
      chapterCode: code.source,
      initialBeatId: '02-bowl',
      initialStep: 5,
      initialPaused: true,
    });
    expect(handle.step).toBe(0);
    await code.arrive('02');
    expect(handle.activeBeatId).toBe('02-bowl');
    expect(handle.step).toBe(5);
    expect(root.querySelector('[data-chapter-action="play"]')!.textContent).toBe('RUN');
  });

  it('does not pull the reader back to a chapter they have left', async () => {
    const code = manualSource();
    const handle = open({ chapterCode: code.source });
    handle.selectChapter('02');
    handle.selectChapter('01');
    const before = mounted.length;
    await code.arrive('02');
    expect(handle.chapterId).toBe('01');
    expect(mounted.length).toBe(before);
    // The code is kept, so the next visit does not wait or ask again.
    handle.selectChapter('02');
    expect(handle.chapterReady).toBe(true);
    expect(code.asked).toEqual(['02']);
  });

  it('says so when the code does not arrive, lets the reader move on, and tries again on return', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const code = manualSource();
    const handle = open({ chapterCode: code.source });
    handle.selectChapter('02');
    await code.fail('02');
    expect(text('liveHint')).toContain('did not arrive');
    expect(root.querySelector('[data-ch-pending="reload"]')).not.toBeNull();
    expect(root.querySelector('[data-chapter-action="next-beat"]')!.classList.contains('is-ready')).toBe(true);

    handle.selectChapter('01');
    handle.selectChapter('02');
    expect(text('liveHint')).toContain('Loading');
    await code.arrive('02');
    expect(handle.chapterReady).toBe(true);
    expect(code.asked).toEqual(['02', '02']);
  });

  it('fetches ahead when the reader points at a tab or reaches the last beat', () => {
    const code = manualSource();
    const handle = open({ chapterCode: code.source });
    root
      .querySelector('[data-chapter-tab="04"]')!
      .dispatchEvent(new Event('pointerover', { bubbles: true }));
    expect(code.asked).toEqual(['04']);
    expect(handle.chapterId).toBe('01');
    handle.selectBeat('05-photos');
    expect(code.asked).toEqual(['04', '02']);
  });
});
