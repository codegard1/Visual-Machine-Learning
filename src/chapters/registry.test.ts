import { beforeAll, describe, expect, it } from 'vitest';
import { fetchAllChapters } from './chapterCode';
import type { ChapterHost } from './chapterModule';
import {
  adjacentChapter,
  beatsForChapter,
  createChapterModules,
  inferChapterFromBeat,
  isChapterId,
} from './registry';
import { MONOGRAPH_CHAPTERS } from './types';

/** Chapter modules only build their engines up front, so they need no DOM to be listed. */
const stubHost = {
  baseSeed: 1958,
  activeChapterId: '01',
  beatId: '01-linear',
  running: false,
  publish: () => {},
  renderControls: () => {},
  syncPlayback: () => {},
} as unknown as ChapterHost;

// With every chapter's code fetched, chapters open at once, as they do on a second visit.
beforeAll(fetchAllChapters);

describe('chapter registry', () => {
  it('has one module per chapter of the book, in reading order', () => {
    const modules = createChapterModules(stubHost);

    expect(modules.all.map((chapter) => chapter.id)).toEqual(
      MONOGRAPH_CHAPTERS.map((chapter) => chapter.id),
    );
    for (const meta of MONOGRAPH_CHAPTERS) {
      expect(modules.byId(meta.id).id).toBe(meta.id);
      expect(modules.byId(meta.id).beats).toBe(beatsForChapter(meta.id));
      expect(beatsForChapter(meta.id).length).toBeGreaterThan(0);
    }
  });

  it('gives every beat an id that names exactly one chapter', () => {
    const allBeats = MONOGRAPH_CHAPTERS.flatMap((meta) => beatsForChapter(meta.id));

    expect(new Set(allBeats.map((beat) => beat.id)).size).toBe(allBeats.length);
    for (const meta of MONOGRAPH_CHAPTERS) {
      for (const beat of beatsForChapter(meta.id)) {
        expect(inferChapterFromBeat(beat.id)).toBe(meta.id);
      }
    }
    expect(inferChapterFromBeat(undefined)).toBeUndefined();
  });

  it('recognises chapter ids and nothing else', () => {
    expect(MONOGRAPH_CHAPTERS.every((meta) => isChapterId(meta.id))).toBe(true);
    expect(isChapterId('00')).toBe(false);
    expect(isChapterId('1')).toBe(false);
    expect(isChapterId(undefined)).toBe(false);
  });

  it('walks to the neighbouring chapter and stops at either end of the book', () => {
    const first = MONOGRAPH_CHAPTERS[0];
    const last = MONOGRAPH_CHAPTERS[MONOGRAPH_CHAPTERS.length - 1];

    expect(adjacentChapter(first.id, -1)).toBeUndefined();
    expect(adjacentChapter(last.id, 1)).toBeUndefined();
    expect(adjacentChapter(first.id, 1)).toBe(MONOGRAPH_CHAPTERS[1]);
    expect(adjacentChapter(last.id, -1)).toBe(MONOGRAPH_CHAPTERS[MONOGRAPH_CHAPTERS.length - 2]);
  });
});
