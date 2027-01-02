import type { ChapterId } from './types';

/**
 * Chapters 02 onwards are chunks of their own, fetched when the reader first goes to them.
 * Chapter 01 is where the book opens, so its code comes with the page.
 */
const SOURCES = {
  '02': () => import('./ch02LossLandscapes/lossLandscapesChapter'),
  '03': () => import('./ch03Backprop/backpropChapter'),
  '04': () => import('./ch04DeepLearning/deepLearningChapter'),
  '05': () => import('./ch05AlexNet/alexNetChapter'),
  '06': () => import('./ch06LanguageModels/languageModelsChapter'),
} as const;

export type DeferredChapterId = keyof typeof SOURCES;
export type ChapterCode<K extends DeferredChapterId> = Awaited<ReturnType<(typeof SOURCES)[K]>>;
/** Fetches one chapter's code; replaced in tests. */
export type ChapterCodeSource = (chapterId: DeferredChapterId) => Promise<unknown>;

const arrived = new Map<DeferredChapterId, unknown>();

export function isDeferredChapter(chapterId: ChapterId): chapterId is DeferredChapterId {
  return chapterId in SOURCES;
}

const fromNetwork: ChapterCodeSource = (chapterId) => SOURCES[chapterId]();

/** The code of every chapter fetched so far is kept for the life of the page. */
export class ChapterCodeStore {
  /** Fetches in flight. A failed one is dropped, so that the next visit tries again. */
  private readonly pending = new Map<DeferredChapterId, Promise<void>>();
  private readonly source: ChapterCodeSource;
  private readonly held: Map<DeferredChapterId, unknown>;

  constructor(source?: ChapterCodeSource) {
    this.source = source ?? fromNetwork;
    // A store with a source of its own starts empty, so a test sees the fetch happen.
    this.held = source ? new Map() : arrived;
  }

  /** The chapter's code if it is here, without asking for it. */
  get<K extends DeferredChapterId>(chapterId: K): ChapterCode<K> | undefined {
    return this.held.get(chapterId) as ChapterCode<K> | undefined;
  }

  fetch(chapterId: DeferredChapterId): Promise<void> {
    if (this.held.has(chapterId)) return Promise.resolve();
    const inFlight = this.pending.get(chapterId);
    if (inFlight) return inFlight;
    const attempt = this.source(chapterId).then(
      (code) => {
        this.held.set(chapterId, code);
        this.pending.delete(chapterId);
      },
      (error: unknown) => {
        this.pending.delete(chapterId);
        throw error;
      },
    );
    this.pending.set(chapterId, attempt);
    return attempt;
  }
}

/** Fetches the whole book, after which every chapter opens at once. Used by tests. */
export async function fetchAllChapters(): Promise<void> {
  const store = new ChapterCodeStore();
  await Promise.all((Object.keys(SOURCES) as DeferredChapterId[]).map((id) => store.fetch(id)));
}
