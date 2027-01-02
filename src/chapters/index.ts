export {
  ChapterController,
  type ChapterControllerOptions,
  type ChapterSceneHost,
} from './chapterController';
export type {
  ChapterHost,
  ChapterModule,
  ChapterTelemetry,
  FocusPoint,
  LiveHint,
} from './chapterModule';
export {
  beatsForChapter,
  CHAPTER_01_BEATS,
  CHAPTER_02_BEATS,
  CHAPTER_03_BEATS,
  CHAPTER_04_BEATS,
  CHAPTER_05_BEATS,
  CHAPTER_06_BEATS,
  inferChapterFromBeat,
  isChapterId,
} from './registry';
export {
  MONOGRAPH_CHAPTERS,
  type BackpropPassMode,
  type Chapter01BeatId,
  type Chapter01Dataset,
  type Chapter02BeatId,
  type Chapter03BeatId,
  type Chapter04BeatId,
  type Chapter05BeatId,
  type Chapter06BeatId,
  type ChapterBeatId,
  type ChapterBeatSpec,
  type ChapterHandle,
  type ChapterId,
  type FoldActivation,
  type HiddenUnitCount,
  type LandscapeKind,
  type OptimizerRacerId,
} from './types';
