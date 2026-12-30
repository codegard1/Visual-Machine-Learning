export {
  beatsForChapter,
  CHAPTER_01_BEATS,
  CHAPTER_02_BEATS,
  ChapterController,
  inferChapterFromBeat,
  type ChapterControllerOptions,
  type ChapterSceneHost,
} from './chapterController';
export {
  PerceptronFoldEngine,
  type PerceptronFoldConfig,
  type SpaceFoldPayload,
} from './ch01PerceptronXor/perceptronFoldEngine';
export {
  SpaceFoldView,
  type LinearWeightsDragCallback,
  type SpaceFoldViewOptions,
} from './ch01PerceptronXor/spaceFoldView';
export {
  LossLandscapeEngine,
  type LossLandscapeConfig,
  type LossLandscapePayload,
} from './ch02LossLandscapes/lossLandscapeEngine';
export {
  LossLandscapeView,
  type LossLandscapeViewOptions,
  type StartWeightDragCallback,
} from './ch02LossLandscapes/lossLandscapeView';
export {
  MONOGRAPH_CHAPTERS,
  type Chapter01BeatId,
  type Chapter01Dataset,
  type Chapter02BeatId,
  type ChapterBeatId,
  type ChapterBeatSpec,
  type ChapterHandle,
  type ChapterId,
  type FoldActivation,
  type HiddenUnitCount,
  type LandscapeKind,
  type OptimizerRacerId,
} from './types';
