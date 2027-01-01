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
  inferChapterFromBeat,
  isChapterId,
} from './registry';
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
  BackpropEngine,
  formatBackpropInspectPopup,
  XOR_SAMPLES,
  type BackpropEdgeId,
  type BackpropMode,
  type BackpropNodeId,
  type BackpropPayload,
} from './ch03Backprop/backpropEngine';
export {
  BackpropView,
  type BackpropViewOptions,
} from './ch03Backprop/backpropView';
export { BAARLE_PARCELS, type BaarleParcel } from './ch04DeepLearning/baarleMap';
export { BorderMapView } from './ch04DeepLearning/borderMapView';
export {
  BorderNetEngine,
  type BorderNetConfig,
  type BorderNetPayload,
} from './ch04DeepLearning/borderNetEngine';
export {
  MONOGRAPH_CHAPTERS,
  type BackpropPassMode,
  type Chapter01BeatId,
  type Chapter01Dataset,
  type Chapter02BeatId,
  type Chapter03BeatId,
  type Chapter04BeatId,
  type Chapter05BeatId,
  type ChapterBeatId,
  type ChapterBeatSpec,
  type ChapterHandle,
  type ChapterId,
  type FoldActivation,
  type HiddenUnitCount,
  type LandscapeKind,
  type OptimizerRacerId,
} from './types';
