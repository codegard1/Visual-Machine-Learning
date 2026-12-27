import type { RendererStats, ViewPreset } from '../scene';

export type ChapterId = '01' | '02';

export type Chapter01BeatId = '01-linear' | '02-xor' | '03-fold' | '04-toy';
export type Chapter02BeatId = '01-staircase' | '02-bowl' | '03-ravine' | '04-optimizers';
export type ChapterBeatId = Chapter01BeatId | Chapter02BeatId;

export type Chapter01Dataset =
  | 'or'
  | 'and'
  | 'linear-blobs'
  | 'xor-corners'
  | 'xor-cloud'
  | 'rings';

export type FoldActivation = 'tanh' | 'relu';
export type HiddenUnitCount = 3 | 9 | 81;

export type LandscapeKind =
  | 'step-staircase'
  | 'smooth-bowl'
  | 'ravine'
  | 'saddle'
  | 'banana'
  | 'dual-minima';

export type OptimizerRacerId = 'sgd' | 'momentum' | 'rmsprop' | 'adam';

export interface ChapterMeta {
  readonly id: ChapterId;
  readonly dwg: string;
  readonly shortTitle: string;
  readonly fullTitle: string;
}

export const MONOGRAPH_CHAPTERS: readonly ChapterMeta[] = [
  {
    id: '01',
    dwg: 'DWG-001',
    shortTitle: '01 · PERCEPTRON & XOR',
    fullTitle: 'THE PERCEPTRON & THE XOR WALL',
  },
  {
    id: '02',
    dwg: 'DWG-002',
    shortTitle: '02 · LOSS & GRADIENTS',
    fullTitle: 'LOSS LANDSCAPES & GRADIENT DESCENT',
  },
];

export interface ChapterBeatSpec<TBeatId extends string = ChapterBeatId> {
  readonly id: TBeatId;
  readonly code: string;
  readonly shortLabel: string;
  readonly era: string;
  readonly title: string;
  readonly equation: string;
  readonly narrative: readonly string[];
  readonly prompt: string;
  readonly defaultView: ViewPreset;
}

/** Programmatic handle exposed on `window.__VML_CHAPTER__` for deterministic E2E inspection. */
export interface ChapterHandle {
  readonly chapterId: ChapterId;
  readonly activeBeatId: ChapterBeatId;
  readonly step: number;
  readonly accuracy: number;
  readonly errorCount: number;
  readonly loss: number;
  readonly foldMorph: number;
  readonly hiddenUnits: HiddenUnitCount;
  readonly activation: FoldActivation;
  readonly dataset: Chapter01Dataset;
  readonly landscape?: LandscapeKind;
  readonly learningRate?: number;
  selectChapter(chapterId: ChapterId): void;
  selectBeat(beatId: ChapterBeatId): void;
  setRunning(running: boolean): void;
  stepOnce(): void;
  reset(): void;
  setView(preset: ViewPreset): void;
  setFoldMorph(value: number): void;
  setActivation(activation: FoldActivation): void;
  setHiddenUnits(units: HiddenUnitCount): void;
  setDataset(dataset: Chapter01Dataset): void;
  setLinearWeights(w1: number, w2: number, bias: number): void;
  setStartWeights?(w1: number, w2: number): void;
  setLandscape?(kind: LandscapeKind): void;
  setLearningRate?(lr: number): void;
  openLab(): void;
  getStats(): RendererStats;
}
