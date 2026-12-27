import type { RendererStats, ViewPreset } from '../scene';

export type ChapterBeatId = '01-linear' | '02-xor' | '03-fold' | '04-toy';

export type Chapter01Dataset =
  | 'or'
  | 'and'
  | 'linear-blobs'
  | 'xor-corners'
  | 'xor-cloud'
  | 'rings';

export type FoldActivation = 'tanh' | 'relu';
export type HiddenUnitCount = 3 | 9 | 81;

export interface ChapterBeatSpec {
  readonly id: ChapterBeatId;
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
  readonly chapterId: string;
  readonly activeBeatId: ChapterBeatId;
  readonly step: number;
  readonly accuracy: number;
  readonly errorCount: number;
  readonly foldMorph: number;
  readonly hiddenUnits: HiddenUnitCount;
  readonly activation: FoldActivation;
  readonly dataset: Chapter01Dataset;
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
  openLab(): void;
  getStats(): RendererStats;
}
