import type { RendererStats, ViewPreset } from '../scene';
import type { ConvChapterState } from './ch05AlexNet/alexNetChapter';
import type { Writer } from './ch06LanguageModels/languageEngine';
import type { LanguageChapterState } from './ch06LanguageModels/languageModelsChapter';

export type ChapterId = '01' | '02' | '03' | '04' | '05' | '06';

export type Chapter01BeatId = '01-linear' | '02-xor' | '03-fold' | '04-toy' | '05-photos';
export type Chapter02BeatId = '01-staircase' | '02-bowl' | '03-ravine' | '04-optimizers';
export type Chapter03BeatId =
  | '01-credit'
  | '02-chain'
  | '03-vanish'
  | '04-xor-backprop'
  | '05-deep'
  | '06-skip'
  | '07-norm';
export type Chapter04BeatId =
  | '01-border'
  | '02-wide'
  | '03-depth'
  | '04-inside'
  | '05-longer'
  | '06-build';
export type Chapter05BeatId =
  | '01-position'
  | '02-window'
  | '03-kernels'
  | '04-neighbours'
  | '05-alexnet';
export type Chapter06BeatId =
  | '01-pairs'
  | '02-memory'
  | '03-learned'
  | '04-write'
  | '05-edge';
export type ChapterBeatId =
  | Chapter01BeatId
  | Chapter02BeatId
  | Chapter03BeatId
  | Chapter04BeatId
  | Chapter05BeatId
  | Chapter06BeatId;

export type BackpropPassMode = 'both' | 'forward' | 'backward';
export type DeepActivation = 'sigmoid' | 'tanh' | 'relu';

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
  /** Tab label, shown after the chapter number (`01 · PERCEPTRON & XOR`). */
  readonly shortTitle: string;
  /** One word for the card's NEXT button when it leads into this chapter (`CH.02: LOSS ▸`). */
  readonly navLabel: string;
  readonly fullTitle: string;
}

export const MONOGRAPH_CHAPTERS: readonly ChapterMeta[] = [
  {
    id: '01',
    dwg: 'DWG-001',
    shortTitle: 'PERCEPTRON & XOR',
    navLabel: 'PERCEPTRON',
    fullTitle: 'THE PERCEPTRON & THE XOR WALL',
  },
  {
    id: '02',
    dwg: 'DWG-002',
    shortTitle: 'LOSS & GRADIENTS',
    navLabel: 'LOSS',
    fullTitle: 'LOSS LANDSCAPES & GRADIENT DESCENT',
  },
  {
    id: '03',
    dwg: 'DWG-003',
    shortTitle: 'BACKPROP',
    navLabel: 'BACKPROP',
    fullTitle: 'BACKPROPAGATION & THE CHAIN RULE',
  },
  {
    id: '04',
    dwg: 'DWG-004',
    shortTitle: 'DEEP LEARNING',
    navLabel: 'DEPTH',
    fullTitle: 'DEEP LEARNING & THE BAARLE BORDER',
  },
  {
    id: '05',
    dwg: 'DWG-005',
    shortTitle: 'ALEXNET',
    navLabel: 'ALEXNET',
    fullTitle: 'ALEXNET & THE SLIDING WINDOW',
  },
  {
    id: '06',
    dwg: 'DWG-006',
    shortTitle: 'LANGUAGE',
    navLabel: 'LANGUAGE',
    fullTitle: 'LANGUAGE MODELS & THE NEXT LETTER',
  },
];

/**
 * One piece of a beat equation (#45). Parts with a `gloss` become hoverable/focusable
 * symbols; joined `text` values must equal the beat's `equation` string.
 */
export interface EquationPart {
  readonly text: string;
  /** Short heading for the tooltip (defaults to `text`). */
  readonly label?: string;
  /** Plain-English meaning of this symbol. */
  readonly gloss?: string;
  /** Stage object to highlight while this symbol is inspected (see `SpaceFoldView.setEmphasis`). */
  readonly sceneKey?: string;
}

/** Optional side-note / deeper explanation opened on demand from a beat card. */
export interface ChapterDigression {
  readonly buttonLabel: string;
  readonly era: string;
  readonly title: string;
  readonly equation?: string;
  readonly sections: readonly {
    readonly heading: string;
    readonly body: string;
  }[];
}

export interface ChapterBeatSpec<TBeatId extends string = ChapterBeatId> {
  readonly id: TBeatId;
  readonly code: string;
  readonly shortLabel: string;
  readonly era: string;
  readonly title: string;
  /** One plain-English sentence a newcomer can follow, shown above the equation (#45). */
  readonly lede?: string;
  readonly equation: string;
  /** Optional symbol-by-symbol breakdown of `equation` for the interactive legend (#45). */
  readonly equationParts?: readonly EquationPart[];
  /** Paragraphs; may contain glossary markup such as `[[perceptron]]` or `[[text|id]]`. */
  readonly narrative: readonly string[];
  /** Optional on-demand digression drawer (e.g. Least Squares vs brute-force weight search). */
  readonly digression?: ChapterDigression;
  readonly prompt: string;
  readonly defaultView: ViewPreset;
}

/** Programmatic handle exposed on `window.__VML_CHAPTER__` for deterministic E2E inspection. */
export interface ChapterHandle {
  readonly chapterId: ChapterId;
  /** Whether the code of the chapter on screen has arrived. Until then its stage is empty. */
  readonly chapterReady: boolean;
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
  readonly selectedSample?: number;
  readonly passMode?: BackpropPassMode;
  readonly saturationDrive?: number;
  readonly deepActivation?: DeepActivation;
  readonly deepWeightScale?: number;
  readonly skipConnections?: boolean;
  readonly layerNorm?: boolean;
  readonly clipGradients?: boolean;
  /** Chapter 01, photo beat: whether the photo set has arrived from the storage API. */
  readonly photoSetStatus?: 'idle' | 'loading' | 'ready' | 'missing' | 'failed';
  /** Chapter 01, photo beat: the model being trained on the photos. */
  readonly photoModel?: 'perceptron' | 'hidden';
  /** Chapter 01, photo beat: photos held back from training that the model gets right. */
  readonly photosHeldOutRight?: number;
  /** Chapter 04: neurons per hidden layer of the border network, input side first. */
  readonly hiddenLayers?: readonly number[];
  /** Chapter 04: parcels of the Baarle map the network has found so far. */
  readonly parcelsFound?: number;
  /** Chapter 04: steps each run of the border network is given. */
  readonly stepBudget?: number;
  /** Chapter 04: which random start the network on screen began from (0 is the default). */
  readonly randomStart?: number;
  /** Chapter 04: the hidden neuron shown by itself, or `null` for the whole network. */
  readonly watchedNeuron?: { readonly layer: number; readonly index: number } | null;
  /** Chapter 05: the numbers on its stage (scores, kernels, the hand sweep, the AlexNet layer). */
  readonly convState?: ConvChapterState;
  /** Chapter 06: the numbers on its stage (memory, scores, words written, the letter changed). */
  readonly languageState?: LanguageChapterState;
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
  setSelectedSample?(index: number): void;
  setBackpropWeight?(edgeId: string, value: number): void;
  setSaturationDrive?(drive: number): void;
  setPassMode?(mode: BackpropPassMode): void;
  setDeepActivation?(act: DeepActivation): void;
  setDeepWeightScale?(scale: number): void;
  setSkipConnections?(enabled: boolean): void;
  setLayerNorm?(enabled: boolean): void;
  setClipGradients?(enabled: boolean): void;
  triggerWave?(): void;
  setPhotoModel?(model: 'perceptron' | 'hidden'): void;
  /** Chapter 05: where the training strokes lie. */
  setTrainRegion?(region: 'left' | 'anywhere'): void;
  /** Chapter 05: which network the kernel beat trains. */
  setConvModel?(model: 'dense' | 'conv'): void;
  /** Chapter 05: the hand-made kernel of the window beat (0 upright, 1 level, 2 rising, 3 falling). */
  setHandKernel?(kind: number): void;
  /** Chapter 05: the picture shown enlarged, from the left or right block or the gallery. */
  selectPicture?(set: 'left' | 'right' | 'gallery', index: number): void;
  /** Chapter 05: the layer of AlexNet that is marked (0 is the photograph). */
  setAlexNetLayer?(index: number): void;
  /** Chapter 06, memory beat: letters the table remembers, 1 to 5. */
  setMemory?(memory: number): void;
  /** Chapter 06, memory beat: puts the next letter of a new word to the table. */
  askNextLetter?(): void;
  /** Chapter 06, writing beat: which model writes. */
  setWriter?(writer: Writer): void;
  /** Chapter 06, edge beat: which letter is changed, counted back from the one asked for (6 is out of reach). */
  setChangedPlace?(place: number): void;
  setHiddenLayers?(layers: readonly number[]): void;
  setStepBudget?(steps: number): void;
  newRandomStart?(): void;
  /** Chapter 04: shows one hidden neuron by itself; pass `null` for the whole network again. */
  watchNeuron?(target: { readonly layer: number; readonly index: number } | null): void;
  openLab(): void;
  getStats(): RendererStats;
}
