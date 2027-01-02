import { CHAPTER_01_BEATS } from './ch01PerceptronXor/perceptronXorBeats';
import { PerceptronXorChapter } from './ch01PerceptronXor/perceptronXorChapter';
import { CHAPTER_02_BEATS } from './ch02LossLandscapes/lossLandscapesBeats';
import { CHAPTER_03_BEATS } from './ch03Backprop/backpropBeats';
import type { BackpropEdgeId } from './ch03Backprop/backpropEngine';
import { BeatRoutedChapter } from './beatRouter';
import { PHOTO_BEAT_ID, PhotoBeat, type PhotoSetLoader } from './ch01PerceptronXor/photoBeat';
import { CHAPTER_04_BEATS } from './ch04DeepLearning/deepLearningBeats';
import { CHAPTER_05_BEATS } from './ch05AlexNet/alexNetBeats';
import {
  ChapterCodeStore,
  isDeferredChapter,
  type ChapterCode,
  type ChapterCodeSource,
  type DeferredChapterId,
} from './chapterCode';
import { CHAPTER_06_BEATS } from './ch06LanguageModels/languageModelsBeats';
import type { ChapterHost, ChapterModule } from './chapterModule';
import { PendingChapter } from './pendingChapter';
import {
  MONOGRAPH_CHAPTERS,
  type ChapterBeatId,
  type ChapterBeatSpec,
  type ChapterHandle,
  type ChapterId,
  type ChapterMeta,
} from './types';

/*
 * The one file that knows every chapter. To add a chapter: give it an id and beat ids in
 * `types.ts`, write its module (see `ChapterModule`), list its code in `chapterCode.ts`, then list
 * it in the three places below. `ChapterController` needs no change.
 *
 * Import only types and beat text from Chapters 02 onwards here: a value import would put the
 * chapter's code back into the chunk every reader downloads.
 */

export {
  CHAPTER_01_BEATS,
  CHAPTER_02_BEATS,
  CHAPTER_03_BEATS,
  CHAPTER_04_BEATS,
  CHAPTER_05_BEATS,
  CHAPTER_06_BEATS,
};

const BEATS_BY_CHAPTER: Readonly<Record<ChapterId, readonly ChapterBeatSpec[]>> = {
  '01': CHAPTER_01_BEATS,
  '02': CHAPTER_02_BEATS,
  '03': CHAPTER_03_BEATS,
  '04': CHAPTER_04_BEATS,
  '05': CHAPTER_05_BEATS,
  '06': CHAPTER_06_BEATS,
};

export function isChapterId(value: string | undefined): value is ChapterId {
  return MONOGRAPH_CHAPTERS.some((chapter) => chapter.id === value);
}

export function beatsForChapter(chapterId: ChapterId): readonly ChapterBeatSpec[] {
  return BEATS_BY_CHAPTER[chapterId] ?? CHAPTER_01_BEATS;
}

/** Beat ids are unique across the whole book, so a beat names its chapter. */
export function inferChapterFromBeat(beatId: ChapterBeatId | undefined): ChapterId | undefined {
  if (!beatId) return undefined;
  return MONOGRAPH_CHAPTERS.find((chapter) =>
    beatsForChapter(chapter.id).some((beat) => beat.id === beatId),
  )?.id;
}

/** The chapter before (-1) or after (+1) `chapterId` in reading order, if there is one. */
export function adjacentChapter(chapterId: ChapterId, delta: -1 | 1): ChapterMeta | undefined {
  const index = MONOGRAPH_CHAPTERS.findIndex((chapter) => chapter.id === chapterId);
  return index < 0 ? undefined : MONOGRAPH_CHAPTERS[index + delta];
}

/** The chapter-independent half of the inspection handle, supplied by `ChapterController`. */
export interface ChapterHandleShell
  extends Pick<
    ChapterHandle,
    | 'chapterId'
    | 'chapterReady'
    | 'activeBeatId'
    | 'selectChapter'
    | 'selectBeat'
    | 'setRunning'
    | 'stepOnce'
    | 'reset'
    | 'setView'
    | 'setFoldMorph'
    | 'openLab'
    | 'getStats'
  > {
  /** Draws a short frame at once, so a change made through the handle is on screen. */
  redraw(): void;
}

/** Every chapter of the book, each built once per `ChapterController`, when its code is there. */
export interface ChapterModules {
  /** The chapters whose code has arrived, in reading order. */
  readonly all: readonly ChapterModule[];
  /** The chapter, or a stand-in with an empty stage while its code is on the way. */
  byId(chapterId: ChapterId): ChapterModule;
  isReady(chapterId: ChapterId): boolean;
  /**
   * Fetches a chapter's code. After a failure `byId` still answers with the stand-in, which
   * then says what happened; calling `fetch` again tries again.
   */
  fetch(chapterId: ChapterId): Promise<void>;
  /** Assembles `window.__VML_CHAPTER__` from the shell and each chapter's own state. */
  buildHandle(shell: ChapterHandleShell): ChapterHandle;
}

export interface ChapterModuleOptions {
  /** Where Chapter 01's photo beat gets its photographs; the storage API unless told otherwise. */
  readonly loadPhotoSet?: PhotoSetLoader;
  /** Test hook: where the code of Chapters 02 onwards comes from. */
  readonly chapterCode?: ChapterCodeSource;
}

export function createChapterModules(host: ChapterHost, options: ChapterModuleOptions = {}): ChapterModules {
  const ch01 = new PerceptronXorChapter(host);
  // Chapter 01's last beat has an engine and a view of its own, so it is staged by a module
  // of its own; the router sends every call to whichever module owns the beat on screen.
  const photos = new PhotoBeat(host, options.loadPhotoSet);
  const ch01Routed = new BeatRoutedChapter(host, CHAPTER_01_BEATS, ch01, new Map([[PHOTO_BEAT_ID, photos]]));

  const code = new ChapterCodeStore(options.chapterCode);
  /** Builds a chapter the first time it is asked for with its code present. */
  const deferred = <K extends DeferredChapterId, M extends ChapterModule>(
    id: K,
    build: (module: ChapterCode<K>) => M,
  ): (() => M | undefined) => {
    let built: M | undefined;
    return () => {
      const module = built ? undefined : code.get(id);
      if (module) built = build(module);
      return built;
    };
  };
  const ch02 = deferred('02', ({ LossLandscapesChapter }) => new LossLandscapesChapter(host));
  const ch03 = deferred('03', ({ BackpropChapter }) => new BackpropChapter(host));
  const ch04 = deferred('04', ({ DeepLearningChapter }) => new DeepLearningChapter(host));
  const ch05 = deferred('05', ({ AlexNetChapter }) => new AlexNetChapter(host));
  const ch06 = deferred('06', ({ LanguageModelsChapter }) => new LanguageModelsChapter(host));
  const chapters: Readonly<Record<ChapterId, () => ChapterModule | undefined>> = {
    '01': () => ch01Routed,
    '02': ch02,
    '03': ch03,
    '04': ch04,
    '05': ch05,
    '06': ch06,
  };
  const pending = new Map<ChapterId, PendingChapter>();
  const standIn = (chapterId: ChapterId): PendingChapter => {
    let module = pending.get(chapterId);
    if (!module) {
      module = new PendingChapter(host, chapterId, beatsForChapter(chapterId));
      pending.set(chapterId, module);
    }
    return module;
  };
  const byId = (chapterId: ChapterId): ChapterModule => chapters[chapterId]() ?? standIn(chapterId);

  return {
    get all() {
      return MONOGRAPH_CHAPTERS.flatMap((meta) => chapters[meta.id]() ?? []);
    },
    byId,
    isReady: (chapterId) => chapters[chapterId]() !== undefined,
    async fetch(chapterId) {
      if (!isDeferredChapter(chapterId)) return;
      standIn(chapterId).failed = false;
      try {
        await code.fetch(chapterId);
      } catch (error) {
        standIn(chapterId).failed = true;
        throw error;
      }
    },
    buildHandle(shell) {
      const active = (): ChapterModule => byId(shell.chapterId);
      return {
        get chapterId() {
          return shell.chapterId;
        },
        get chapterReady() {
          return shell.chapterReady;
        },
        get activeBeatId() {
          return shell.activeBeatId;
        },
        get step() {
          return active().step;
        },
        get accuracy() {
          return active().accuracy;
        },
        get errorCount() {
          return active().errorCount;
        },
        get loss() {
          return active().loss;
        },
        get foldMorph() {
          return active().getMorph?.() ?? 1;
        },
        get hiddenUnits() {
          return ch01.hiddenUnits;
        },
        // Chapters 01 and 03 both have a unit activation; the one on screen answers.
        get activation() {
          return ch03()?.active ? ch03()!.activation : ch01.activation;
        },
        get dataset() {
          return ch01.dataset;
        },
        get landscape() {
          return ch02()?.landscape;
        },
        get learningRate() {
          return ch03()?.active ? ch03()!.learningRate : ch02()?.learningRate;
        },
        get selectedSample() {
          return ch03()?.selectedSample;
        },
        get passMode() {
          return ch03()?.passMode;
        },
        get saturationDrive() {
          return ch03()?.saturationDrive;
        },
        get deepActivation() {
          return ch03()?.deepActivation;
        },
        get deepWeightScale() {
          return ch03()?.deepWeightScale;
        },
        get skipConnections() {
          return ch03()?.skipConnections;
        },
        get layerNorm() {
          return ch03()?.layerNorm;
        },
        get clipGradients() {
          return ch03()?.clipGradients;
        },
        get photoSetStatus() {
          return photos.photoSetStatus;
        },
        get photoModel() {
          return photos.photoModel;
        },
        get photosHeldOutRight() {
          return photos.heldOut.right;
        },
        get hiddenLayers() {
          return ch04()?.hiddenLayers;
        },
        get parcelsFound() {
          return ch04()?.parcelsFound;
        },
        get stepBudget() {
          return ch04()?.stepBudget;
        },
        get randomStart() {
          return ch04()?.randomStart;
        },
        get watchedNeuron() {
          return ch04()?.watched;
        },
        get convState() {
          return ch05()?.convState;
        },
        get languageState() {
          return ch06()?.languageState;
        },
        selectChapter: (chapterId) => shell.selectChapter(chapterId),
        selectBeat: (beatId) => shell.selectBeat(beatId),
        setRunning: (running) => shell.setRunning(running),
        stepOnce: () => shell.stepOnce(),
        reset: () => shell.reset(),
        setView: (preset) => shell.setView(preset),
        setFoldMorph: (value) => shell.setFoldMorph(value),
        // Each chapter's setters ignore the call unless that chapter is on screen.
        setActivation: (activation) =>
          ch03()?.active ? ch03()!.setActivation(activation) : ch01.setActivation(activation),
        setHiddenUnits: (units) => ch01.setHiddenUnits(units),
        setDataset: (dataset) => ch01.setDataset(dataset),
        setLinearWeights: (w1, w2, bias) => {
          if (!ch01.active) return;
          ch01.setLinearWeights(w1, w2, bias);
          shell.redraw();
        },
        setStartWeights: (w1, w2) => {
          if (!ch02()?.active) return;
          ch02()!.setStartWeights(w1, w2);
          shell.redraw();
        },
        setLandscape: (kind) => ch02()?.setLandscape(kind),
        setLearningRate: (lr) => ch02()?.setLearningRate(lr),
        setSelectedSample: (index) => ch03()?.setSelectedSample(index),
        setBackpropWeight: (edgeId, value) => ch03()?.setWeight(edgeId as BackpropEdgeId, value),
        setSaturationDrive: (drive) => ch03()?.setSaturationDrive(drive),
        setPassMode: (mode) => ch03()?.setPassMode(mode),
        setDeepActivation: (activation) => ch03()?.setDeepActivation(activation),
        setDeepWeightScale: (scale) => ch03()?.setDeepWeightScale(scale),
        setSkipConnections: (enabled) => ch03()?.setSkipConnections(enabled),
        setLayerNorm: (enabled) => ch03()?.setLayerNorm(enabled),
        setClipGradients: (enabled) => ch03()?.setClipGradients(enabled),
        triggerWave: () => ch03()?.triggerWave(),
        setPhotoModel: (model) => photos.setModel(model),
        setHiddenLayers: (layers) => ch04()?.setHiddenLayers(layers),
        setStepBudget: (steps) => ch04()?.setStepBudget(steps),
        newRandomStart: () => ch04()?.newRandomStart(),
        watchNeuron: (target) => {
          if (target) ch04()?.watchNeuron(target.layer, target.index);
          else ch04()?.watchOutput();
        },
        setTrainRegion: (region) => ch05()?.setTrainRegion(region),
        setConvModel: (model) => ch05()?.setModel(model),
        setHandKernel: (kind) => ch05()?.setHandKernel(kind),
        selectPicture: (set, index) => ch05()?.selectPicture({ set, index }),
        setAlexNetLayer: (index) => ch05()?.setLayer(index),
        setMemory: (memory) => ch06()?.setMemory(memory),
        askNextLetter: () => ch06()?.askNext(),
        setWriter: (writer) => ch06()?.setWriter(writer),
        setChangedPlace: (place) => ch06()?.setPlace(place),
        openLab: () => shell.openLab(),
        getStats: () => shell.getStats(),
      };
    },
  };
}
