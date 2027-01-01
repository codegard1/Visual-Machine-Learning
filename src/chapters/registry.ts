import { CHAPTER_01_BEATS } from './ch01PerceptronXor/perceptronXorBeats';
import { PerceptronXorChapter } from './ch01PerceptronXor/perceptronXorChapter';
import { CHAPTER_02_BEATS } from './ch02LossLandscapes/lossLandscapesBeats';
import { LossLandscapesChapter } from './ch02LossLandscapes/lossLandscapesChapter';
import { CHAPTER_03_BEATS } from './ch03Backprop/backpropBeats';
import { BackpropChapter } from './ch03Backprop/backpropChapter';
import type { BackpropEdgeId } from './ch03Backprop/backpropEngine';
import { BeatRoutedChapter } from './beatRouter';
import { PHOTO_BEAT_ID, PhotoBeat, type PhotoSetLoader } from './ch01PerceptronXor/photoBeat';
import { CHAPTER_04_BEATS } from './ch04DeepLearning/deepLearningBeats';
import { DeepLearningChapter } from './ch04DeepLearning/deepLearningChapter';
import { CHAPTER_05_BEATS } from './ch05AlexNet/alexNetBeats';
import { AlexNetChapter } from './ch05AlexNet/alexNetChapter';
import type { ChapterHost, ChapterModule } from './chapterModule';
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
 * `types.ts`, write its module (see `ChapterModule`), then list it in the three places below.
 * `ChapterController` needs no change.
 */

export { CHAPTER_01_BEATS, CHAPTER_02_BEATS, CHAPTER_03_BEATS, CHAPTER_04_BEATS, CHAPTER_05_BEATS };

const BEATS_BY_CHAPTER: Readonly<Record<ChapterId, readonly ChapterBeatSpec[]>> = {
  '01': CHAPTER_01_BEATS,
  '02': CHAPTER_02_BEATS,
  '03': CHAPTER_03_BEATS,
  '04': CHAPTER_04_BEATS,
  '05': CHAPTER_05_BEATS,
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

/** Every chapter of the book, built once per `ChapterController`. */
export interface ChapterModules {
  /** In reading order. */
  readonly all: readonly ChapterModule[];
  byId(chapterId: ChapterId): ChapterModule;
  /** Assembles `window.__VML_CHAPTER__` from the shell and each chapter's own state. */
  buildHandle(shell: ChapterHandleShell): ChapterHandle;
}

export interface ChapterModuleOptions {
  /** Where Chapter 01's photo beat gets its photographs; the storage API unless told otherwise. */
  readonly loadPhotoSet?: PhotoSetLoader;
}

export function createChapterModules(host: ChapterHost, options: ChapterModuleOptions = {}): ChapterModules {
  const ch01 = new PerceptronXorChapter(host);
  // Chapter 01's last beat has an engine and a view of its own, so it is staged by a module
  // of its own; the router sends every call to whichever module owns the beat on screen.
  const photos = new PhotoBeat(host, options.loadPhotoSet);
  const ch01Routed = new BeatRoutedChapter(host, CHAPTER_01_BEATS, ch01, new Map([[PHOTO_BEAT_ID, photos]]));
  const ch02 = new LossLandscapesChapter(host);
  const ch03 = new BackpropChapter(host);
  const ch04 = new DeepLearningChapter(host);
  const ch05 = new AlexNetChapter(host);
  const all: readonly ChapterModule[] = [ch01Routed, ch02, ch03, ch04, ch05];
  const byId = (chapterId: ChapterId): ChapterModule =>
    all.find((chapter) => chapter.id === chapterId) ?? ch01;

  return {
    all,
    byId,
    buildHandle(shell) {
      const active = (): ChapterModule => byId(shell.chapterId);
      return {
        get chapterId() {
          return shell.chapterId;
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
          return ch03.active ? ch03.activation : ch01.activation;
        },
        get dataset() {
          return ch01.dataset;
        },
        get landscape() {
          return ch02.landscape;
        },
        get learningRate() {
          return ch03.active ? ch03.learningRate : ch02.learningRate;
        },
        get selectedSample() {
          return ch03.selectedSample;
        },
        get passMode() {
          return ch03.passMode;
        },
        get saturationDrive() {
          return ch03.saturationDrive;
        },
        get deepActivation() {
          return ch03.deepActivation;
        },
        get deepWeightScale() {
          return ch03.deepWeightScale;
        },
        get skipConnections() {
          return ch03.skipConnections;
        },
        get layerNorm() {
          return ch03.layerNorm;
        },
        get clipGradients() {
          return ch03.clipGradients;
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
          return ch04.hiddenLayers;
        },
        get parcelsFound() {
          return ch04.parcelsFound;
        },
        get stepBudget() {
          return ch04.stepBudget;
        },
        get randomStart() {
          return ch04.randomStart;
        },
        get watchedNeuron() {
          return ch04.watched;
        },
        get convState() {
          return ch05.convState;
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
          ch03.active ? ch03.setActivation(activation) : ch01.setActivation(activation),
        setHiddenUnits: (units) => ch01.setHiddenUnits(units),
        setDataset: (dataset) => ch01.setDataset(dataset),
        setLinearWeights: (w1, w2, bias) => {
          if (!ch01.active) return;
          ch01.setLinearWeights(w1, w2, bias);
          shell.redraw();
        },
        setStartWeights: (w1, w2) => {
          if (!ch02.active) return;
          ch02.setStartWeights(w1, w2);
          shell.redraw();
        },
        setLandscape: (kind) => ch02.setLandscape(kind),
        setLearningRate: (lr) => ch02.setLearningRate(lr),
        setSelectedSample: (index) => ch03.setSelectedSample(index),
        setBackpropWeight: (edgeId, value) => ch03.setWeight(edgeId as BackpropEdgeId, value),
        setSaturationDrive: (drive) => ch03.setSaturationDrive(drive),
        setPassMode: (mode) => ch03.setPassMode(mode),
        setDeepActivation: (activation) => ch03.setDeepActivation(activation),
        setDeepWeightScale: (scale) => ch03.setDeepWeightScale(scale),
        setSkipConnections: (enabled) => ch03.setSkipConnections(enabled),
        setLayerNorm: (enabled) => ch03.setLayerNorm(enabled),
        setClipGradients: (enabled) => ch03.setClipGradients(enabled),
        triggerWave: () => ch03.triggerWave(),
        setPhotoModel: (model) => photos.setModel(model),
        setHiddenLayers: (layers) => ch04.setHiddenLayers(layers),
        setStepBudget: (steps) => ch04.setStepBudget(steps),
        newRandomStart: () => ch04.newRandomStart(),
        watchNeuron: (target) => {
          if (target) ch04.watchNeuron(target.layer, target.index);
          else ch04.watchOutput();
        },
        setTrainRegion: (region) => ch05.setTrainRegion(region),
        setConvModel: (model) => ch05.setModel(model),
        setHandKernel: (kind) => ch05.setHandKernel(kind),
        selectPicture: (set, index) => ch05.selectPicture({ set, index }),
        setAlexNetLayer: (index) => ch05.setLayer(index),
        openLab: () => shell.openLab(),
        getStats: () => shell.getStats(),
      };
    },
  };
}
