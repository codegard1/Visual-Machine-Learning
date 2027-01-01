import type { VisualizationSceneHandle } from '../../scene';
import { CATS_DOGS_PHOTO_SET_ID, loadPhotoSet, type PhotoSet } from '../../datasets/photoSet';
import type {
  ChapterHost,
  ChapterModule,
  ChapterTelemetry,
  FocusPoint,
  LiveHint,
} from '../chapterModule';
import type { Chapter01BeatId, ChapterBeatSpec } from '../types';
import { CHAPTER_01_BEATS } from './perceptronXorBeats';
import {
  PERCEPTRON_PHOTOS_PER_STEP,
  PHOTO_HIDDEN_UNITS,
  PhotoClassifierEngine,
  type PhotoClassifierPayload,
  type PhotoModel,
} from './photoClassifierEngine';
import { PhotoWallView } from './photoWallView';

export const PHOTO_BEAT_ID: Chapter01BeatId = '05-photos';
const PHOTO_STEP_INTERVAL_SEC = 0.05;
/** A model that fits its training photos but gets fewer than this share of new ones right has memorised. */
const MEMORISED_BELOW = 0.75;

/** Where the photo set stands: it is fetched the first time the beat is opened. */
export type PhotoSetStatus = 'idle' | 'loading' | 'ready' | 'missing' | 'failed';
export type PhotoSetLoader = (id: string) => Promise<PhotoSet | null>;

const formatCount = (value: number): string => value.toLocaleString('en-US');

/**
 * Chapter 01's last beat: the perceptron of the earlier beats, given 1,000 photographs of cats
 * and dogs instead of four points.
 *
 * The photos are data the app does not carry: they are fetched from the storage API when the
 * beat is first opened, and the beat says so plainly when they are not installed.
 */
export class PhotoBeat implements ChapterModule {
  readonly id = '01';
  readonly beats: readonly ChapterBeatSpec[] = CHAPTER_01_BEATS.filter((beat) => beat.id === PHOTO_BEAT_ID);

  private readonly host: ChapterHost;
  private readonly loader: PhotoSetLoader;
  private status: PhotoSetStatus = 'idle';
  private failure = '';
  private set: PhotoSet | null = null;
  private engine: PhotoClassifierEngine | null = null;
  private view: PhotoWallView | null = null;
  private snapshot: PhotoClassifierPayload | null = null;
  private model: PhotoModel = 'perceptron';
  /** Models that have completed a run on this visit to the page. */
  private readonly finishedModels = new Set<PhotoModel>();

  constructor(host: ChapterHost, loader: PhotoSetLoader = (id) => loadPhotoSet(id)) {
    this.host = host;
    this.loader = loader;
  }

  get onScreen(): boolean {
    return this.host.activeChapterId === this.id && this.host.beatId === PHOTO_BEAT_ID;
  }

  get photoSetStatus(): PhotoSetStatus {
    return this.status;
  }

  get photoModel(): PhotoModel {
    return this.model;
  }

  get step(): number {
    return this.engine?.step ?? 0;
  }

  get accuracy(): number {
    const s = this.snapshot;
    return s ? 1 - s.wrongCount / s.trainCount : 0;
  }

  /** Training photos on the wrong side. */
  get errorCount(): number {
    return this.snapshot?.wrongCount ?? 0;
  }

  /** The share of training photos wrong: this beat counts mistakes, it has no loss to show. */
  get loss(): number {
    return 1 - this.accuracy;
  }

  /** Held-out photos the model gets right, and how many there are. */
  get heldOut(): { readonly right: number; readonly count: number } {
    return { right: this.snapshot?.heldOutRight ?? 0, count: this.snapshot?.heldOutCount ?? 0 };
  }

  mount(): VisualizationSceneHandle {
    this.view = new PhotoWallView({
      onPhotoHover: (photo, clientX, clientY) => {
        const tip = this.host.explainTip;
        if (photo === null) {
          tip.hideUnpinnedVirtual();
          return;
        }
        const report = this.describePhoto(photo);
        if (report && !tip.isPinned) {
          tip.showVirtual({ id: `photo:${photo}`, ...report, clientX, clientY, pinned: false });
        }
      },
    });
    this.syncView();
    return this.view;
  }

  unmount(): void {
    this.view = null;
  }

  /** The beat opens on the single neuron, untrained and waiting for RUN. */
  applyBeat(): void {
    this.host.running = false;
    this.host.explainTip.hide();
    this.model = 'perceptron';
    this.engine?.configure({ model: this.model, seed: this.host.baseSeed });
    this.engine?.reset();
    if (this.status === 'idle') void this.load();
  }

  trainStep(): void {
    if (this.engine && !this.engine.finished) this.engine.trainStep();
  }

  stepIntervalSec(): number {
    return PHOTO_STEP_INTERVAL_SEC;
  }

  restartIfFinished(): boolean {
    if (!this.engine?.finished) return false;
    this.engine.reset();
    return true;
  }

  reset(): void {
    this.engine?.reset();
    this.host.running = false;
  }

  /** With no photos there is nothing to run, so RUN halts at once. */
  shouldAutoHalt(): boolean {
    return this.engine ? this.engine.finished : true;
  }

  publish(): ChapterTelemetry {
    const s = this.engine?.snapshot() ?? null;
    this.snapshot = s;
    if (!s) {
      return { step: 0, metricLabel: 'WRONG', metricText: '—', solved: false, readyForNext: this.status !== 'loading' && this.status !== 'idle' };
    }
    this.view?.apply(s);
    if (s.finished) this.finishedModels.add(s.model);
    const field = (name: string, text: string): void => {
      const el = this.host.controlsEl.querySelector<HTMLElement>(`[data-ch-field="${name}"]`);
      if (el) el.textContent = text;
    };
    field('photoWrong', this.wrongReadout(s));
    field('photoBest', this.bestReadout(s));
    field('photoHeldOut', this.heldOutReadout(s));
    return {
      step: s.step,
      metricLabel: 'WRONG',
      metricText: `${formatCount(s.wrongCount)} / ${formatCount(s.trainCount)}`,
      solved: s.step > 0 && s.wrongCount === 0,
      readyForNext: this.finishedModels.has('perceptron') && this.finishedModels.has('hidden'),
    };
  }

  liveHint(): LiveHint | null {
    if (this.status === 'loading' || this.status === 'idle') {
      return { text: 'Fetching the photographs…', tone: 'info' };
    }
    if (this.status === 'missing') {
      return {
        text: 'The photo set is not installed on this server. The photos are kept out of the app itself; the README explains how to install them (npm run dataset:import).',
        tone: 'warn',
      };
    }
    if (this.status === 'failed') {
      return { text: `The photo set could not be loaded: ${this.failure}`, tone: 'warn' };
    }
    const s = this.snapshot;
    const set = this.set;
    if (!s || !set) return null;
    const total = formatCount(s.trainCount);
    const [zero, one] = set.classes;
    if (s.model === 'perceptron') {
      if (s.step === 0) {
        return {
          text: `Untrained: every weight is zero, so the neuron calls every photo a ${zero} and is wrong about every ${one}.`,
          tone: 'info',
        };
      }
      if (!s.finished) {
        return {
          text: `${formatCount(s.wrongCount)} of ${total} wrong. Each correction fixes some photos and puts others back on the wrong side.`,
          tone: 'info',
        };
      }
      const passes = Math.round((s.step * PERCEPTRON_PHOTOS_PER_STEP) / s.trainCount);
      return {
        text: `Run complete: shown every photo ${passes} times, the neuron corrected itself ${formatCount(s.updates)} times and still has ${formatCount(s.wrongCount)} of ${total} on the wrong side. One flat cut cannot sort this set.`,
        tone: 'warn',
      };
    }
    if (s.step === 0) {
      return {
        text: `Untrained: ${PHOTO_HIDDEN_UNITS} hidden neurons with random weights, each making its own cut through the photos.`,
        tone: 'info',
      };
    }
    // Whether the fit carries over is read off the photos held back, never assumed.
    const heldOutShare = s.heldOutCount > 0 ? s.heldOutRight / s.heldOutCount : 0;
    const heldOut =
      s.heldOutCount === 0
        ? ''
        : ` Of ${formatCount(s.heldOutCount)} photos it was never shown it gets ${formatCount(s.heldOutRight)} right` +
          (heldOutShare < MEMORISED_BELOW
            ? `: it has memorised this set far more than it has learned what a ${zero} is.`
            : ', so what it learned carries over to new photos.');
    if (s.wrongCount === 0) {
      return { text: `All ${total} photos are on the right side after ${s.step} steps.${heldOut}`, tone: 'good' };
    }
    if (s.finished) {
      return { text: `Run complete: ${formatCount(s.wrongCount)} of ${total} still wrong.${heldOut}`, tone: 'warn' };
    }
    return {
      text: `${formatCount(s.wrongCount)} of ${total} wrong and falling: the output combines ${PHOTO_HIDDEN_UNITS} cuts instead of making one.`,
      tone: 'info',
    };
  }

  renderControls(): string {
    if (this.status !== 'ready' || !this.engine) {
      const text =
        this.status === 'missing'
          ? 'PHOTO SET NOT INSTALLED · npm run dataset:import'
          : this.status === 'failed'
            ? 'PHOTO SET FAILED TO LOAD'
            : 'FETCHING THE PHOTO SET…';
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">PHOTOS</span>
          <span class="toy-score" data-ch-field="photoStatus">${text}</span>
        </div>
      `;
    }
    const s = this.snapshot;
    const pixels = this.set!.width * this.set!.height;
    const hiddenWeights = PHOTO_HIDDEN_UNITS * pixels + PHOTO_HIDDEN_UNITS * 2 + 1;
    const modelButton = (model: PhotoModel, label: string): string =>
      `<button type="button" data-ch-photo-model="${model}" class="${this.model === model ? 'active' : ''}">${label}</button>`;
    return /* html */ `
      <div class="toy-row">
        <span class="toy-label">MODEL</span>
        ${modelButton('perceptron', `ONE NEURON · ${formatCount(pixels + 1)} WEIGHTS`)}
        ${modelButton('hidden', `ADD A HIDDEN LAYER OF ${PHOTO_HIDDEN_UNITS} · ${formatCount(hiddenWeights)} WEIGHTS`)}
      </div>
      <div class="toy-row">
        <span class="toy-label">PHOTOS</span>
        <span class="toy-score is-live" data-ch-field="photoWrong">${s ? this.wrongReadout(s) : ''}</span>
        <span class="toy-score" data-ch-field="photoBest">${s ? this.bestReadout(s) : ''}</span>
        <span class="toy-score" data-ch-field="photoHeldOut">${s ? this.heldOutReadout(s) : ''}</span>
      </div>
    `;
  }

  is3DBeat(): boolean {
    return false;
  }

  /** The wall, the strip under it and the panel beside it, seen from straight above. */
  focusFor(): FocusPoint {
    return [-0.39, 0.1, 0.44, 1.9];
  }

  handleClick(button: HTMLButtonElement): boolean {
    const model = button.dataset.chPhotoModel as PhotoModel | undefined;
    if (model !== 'perceptron' && model !== 'hidden') return false;
    this.setModel(model);
    return true;
  }

  handleInput(): void {
    // This beat has no sliders.
  }

  /** Swaps the model and starts training it from scratch. */
  setModel(model: PhotoModel): void {
    if (!this.onScreen || !this.engine) return;
    this.model = model;
    this.engine.configure({ model });
    this.engine.reset();
    this.host.publish();
    this.host.running = true;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  /** What a tooltip says about one photo of the wall. */
  describePhoto(photo: number): { readonly heading: string; readonly body: string } | null {
    const s = this.snapshot;
    const set = this.set;
    if (!s || !set || photo < 0 || photo >= set.trainCount) return null;
    const score = s.scores[photo];
    const truth = set.classes[set.labels[photo]];
    const says = set.classes[score > 0 ? 1 : 0];
    const sign = score > 0 ? 'above' : score < 0 ? 'below' : 'at';
    const verdict = s.wrong[photo] === 1 ? 'Wrong' : 'Right';
    const pixels = set.width * set.height;
    const sum =
      s.model === 'perceptron'
        ? `Its ${pixels} pixels, each multiplied by its weight and added up, come to ${score.toFixed(1)}.`
        : `Each of the ${PHOTO_HIDDEN_UNITS} hidden neurons adds up its ${pixels} pixels with weights of its own, and the output combines the ${PHOTO_HIDDEN_UNITS} results into ${score.toFixed(1)}.`;
    return {
      heading: `PHOTO ${formatCount(photo + 1)} OF ${formatCount(set.trainCount)} · A ${truth}`,
      body: `${sum} That is ${sign} zero, so the model says ${says}. ${verdict}.`,
    };
  }

  private async load(): Promise<void> {
    this.status = 'loading';
    try {
      const set = await this.loader(CATS_DOGS_PHOTO_SET_ID);
      if (set) {
        this.set = set;
        this.engine = new PhotoClassifierEngine(set, { seed: this.host.baseSeed, model: this.model });
        this.status = 'ready';
      } else {
        this.status = 'missing';
      }
    } catch (error) {
      this.failure = error instanceof Error ? error.message : String(error);
      this.status = 'failed';
    }
    this.syncView();
    if (!this.onScreen) return;
    this.host.publish();
    this.host.renderControls();
    this.host.syncPlayback();
  }

  private syncView(): void {
    const view = this.view;
    if (!view) return;
    if (this.status === 'ready' && this.set) {
      view.setPhotoSet(this.set);
      if (this.engine) view.apply(this.engine.snapshot());
    } else if (this.status === 'missing') {
      view.showNotice('THE PHOTO SET IS NOT INSTALLED ON THIS SERVER');
    } else if (this.status === 'failed') {
      view.showNotice('THE PHOTO SET COULD NOT BE LOADED');
    } else {
      view.showNotice('FETCHING THE PHOTO SET');
    }
  }

  private wrongReadout(s: PhotoClassifierPayload): string {
    return `WRONG NOW ${formatCount(s.wrongCount)} / ${formatCount(s.trainCount)}`;
  }

  private bestReadout(s: PhotoClassifierPayload): string {
    return `FEWEST SO FAR ${formatCount(s.bestWrongCount)}`;
  }

  private heldOutReadout(s: PhotoClassifierPayload): string {
    return s.heldOutCount > 0
      ? `NEW PHOTOS RIGHT ${formatCount(s.heldOutRight)} / ${formatCount(s.heldOutCount)}`
      : 'NO PHOTOS HELD BACK';
  }
}
