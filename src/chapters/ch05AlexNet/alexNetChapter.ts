import type { ViewPreset, VisualizationSceneHandle } from '../../scene';
import type {
  ChapterHost,
  ChapterModule,
  ChapterTelemetry,
  FocusPoint,
  LiveHint,
} from '../chapterModule';
import type { Chapter05BeatId, ChapterBeatSpec } from '../types';
import { CHAPTER_05_BEATS } from './alexNetBeats';
import {
  ALEXNET_CONV_WEIGHTS,
  ALEXNET_DENSE_WEIGHTS,
  ALEXNET_LAYERS,
  ALEXNET_TOTAL_WEIGHTS,
  describeLayer,
} from './alexNetLayers';
import {
  CONV_WEIGHT_COUNT,
  ConvNetEngine,
  DENSE_WEIGHT_COUNT,
  GALLERY_PICTURES,
  WindowSweep,
  type ConvModel,
  type ConvNetPayload,
  type PictureRef,
  type TrainRegion,
} from './convNetEngine';
import { ConvStageView, type ConvStageLayout } from './convStageView';
import { MAP_CELLS, STROKE_GLYPHS, STROKE_KINDS, STROKE_NAMES } from './strokes';

const TRAIN_STEP_INTERVAL_SEC = 0.05;
const SWEEP_STEP_INTERVAL_SEC = 0.04;
const LAYER_STEP_INTERVAL_SEC = 1.1;
/** A score at or above this share of a block counts as having learned it. */
const LEARNED_SHARE = 0.9;
/** A guess among four kinds of stroke is right this often. */
const CHANCE_SHARE = 1 / STROKE_KINDS;
/** A hand kernel that never totals this much has found nothing to match. */
const MATCH_TOTAL = 2.5;
const LAST_LAYER = ALEXNET_LAYERS.length - 1;
const LAYER_BUTTONS: readonly string[] = ['INPUT', 'C1', 'C2', 'C3', 'C4', 'C5', 'D6', 'D7', 'OUT'];

const LAYOUTS: Readonly<Record<Chapter05BeatId, ConvStageLayout>> = {
  '01-position': 'wall',
  '02-window': 'window',
  '03-kernels': 'wall',
  '04-neighbours': 'neighbours',
  '05-alexnet': 'alexnet',
};

const formatCount = (value: number): string => value.toLocaleString('en-US');
const signed = (value: number): string => `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(2)}`;

/** What `window.__VML_CHAPTER__.convState` reports: the chapter's numbers, for tests. */
export interface ConvChapterState {
  readonly layout: ConvStageLayout;
  readonly model: ConvModel;
  readonly trainRegion: TrainRegion;
  readonly step: number;
  readonly weightCount: number;
  readonly trainRight: number;
  readonly leftRight: number;
  readonly rightRight: number;
  readonly selected: PictureRef;
  readonly kernelFavourite: readonly number[];
  readonly pixelSameKind: number;
  readonly featureSameKind: number;
  readonly query: number;
  readonly sweepKind: number;
  readonly sweepDone: number;
  readonly sweepPeak: number;
  readonly layer: number;
}

/**
 * Chapter 05: convolution, from one hand-made kernel to AlexNet.
 *
 * Beats 01, 03 and 04 train the two small networks of `ConvNetEngine` on pictures of strokes;
 * beat 02 slides one kernel by hand; beat 05 walks the layers of AlexNet. One view stages all
 * five, switching between four drawings.
 */
export class AlexNetChapter implements ChapterModule {
  readonly id = '05';
  readonly beats: readonly ChapterBeatSpec[] = CHAPTER_05_BEATS;

  private readonly host: ChapterHost;
  private readonly engine: ConvNetEngine;
  private readonly sweep = new WindowSweep();
  private view: ConvStageView | null = null;
  private snapshot: ConvNetPayload | null = null;
  private layer = 0;
  /** Beats whose task has been carried out on this visit to the page. */
  private readonly done = new Set<Chapter05BeatId>();
  /** Hand kernels that have completed a sweep. */
  private readonly sweptKinds = new Set<number>();

  constructor(host: ChapterHost) {
    this.host = host;
    this.engine = new ConvNetEngine({ seed: host.baseSeed, gallerySize: GALLERY_PICTURES });
  }

  private get active(): boolean {
    return this.host.activeChapterId === this.id;
  }

  private get beat(): Chapter05BeatId {
    const id = this.host.beatId as Chapter05BeatId;
    return id in LAYOUTS ? id : '01-position';
  }

  private get layout(): ConvStageLayout {
    return LAYOUTS[this.beat];
  }

  /** Whether the beat on screen trains one of the two networks. */
  private get trains(): boolean {
    return this.layout === 'wall' || this.layout === 'neighbours';
  }

  get step(): number {
    if (this.layout === 'window') return this.sweep.done;
    if (this.layout === 'alexnet') return this.layer;
    return this.engine.step;
  }

  get accuracy(): number {
    const s = this.snapshot;
    return s ? (s.left.right + s.right.right) / (s.left.count + s.right.count) : 0;
  }

  get errorCount(): number {
    const s = this.snapshot;
    return s ? s.left.count + s.right.count - s.left.right - s.right.right : 0;
  }

  get loss(): number {
    return this.snapshot?.loss ?? 0;
  }

  get convState(): ConvChapterState {
    const s = this.snapshot ?? this.engine.snapshot();
    return {
      layout: this.layout,
      // What the engine is set to now, which is what a control has just changed.
      model: this.engine.model,
      trainRegion: this.engine.trainRegion,
      step: this.engine.step,
      weightCount: this.engine.weightCount,
      trainRight: s.trainRight,
      leftRight: s.left.right,
      rightRight: s.right.right,
      selected: this.engine.selected,
      kernelFavourite: [...s.kernelFavourite],
      pixelSameKind: s.neighbours?.pixelSameKind ?? 0,
      featureSameKind: s.neighbours?.featureSameKind ?? 0,
      query: this.engine.query,
      sweepKind: this.sweep.kind,
      sweepDone: this.sweep.done,
      sweepPeak: this.sweep.peak,
      layer: this.layer,
    };
  }

  mount(): VisualizationSceneHandle {
    const left = this.engine.pictures('left');
    const right = this.engine.pictures('right');
    const gallery = this.engine.pictures('gallery');
    if (!left || !right || !gallery) throw new Error('Chapter 05 needs its three picture sets');
    this.view = new ConvStageView(
      { left, right, gallery },
      {
        onPictureHover: (picture, clientX, clientY) => {
          const tip = this.host.explainTip;
          if (picture === null) {
            tip.hideUnpinnedVirtual();
            return;
          }
          this.selectPicture(picture);
          const report = this.describePicture();
          if (report && !tip.isPinned) {
            tip.showVirtual({ id: `picture:${picture.set}:${picture.index}`, ...report, clientX, clientY, pinned: false });
          }
        },
      },
    );
    this.view.setLayout(this.layout);
    return this.view;
  }

  unmount(): void {
    this.view = null;
  }

  /** Every beat opens untrained and waiting for RUN. */
  applyBeat(): void {
    this.host.running = false;
    this.host.explainTip.hide();
    const beat = this.beat;
    if (beat === '02-window') {
      this.sweep.setKind(0);
    } else if (beat === '05-alexnet') {
      this.layer = 0;
    } else {
      this.engine.configure({
        seed: this.host.baseSeed,
        start: 0,
        model: beat === '01-position' ? 'dense' : 'conv',
        trainRegion: 'left',
        gallerySize: GALLERY_PICTURES,
      });
      this.engine.reset();
      this.engine.select(beat === '04-neighbours' ? { set: 'gallery', index: 0 } : { set: 'left', index: 0 });
    }
    this.view?.setLayout(this.layout);
  }

  trainStep(): void {
    if (this.layout === 'window') this.sweep.step();
    else if (this.layout === 'alexnet') this.layer = Math.min(LAST_LAYER, this.layer + 1);
    else this.engine.trainStep();
  }

  stepIntervalSec(): number {
    if (this.layout === 'window') return SWEEP_STEP_INTERVAL_SEC;
    if (this.layout === 'alexnet') return LAYER_STEP_INTERVAL_SEC;
    return TRAIN_STEP_INTERVAL_SEC;
  }

  private get finished(): boolean {
    if (this.layout === 'window') return this.sweep.finished;
    if (this.layout === 'alexnet') return this.layer >= LAST_LAYER;
    return this.engine.finished;
  }

  private rewind(): void {
    if (this.layout === 'window') this.sweep.reset();
    else if (this.layout === 'alexnet') this.layer = 0;
    else this.engine.reset();
  }

  restartIfFinished(): boolean {
    if (!this.finished) return false;
    this.rewind();
    return true;
  }

  reset(): void {
    this.rewind();
    this.host.running = false;
  }

  shouldAutoHalt(): boolean {
    return this.finished;
  }

  publish(): ChapterTelemetry {
    const beat = this.beat;
    const view = this.view;
    if (view && view.currentLayout !== this.layout) view.setLayout(this.layout);
    const field = (name: string, text: string): void => {
      const el = this.host.controlsEl.querySelector<HTMLElement>(`[data-ch-field="${name}"]`);
      if (el) el.textContent = text;
    };

    if (beat === '02-window') {
      view?.applySweep(this.sweep);
      if (this.sweep.finished) {
        this.sweptKinds.add(this.sweep.kind);
        this.done.add(beat);
      }
      field('convPosition', this.positionReadout());
      field('convTotal', this.totalReadout());
      field('convPeak', this.peakReadout());
      return {
        step: this.sweep.done,
        metricLabel: 'POSITION',
        metricText: `${this.sweep.done} / ${MAP_CELLS}`,
        solved: this.sweep.finished,
        readyForNext: this.done.has(beat),
      };
    }

    if (beat === '05-alexnet') {
      view?.showLayer(this.layer);
      if (this.layer >= LAST_LAYER) this.done.add(beat);
      field('convLayer', this.layerReadout());
      // STEP moves the mark without redrawing the dock, so the layer buttons are kept in step here.
      for (const button of this.host.controlsEl.querySelectorAll<HTMLButtonElement>('[data-ch-conv-layer]')) {
        button.classList.toggle('active', Number(button.dataset.chConvLayer) === this.layer);
      }
      return {
        step: this.layer,
        metricLabel: 'LAYER',
        metricText: `${this.layer} / ${LAST_LAYER}`,
        solved: this.layer >= LAST_LAYER,
        readyForNext: this.done.has(beat),
      };
    }

    const s = this.engine.snapshot();
    this.snapshot = s;
    view?.apply(s);
    if (s.finished) this.done.add(beat);
    if (beat === '04-neighbours') {
      field('convByPixels', this.pixelReadout(s));
      field('convByFeatures', this.featureReadout(s));
      const same = s.neighbours?.featureSameKind ?? 0;
      return {
        step: s.step,
        metricLabel: 'OWN-KIND MATCHES',
        metricText: `${same} / ${s.neighbours?.gallerySize ?? GALLERY_PICTURES}`,
        solved: s.finished && same === (s.neighbours?.gallerySize ?? -1),
        readyForNext: this.done.has(beat),
      };
    }
    field('convTrain', this.trainReadout(s));
    field('convLeft', this.leftReadout(s));
    field('convRight', this.rightReadout(s));
    const newRight = s.left.right + s.right.right;
    return {
      step: s.step,
      metricLabel: 'NEW PICTURES CORRECT',
      metricText: `${newRight} / ${s.left.count + s.right.count}`,
      solved: s.finished && this.learned(s.left.right, s.left.count) && this.learned(s.right.right, s.right.count),
      readyForNext: this.done.has(beat),
    };
  }

  liveHint(): LiveHint | null {
    const beat = this.beat;
    if (beat === '02-window') {
      const sweep = this.sweep;
      const name = STROKE_NAMES[sweep.kind];
      if (sweep.done === 0) {
        return {
          text: `The ${name} kernel lies on the top-left corner of the picture. Nothing there matches it, so the 25 products add up to ${signed(sweep.lastSum)}.`,
          tone: 'info',
        };
      }
      if (!sweep.finished) {
        return {
          text: `Position ${sweep.done} of ${MAP_CELLS}: the 25 products add up to ${signed(sweep.lastSum)}. The largest total so far is ${sweep.peak.toFixed(2)}.`,
          tone: 'info',
        };
      }
      const found = sweep.peak >= MATCH_TOTAL;
      const more = this.sweptKinds.size < 2 ? ' Choose another kernel and sweep again.' : '';
      return {
        text: found
          ? `Sweep complete: the ${name} kernel totals ${sweep.peak.toFixed(2)} where the window lies exactly on such a stroke, and the map is bright along it.${more}`
          : `Sweep complete: the ${name} kernel never totals more than ${sweep.peak.toFixed(2)}. This picture has no such stroke in it.${more}`,
        tone: found ? 'good' : 'warn',
      };
    }

    if (beat === '05-alexnet') {
      const layer = ALEXNET_LAYERS[this.layer];
      if (this.layer >= LAST_LAYER) {
        const share = ((ALEXNET_CONV_WEIGHTS / ALEXNET_TOTAL_WEIGHTS) * 100).toFixed(1);
        return {
          text: `1,000 answers, one per kind of object. The five kernel layers that do the looking hold ${share}% of the ${formatCount(ALEXNET_TOTAL_WEIGHTS)} weights; the three dense layers hold the other ${formatCount(ALEXNET_DENSE_WEIGHTS)}.`,
          tone: 'good',
        };
      }
      if (layer.kind === 'input') {
        return { text: `The photograph: ${formatCount(layer.outputs)} numbers, three colours for each of ${layer.side} × ${layer.side} pixels. STEP moves to the first layer.`, tone: 'info' };
      }
      if (layer.kind === 'conv') {
        return {
          text: `${layer.name}: ${layer.channels} kernels give ${layer.channels} maps of ${layer.side} × ${layer.side}, which is ${formatCount(layer.outputs)} numbers from ${formatCount(layer.weights)} weights.`,
          tone: 'info',
        };
      }
      return {
        text: `${layer.name}: no window here. Each of ${formatCount(layer.channels)} neurons has its own weight for all ${formatCount(layer.inputs)} numbers below, which takes ${formatCount(layer.weights)} weights.`,
        tone: 'warn',
      };
    }

    const s = this.snapshot;
    if (!s) return null;
    if (beat === '04-neighbours') {
      const n = s.neighbours;
      if (!n) return null;
      if (s.step === 0) {
        return {
          text: `Untrained. By pixels, ${n.pixelSameKind} of ${n.gallerySize} pictures have a closest match of their own kind. By the six numbers of six random kernels, ${n.featureSameKind} of ${n.gallerySize} already do.`,
          tone: 'info',
        };
      }
      return {
        text: `${s.finished ? 'Run complete' : `Step ${s.step}`}: by the six numbers ${n.featureSameKind} of ${n.gallerySize} pictures have a closest match of their own kind. By pixels it is still ${n.pixelSameKind}, since training does not change the pixels.`,
        tone: s.finished && n.featureSameKind > n.pixelSameKind ? 'good' : 'info',
      };
    }

    const left = `${s.left.right} of ${s.left.count}`;
    const right = `${s.right.right} of ${s.right.count}`;
    const guess = Math.round(s.right.count * CHANCE_SHARE);
    const weights = formatCount(s.weightCount);
    if (s.step === 0) {
      return {
        text:
          s.model === 'dense'
            ? `Untrained: ${weights} random weights. Of the new pictures it names ${left} correctly on the left and ${right} on the right; a guess gets ${guess}.`
            : `Untrained: six kernels of random weights, ${weights} weights in all. Of the new pictures it names ${left} correctly on the left and ${right} on the right; a guess gets ${guess}.`,
        tone: 'info',
      };
    }
    if (!s.finished) {
      return {
        text: `Step ${s.step} of ${s.stepBudget}: ${s.trainRight} of ${s.trainCount} training pictures correct, ${left} new ones on the left and ${right} on the right.`,
        tone: 'info',
      };
    }
    const leftLearned = this.learned(s.left.right, s.left.count);
    const rightLearned = this.learned(s.right.right, s.right.count);
    if (leftLearned && rightLearned) {
      return {
        text:
          s.trainRegion === 'left'
            ? `Run complete: ${left} correct on the left and ${right} on the right, a half in which it never saw a stroke, with ${weights} weights.`
            : `Run complete: ${left} correct on the left and ${right} on the right, with ${weights} weights.`,
        tone: 'good',
      };
    }
    if (s.trainRegion === 'left') {
      return {
        text: `Run complete: it knows ${s.trainRight} of its ${s.trainCount} training pictures, but only ${left} new ones from the same half and ${right} from the half it never saw. A guess gets ${guess}.`,
        tone: 'warn',
      };
    }
    return {
      text: `Run complete with training strokes everywhere: ${s.trainRight} of ${s.trainCount} training pictures, but ${left} and ${right} new ones. The same ${s.trainCount} pictures now cover twice the ground.`,
      tone: 'warn',
    };
  }

  renderControls(): string {
    const beat = this.beat;
    const row = (label: string, body: string): string =>
      `<div class="toy-row"><span class="toy-label">${label}</span>${body}</div>`;
    const score = (name: string, text: string, live = false): string =>
      `<span class="toy-score${live ? ' is-live' : ''}" data-ch-field="${name}">${text}</span>`;

    if (beat === '02-window') {
      const kernels = STROKE_NAMES.map(
        (name, kind) =>
          `<button type="button" data-ch-conv-kernel="${kind}" class="${this.sweep.kind === kind ? 'active' : ''}">${STROKE_GLYPHS[kind]} ${name}</button>`,
      ).join('');
      return (
        row('KERNEL', kernels) +
        row(
          'WINDOW',
          score('convPosition', this.positionReadout(), true) +
            score('convTotal', this.totalReadout()) +
            score('convPeak', this.peakReadout()),
        )
      );
    }

    if (beat === '05-alexnet') {
      const layers = LAYER_BUTTONS.map(
        (name, index) =>
          `<button type="button" data-ch-conv-layer="${index}" class="${this.layer === index ? 'active' : ''}">${name}</button>`,
      ).join('');
      return row('LAYER', layers) + row('WEIGHTS', score('convLayer', this.layerReadout(), true));
    }

    const s = this.snapshot ?? this.engine.snapshot();
    if (beat === '04-neighbours') {
      return (
        row(
          'PICTURE',
          `<button type="button" data-ch-conv-query="-1">◂ PREVIOUS</button>` +
            `<button type="button" data-ch-conv-query="1">NEXT ▸</button>`,
        ) +
        row(
          'OWN KIND',
          score('convByPixels', this.pixelReadout(s)) + score('convByFeatures', this.featureReadout(s), true),
        )
      );
    }

    const regionButton = (region: TrainRegion, text: string): string =>
      `<button type="button" data-ch-conv-region="${region}" class="${s.trainRegion === region ? 'active' : ''}">${text}</button>`;
    const modelButton = (model: ConvModel, text: string): string =>
      `<button type="button" data-ch-conv-model="${model}" class="${s.model === model ? 'active' : ''}">${text}</button>`;
    const network =
      beat === '03-kernels'
        ? row(
            'NETWORK',
            modelButton('conv', `SLIDING KERNELS · ${formatCount(CONV_WEIGHT_COUNT)} WEIGHTS`) +
              modelButton('dense', `DENSE · ${formatCount(DENSE_WEIGHT_COUNT)} WEIGHTS`),
          )
        : '';
    return (
      network +
      row('STROKES', regionButton('left', 'TRAIN ON THE LEFT HALF') + regionButton('anywhere', 'EVERYWHERE')) +
      row(
        'CORRECT',
        score('convTrain', this.trainReadout(s)) +
          score('convLeft', this.leftReadout(s), true) +
          score('convRight', this.rightReadout(s), true),
      )
    );
  }

  is3DBeat(): boolean {
    return this.layout === 'alexnet';
  }

  focusFor(preset: ViewPreset): FocusPoint {
    if (this.layout === 'window') return [-0.9, 0.1, 0.3, 1.9];
    // Seen at an angle the row of blocks runs corner to corner, so it is framed from further off.
    if (this.layout === 'alexnet') return preset === 'top' ? [-0.55, 0.1, 0.55, 1.9] : [0.6, 0.3, 0.9, 1.5];
    return [-0.39, 0.1, 0.44, 1.9];
  }

  handleClick(button: HTMLButtonElement): boolean {
    const data = button.dataset;
    if (data.chConvRegion === 'left' || data.chConvRegion === 'anywhere') {
      this.setTrainRegion(data.chConvRegion);
      return true;
    }
    if (data.chConvModel === 'dense' || data.chConvModel === 'conv') {
      this.setModel(data.chConvModel);
      return true;
    }
    if (data.chConvKernel !== undefined) {
      this.setHandKernel(Number(data.chConvKernel));
      return true;
    }
    if (data.chConvQuery !== undefined) {
      this.setQuery(this.engine.query + Number(data.chConvQuery));
      return true;
    }
    if (data.chConvLayer !== undefined) {
      this.setLayer(Number(data.chConvLayer));
      return true;
    }
    return false;
  }

  handleInput(): void {
    // This chapter has no sliders.
  }

  /** Where the strokes of the training pictures lie. Starts the run over. */
  setTrainRegion(region: TrainRegion): void {
    if (!this.active || this.layout !== 'wall') return;
    this.engine.configure({ trainRegion: region });
    this.restart();
  }

  /** Which of the two networks is trained, on the beat that offers both. Starts the run over. */
  setModel(model: ConvModel): void {
    if (!this.active || this.beat !== '03-kernels') return;
    this.engine.configure({ model });
    this.restart();
  }

  /** Swaps the hand-made kernel of the window beat and starts its sweep over. */
  setHandKernel(kind: number): void {
    if (!this.active || this.layout !== 'window' || !Number.isInteger(kind)) return;
    this.sweep.setKind(kind);
    this.refresh(false);
  }

  /** Chooses the gallery picture the neighbour beat asks about. */
  setQuery(index: number): void {
    if (!this.active || this.layout !== 'neighbours' || !Number.isInteger(index)) return;
    this.engine.setQuery(index);
    this.host.publish();
  }

  /** Chooses the picture shown enlarged beside the wall. */
  selectPicture(picture: PictureRef): void {
    if (!this.active || !this.trains || !Number.isInteger(picture.index)) return;
    if ((picture.set === 'gallery') !== (this.layout === 'neighbours')) return;
    const shown = this.engine.selected;
    if (shown.set === picture.set && shown.index === picture.index) return;
    this.engine.select(picture);
    this.host.publish();
  }

  /** Marks one layer of AlexNet: 0 is the photograph and 8 the 1,000 answers. */
  setLayer(index: number): void {
    if (!this.active || this.layout !== 'alexnet' || !Number.isInteger(index)) return;
    this.layer = Math.min(LAST_LAYER, Math.max(0, index));
    this.refresh(false);
  }

  /** What the tooltip says about the picture shown enlarged. */
  describePicture(): { readonly heading: string; readonly body: string } | null {
    const s = this.snapshot;
    if (!s) return null;
    const kind = STROKE_NAMES[s.selectedKind].toLowerCase();
    if (this.layout === 'neighbours') {
      const n = s.neighbours;
      if (!n) return null;
      const set = this.engine.pictures('gallery');
      const own = (nearest: Int32Array): number =>
        set ? [...nearest].filter((picture) => picture >= 0 && set.kinds[picture] === s.selectedKind).length : 0;
      return {
        heading: `A ${kind} stroke`,
        body: `Of its five closest pictures, ${own(n.byPixels)} are ${kind} strokes when pixels are compared and ${own(n.byFeatures)} when the six numbers are.`,
      };
    }
    const says = STROKE_NAMES[s.selectedPredicted].toLowerCase();
    const share = Math.round(s.probabilities[s.selectedPredicted] * 100);
    const where = s.selected.set === 'left' ? 'left' : 'right';
    return {
      heading: `A ${kind} stroke in the ${where} half`,
      body: `The network says ${says}, with ${share}% of its four answers. ${s.selectedPredicted === s.selectedKind ? 'Correct.' : 'Wrong.'}`,
    };
  }

  private learned(right: number, count: number): boolean {
    return right >= count * LEARNED_SHARE;
  }

  private restart(): void {
    this.engine.reset();
    this.refresh(false);
  }

  private refresh(run: boolean): void {
    this.host.publish();
    this.host.running = run;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  private trainReadout(s: ConvNetPayload): string {
    return `TRAINING ${s.trainRight} / ${s.trainCount}`;
  }

  private leftReadout(s: ConvNetPayload): string {
    return `NEW, LEFT ${s.left.right} / ${s.left.count}`;
  }

  private rightReadout(s: ConvNetPayload): string {
    return `NEW, RIGHT ${s.right.right} / ${s.right.count}`;
  }

  private pixelReadout(s: ConvNetPayload): string {
    return `BY PIXELS ${s.neighbours?.pixelSameKind ?? 0} / ${s.neighbours?.gallerySize ?? GALLERY_PICTURES}`;
  }

  private featureReadout(s: ConvNetPayload): string {
    return `BY THE SIX NUMBERS ${s.neighbours?.featureSameKind ?? 0} / ${s.neighbours?.gallerySize ?? GALLERY_PICTURES}`;
  }

  private positionReadout(): string {
    return `POSITION ${this.sweep.done} / ${MAP_CELLS}`;
  }

  private totalReadout(): string {
    return `TOTAL ${signed(this.sweep.lastSum)}`;
  }

  private peakReadout(): string {
    return `LARGEST ${this.sweep.peak.toFixed(2)}`;
  }

  private layerReadout(): string {
    const layer = ALEXNET_LAYERS[this.layer];
    if (layer.kind === 'input') return `${describeLayer(this.layer)[1]}`;
    return `${layer.name} · ${formatCount(layer.weights)} OF ${formatCount(ALEXNET_TOTAL_WEIGHTS)}`;
  }
}
