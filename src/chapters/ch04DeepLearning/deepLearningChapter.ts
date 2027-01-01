import type { ViewPreset, VisualizationSceneHandle } from '../../scene';
import {
  syncMorphSlider,
  type ChapterHost,
  type ChapterModule,
  type ChapterTelemetry,
  type FocusPoint,
  type LiveHint,
} from '../chapterModule';
import { BAARLE_PARCELS } from './baarleMap';
import { BorderMapView } from './borderMapView';
import { BorderNetEngine, type BorderNetPayload } from './borderNetEngine';
import { CHAPTER_04_BEATS } from './deepLearningBeats';

/** A 200-step run takes about twelve seconds. */
const BORDER_STEP_INTERVAL_SEC = 0.06;
/** The build-your-own beat refuses shapes with more weights than this. */
export const WEIGHT_BUDGET = 1500;
const BUILD_DEPTHS: readonly number[] = [1, 2, 3, 4, 5, 6];
const BUILD_WIDTHS: readonly number[] = [4, 8, 16, 32, 64, 240];
/** Finished runs kept on the scoreboard, newest last. */
const SCOREBOARD_SIZE = 4;

const WIDE_SHAPE: readonly number[] = [240];
const DEEP_SHAPE: readonly number[] = [16, 16, 16, 16];

interface ScoreEntry {
  readonly shape: string;
  readonly weights: number;
  readonly accuracy: number;
  readonly parcelsFound: number;
}

/** Weights and biases of a network of `depth` hidden layers of `width` neurons on 2 inputs. */
export function weightCountFor(depth: number, width: number): number {
  return 3 * width + (depth - 1) * (width * width + width) + width + 1;
}

/** `4 × 16` for four layers of 16; layers of unequal width are listed in order. */
export function describeShape(layers: readonly number[]): string {
  return layers.every((width) => width === layers[0])
    ? `${layers.length} × ${layers[0]}`
    : layers.join(' → ');
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((width, i) => width === b[i]);
}

/** Chapter 04 (`DWG-004`): depth against width on the Baarle border. */
export class DeepLearningChapter implements ChapterModule {
  readonly id = '04';
  readonly beats = CHAPTER_04_BEATS;

  private readonly host: ChapterHost;
  private readonly engine: BorderNetEngine;
  private view: BorderMapView | null = null;
  /** Scoring the map takes real work, so the first snapshot waits until the chapter is opened. */
  private snapshot: BorderNetPayload | null = null;
  /** Where the LIFT slider stands: 0 is the flat map, 1 the fully raised sheet. */
  private relief = 0;
  private readonly scores: ScoreEntry[] = [];
  /** Whether the run on screen has already been entered on the scoreboard. */
  private scored = false;

  constructor(host: ChapterHost) {
    this.host = host;
    this.engine = new BorderNetEngine({ seed: host.baseSeed });
  }

  get active(): boolean {
    return this.host.activeChapterId === this.id;
  }

  get step(): number {
    return this.engine.step;
  }

  get accuracy(): number {
    return this.snapshot?.accuracy ?? 0;
  }

  /** Parcels not yet outlined. */
  get errorCount(): number {
    return BAARLE_PARCELS.length - this.parcelsFound;
  }

  get loss(): number {
    return this.snapshot?.loss ?? 0;
  }

  get hiddenLayers(): readonly number[] {
    return this.engine.hiddenLayers;
  }

  get parcelsFound(): number {
    return this.snapshot?.parcelsFound ?? 0;
  }

  mount(): VisualizationSceneHandle {
    this.view = new BorderMapView();
    this.view.setReliefMorph(this.relief, true);
    return this.view;
  }

  unmount(): void {
    this.view = null;
  }

  /**
   * Each beat opens on its own network, untrained and waiting for RUN. Beat 03 goes straight
   * to the deep network when the wide one is already on the scoreboard from beat 02.
   */
  applyBeat(): void {
    const beat = this.host.beatId;
    const shape =
      beat === '01-border'
        ? [8]
        : beat === '02-wide'
          ? [32]
          : beat === '03-depth'
            ? this.hasScore(WIDE_SHAPE)
              ? DEEP_SHAPE
              : WIDE_SHAPE
            : DEEP_SHAPE.slice(0, 3);
    this.relief = 0;
    this.view?.setReliefMorph(0, true);
    this.engine.configure({ hiddenLayers: shape, seed: this.host.baseSeed });
    this.engine.reset();
    this.scored = false;
    this.host.running = false;
  }

  /** A finished run takes no further steps: RUN starts it over. */
  trainStep(): void {
    if (!this.engine.finished) this.engine.trainStep();
  }

  stepIntervalSec(): number {
    return BORDER_STEP_INTERVAL_SEC;
  }

  restartIfFinished(): boolean {
    if (!this.engine.finished) return false;
    this.engine.reset();
    this.scored = false;
    return true;
  }

  reset(): void {
    this.engine.reset();
    this.scored = false;
    this.host.running = false;
  }

  shouldAutoHalt(): boolean {
    return this.engine.finished;
  }

  publish(): ChapterTelemetry {
    const s = this.engine.snapshot();
    this.snapshot = s;
    this.view?.apply(s);

    const parcelOut = this.host.controlsEl.querySelector<HTMLElement>('[data-ch-field="parcelOut"]');
    if (parcelOut) parcelOut.textContent = this.parcelReadout(s);
    if (s.finished && !this.scored) {
      this.scored = true;
      this.recordScore(s);
      const board = this.host.controlsEl.querySelector<HTMLElement>('[data-ch-field="scoreboard"]');
      if (board) board.innerHTML = this.scoreboardHtml();
    }

    const beat = this.host.beatId;
    return {
      step: s.step,
      metricLabel: 'ACC',
      metricText: `${(s.accuracy * 100).toFixed(1)}%`,
      solved: s.finished,
      readyForNext:
        (beat === '01-border' && s.finished) ||
        (beat === '02-wide' && this.hasScore(WIDE_SHAPE)) ||
        (beat === '03-depth' && this.hasScore(WIDE_SHAPE) && this.hasScore(DEEP_SHAPE)),
    };
  }

  liveHint(): LiveHint | null {
    const s = this.snapshot;
    if (!s) return null;
    if (s.step === 0) {
      return { text: 'Untrained: the folds and the wash lie wherever chance put them.', tone: 'info' };
    }
    const found = BAARLE_PARCELS.filter((_, i) => s.parcelFound[i] === 1).map((parcel) => parcel.name);
    if (!s.finished) {
      return found.length > 0 ? { text: `Outlined so far: ${found.join(', ')}.`, tone: 'good' } : null;
    }
    const share = `${(s.accuracy * 100).toFixed(1)}% of the map right`;
    if (s.accuracy < 0.75) {
      const cause =
        s.deadNeuronCount > 0
          ? `${s.deadNeuronCount} of its ${s.neuronCount} neurons are dead (zero everywhere on the map), and with so few per layer there is nothing to spare.`
          : 'This network has too few folds to follow the border at all.';
      return { text: `Run stalled: ${share}. ${cause}`, tone: 'warn' };
    }
    if (found.length === 0) {
      const reason =
        s.hiddenLayers.length === 1
          ? 'Every fold runs straight across the whole map, so none can close around a parcel.'
          : 'Its folds bend, but there are too few of them to close around a parcel.';
      return { text: `Run complete: ${share}, no parcel outlined. ${reason}`, tone: 'warn' };
    }
    return {
      text: `Run complete: ${share}, ${found.length} of ${s.parcelCount} parcels outlined (${found.join(', ')}).`,
      tone: 'good',
    };
  }

  renderControls(): string {
    const beat = this.host.beatId;
    const layers = this.engine.hiddenLayers;
    const shapeButton = (shape: readonly number[], label: string): string =>
      `<button type="button" data-ch-shape="${shape.join(',')}" class="${sameShape(shape, layers) ? 'active' : ''}">${label}</button>`;
    const status = /* html */ `
      <div class="toy-row">
        <span class="toy-label">NETWORK</span>
        <span class="toy-score">${describeShape(layers)} · ${this.engine.neuronCount} NEURONS · ${this.engine.weightCount} WEIGHTS</span>
        <span class="toy-score is-live" data-ch-field="parcelOut">${this.snapshot ? this.parcelReadout(this.snapshot) : ''}</span>
      </div>
    `;
    const scoreboard = /* html */ `
      <div class="toy-row toy-scoreboard">
        <span class="toy-label">SCORES</span>
        <div class="toy-score-table" data-ch-field="scoreboard">${this.scoreboardHtml()}</div>
      </div>
    `;
    const lift = /* html */ `
      <label class="toy-slider">
        <span class="toy-label">LIFT</span>
        <span class="fold-end">MAP</span>
        <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.relief.toFixed(2)}" />
        <span class="fold-end">SHEET</span>
        <output data-ch-field="foldOut">${Math.round(this.relief * 100)}%</output>
      </label>
    `;

    if (beat === '01-border') return status;

    if (beat === '02-wide') {
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">WIDTH</span>
          ${shapeButton([8], '1 × 8')}
          ${shapeButton([32], '1 × 32')}
          ${shapeButton(WIDE_SHAPE, '1 × 240')}
        </div>
        ${status}
        ${scoreboard}
      `;
    }

    if (beat === '03-depth') {
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">SHAPE</span>
          ${shapeButton(WIDE_SHAPE, 'WIDE 1 × 240')}
          ${shapeButton(DEEP_SHAPE, 'DEEP 4 × 16')}
        </div>
        ${lift}
        ${status}
        ${scoreboard}
      `;
    }

    const depth = layers.length;
    const width = layers[0];
    const choice = (kind: 'depth' | 'width', value: number): string => {
      const weights = kind === 'depth' ? weightCountFor(value, width) : weightCountFor(depth, value);
      const over = weights > WEIGHT_BUDGET;
      const active = (kind === 'depth' ? depth : width) === value;
      const title = over
        ? `${weights} weights: over the ${WEIGHT_BUDGET}-weight budget`
        : `${weights} weights`;
      return `<button type="button" data-ch-${kind}="${value}" class="${active ? 'active' : ''}" title="${title}"${over ? ' disabled' : ''}>${value}</button>`;
    };
    return /* html */ `
      <div class="toy-grid-rows">
        <div class="toy-row">
          <span class="toy-label">DEPTH</span>
          ${BUILD_DEPTHS.map((value) => choice('depth', value)).join('')}
        </div>
        <div class="toy-row">
          <span class="toy-label">WIDTH</span>
          ${BUILD_WIDTHS.map((value) => choice('width', value)).join('')}
        </div>
      </div>
      ${lift}
      ${status}
      ${scoreboard}
    `;
  }

  is3DBeat(): boolean {
    const beat = this.host.beatId;
    return beat === '03-depth' || beat === '04-build';
  }

  /** The later beats have a taller dock, so they frame the map a little higher and smaller. */
  focusFor(preset: ViewPreset): FocusPoint {
    const tallDock = this.is3DBeat();
    if (preset === 'top') return tallDock ? [0, 0.1, 0.75, 1.22] : [0, 0.1, 0.45, 1.36];
    return tallDock ? [0, -0.9, 0, 1.15] : [0, -0.2, 0, 1.2];
  }

  handleClick(button: HTMLButtonElement): boolean {
    const data = button.dataset;
    if (data.chShape) {
      this.setHiddenLayers(data.chShape.split(',').map(Number));
      return true;
    }
    // Depth and width are chosen one after the other, so neither starts a run by itself.
    const layers = this.engine.hiddenLayers;
    if (data.chDepth) {
      this.adopt(new Array<number>(Number(data.chDepth)).fill(layers[0]), false);
      return true;
    }
    if (data.chWidth) {
      this.adopt(new Array<number>(layers.length).fill(Number(data.chWidth)), false);
      return true;
    }
    return false;
  }

  handleInput(): void {
    // The only slider here is LIFT, which ChapterController routes to `setMorph`.
  }

  setEmphasis(sceneKey: string | null): void {
    this.view?.setEmphasis(sceneKey);
  }

  getMorph(): number {
    return this.view?.getReliefMorph() ?? this.relief;
  }

  setMorph(value: number, immediate: boolean): void {
    this.relief = value;
    this.view?.setReliefMorph(value, immediate);
    syncMorphSlider(this.host.controlsEl, value);
  }

  /** Swaps in a network of this shape and starts training it from scratch. */
  setHiddenLayers(layers: readonly number[]): void {
    if (this.active) this.adopt(layers, true);
  }

  private adopt(layers: readonly number[], run: boolean): void {
    this.engine.configure({ hiddenLayers: layers });
    this.engine.reset();
    this.scored = false;
    this.host.publish();
    this.host.running = run;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  private parcelReadout(s: BorderNetPayload): string {
    return `PARCELS ${s.parcelsFound} / ${s.parcelCount}`;
  }

  private hasScore(shape: readonly number[]): boolean {
    const label = describeShape(shape);
    return this.scores.some((entry) => entry.shape === label);
  }

  /** One line per shape: a rerun replaces that shape's earlier result. */
  private recordScore(s: BorderNetPayload): void {
    const shape = describeShape(s.hiddenLayers);
    const earlier = this.scores.findIndex((entry) => entry.shape === shape);
    if (earlier >= 0) this.scores.splice(earlier, 1);
    this.scores.push({
      shape,
      weights: s.weightCount,
      accuracy: s.accuracy,
      parcelsFound: s.parcelsFound,
    });
    if (this.scores.length > SCOREBOARD_SIZE) this.scores.shift();
  }

  /** One line per finished run; the run that outlined the most parcels is picked out. */
  private scoreboardHtml(): string {
    const head =
      '<div class="toy-score-row is-head"><span>SHAPE</span><span>WEIGHTS</span><span>MAP RIGHT</span><span>PARCELS</span></div>';
    if (this.scores.length === 0) {
      return `${head}<div class="toy-score-empty">FINISHED RUNS ARE LISTED HERE</div>`;
    }
    const most = Math.max(...this.scores.map((entry) => entry.parcelsFound));
    const rows = this.scores.map((entry) => {
      const best = most > 0 && entry.parcelsFound === most;
      return `<div class="toy-score-row${best ? ' is-best' : ''}"><span>${entry.shape}</span><span>${entry.weights}</span><span>${(entry.accuracy * 100).toFixed(1)}%</span><span>${entry.parcelsFound} / ${BAARLE_PARCELS.length}</span></div>`;
    });
    return head + rows.join('');
  }
}
