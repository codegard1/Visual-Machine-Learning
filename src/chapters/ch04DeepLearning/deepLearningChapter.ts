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
import {
  BORDER_STEP_BUDGET,
  BorderNetEngine,
  borderSurveyPoints,
  surveyPointsPerParcel,
  type BorderNetPayload,
} from './borderNetEngine';
import { CHAPTER_04_BEATS } from './deepLearningBeats';

/** A 200-step run takes about twelve seconds. */
const BORDER_STEP_INTERVAL_SEC = 0.06;
/** A long run steps three times as fast, so 1,000 steps take about twenty seconds. */
const LONG_STEP_INTERVAL_SEC = 0.02;
/** Steps in a long run: five times the usual budget. */
export const LONG_STEP_BUDGET = 1000;
const STEP_BUDGETS: readonly number[] = [BORDER_STEP_BUDGET, LONG_STEP_BUDGET];
/** The build-your-own beat refuses shapes with more weights than this. */
export const WEIGHT_BUDGET = 1500;
const BUILD_DEPTHS: readonly number[] = [1, 2, 3, 4, 5, 6];
const BUILD_WIDTHS: readonly number[] = [4, 8, 16, 32, 64, 240];
/** Finished runs kept on the scoreboard, newest last. */
const SCOREBOARD_SIZE = 4;

const WIDE_SHAPE: readonly number[] = [240];
const DEEP_SHAPE: readonly number[] = [16, 16, 16, 16];

/** Every finished run of one shape at one step budget, by the random start it began from. */
interface ScoreEntry {
  readonly shape: string;
  readonly weights: number;
  readonly steps: number;
  readonly runs: Map<number, { readonly accuracy: number; readonly parcelsFound: number }>;
}

/** What a parcel tooltip needs to know about the network on screen. */
export interface ParcelReport {
  readonly heading: string;
  readonly body: string;
}

/**
 * Describes one parcel for its tooltip: whose it is, how many survey points fall inside it, and
 * how the network on screen is doing on it.
 */
export function describeParcel(
  index: number,
  surveyPoints: number,
  s: Pick<BorderNetPayload, 'step' | 'parcelFound' | 'parcelInsideRight' | 'parcelOutsideRight'>,
): ParcelReport {
  const parcel = BAARLE_PARCELS[index];
  const belgian = parcel.country === 'BE';
  const heading = `${parcel.name} · ${belgian ? 'BELGIAN PARCEL' : 'DUTCH PARCEL'}`;
  const where = belgian
    ? 'Belgian ground surrounded by the Netherlands.'
    : 'Dutch ground inside a Belgian parcel.';
  const sample =
    surveyPoints === 0
      ? 'No survey point falls inside it, so the network is never shown that it exists.'
      : surveyPoints === 1
        ? 'Only 1 of the 6,000 survey points falls inside it.'
        : `${surveyPoints.toLocaleString('en-US')} of the 6,000 survey points fall inside it.`;
  if (s.step === 0) return { heading, body: `${where} ${sample}` };
  const inside = Math.round(s.parcelInsideRight[index] * 100);
  const outside = Math.round(s.parcelOutsideRight[index] * 100);
  const verdict =
    s.parcelFound[index] === 1
      ? 'OUTLINED'
      : 'NOT OUTLINED: both shares must pass half';
  return {
    heading,
    body: `${where} ${sample} The network is right about ${inside}% of its inside and ${outside}% of the band around it. ${verdict}.`,
  };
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
  private showPoints = false;
  private showMisses = false;
  /** Hidden layers looked at so far on the inspector beat. */
  private readonly layersSeen = new Set<number>();
  private pointsPerParcel: Uint16Array | null = null;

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

  /** Steps each run is given. */
  get stepBudget(): number {
    return this.engine.stepBudget;
  }

  /** Which random start the network on screen began from; 0 is the one every beat opens on. */
  get randomStart(): number {
    return this.engine.start;
  }

  /** The neuron being looked at by itself, or `null` while the whole network is shown. */
  get watched(): { readonly layer: number; readonly index: number } | null {
    return this.engine.watched;
  }

  mount(): VisualizationSceneHandle {
    this.view = new BorderMapView({
      onParcelHover: (parcel, clientX, clientY) => {
        const tip = this.host.explainTip;
        if (parcel === null) {
          tip.hideUnpinnedVirtual();
          return;
        }
        if (!tip.isPinned) this.showParcelTip(parcel, clientX, clientY, false);
      },
      onParcelClick: (parcel, clientX, clientY) => {
        const tip = this.host.explainTip;
        if (parcel === null) {
          if (tip.virtualId !== null) tip.hide();
          return;
        }
        if (tip.virtualId === `parcel:${parcel}` && tip.isPinned) {
          tip.hide();
          return;
        }
        this.showParcelTip(parcel, clientX, clientY, true);
      },
    });
    this.view.setReliefMorph(this.relief, true);
    this.syncOverlays();
    return this.view;
  }

  unmount(): void {
    this.view = null;
  }

  /**
   * Each beat opens on its own network, untrained and waiting for RUN. Beat 03 goes straight
   * to the deep network when the wide one is already on the scoreboard from beat 02, and the
   * inspector beat keeps a deep network that has just been trained there.
   */
  applyBeat(): void {
    const beat = this.host.beatId;
    const inspecting = beat === '04-inside';
    const long = beat === '05-longer';
    const stepBudget = long ? LONG_STEP_BUDGET : BORDER_STEP_BUDGET;
    const shape =
      beat === '01-border'
        ? [8]
        : beat === '02-wide'
          ? [32]
          : beat === '03-depth' || long
            ? this.hasScore(WIDE_SHAPE, stepBudget)
              ? DEEP_SHAPE
              : WIDE_SHAPE
            : beat === '04-inside'
              ? DEEP_SHAPE
              : DEEP_SHAPE.slice(0, 3);
    const keepTrained =
      inspecting &&
      this.engine.step > 0 &&
      sameShape(this.engine.hiddenLayers, DEEP_SHAPE) &&
      this.engine.stepBudget === stepBudget &&
      this.engine.seed === this.host.baseSeed;
    this.relief = inspecting ? 1 : 0;
    this.view?.setReliefMorph(this.relief, true);
    this.host.explainTip.hide();
    this.layersSeen.clear();
    if (!keepTrained) {
      this.engine.configure({ hiddenLayers: shape, seed: this.host.baseSeed, start: 0, stepBudget });
      this.engine.reset();
      this.scored = false;
    }
    if (inspecting) this.watchLayer(0);
    else this.engine.watchOutput();
    this.syncOverlays();
    this.host.running = false;
  }

  /** A finished run takes no further steps: RUN starts it over. */
  trainStep(): void {
    if (!this.engine.finished) this.engine.trainStep();
  }

  stepIntervalSec(): number {
    return this.engine.stepBudget > BORDER_STEP_BUDGET ? LONG_STEP_INTERVAL_SEC : BORDER_STEP_INTERVAL_SEC;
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

    const neuronOut = this.host.controlsEl.querySelector<HTMLElement>('[data-ch-field="neuronOut"]');
    if (neuronOut) neuronOut.textContent = this.neuronReadout(s);
    this.refreshParcelTip(s);

    const beat = this.host.beatId;
    const bothAt = (steps: number): boolean =>
      this.hasScore(WIDE_SHAPE, steps) && this.hasScore(DEEP_SHAPE, steps);
    return {
      step: s.step,
      metricLabel: 'ACC',
      metricText: `${(s.accuracy * 100).toFixed(1)}%`,
      solved: s.finished,
      readyForNext:
        (beat === '01-border' && s.finished) ||
        (beat === '02-wide' && this.hasScore(WIDE_SHAPE, BORDER_STEP_BUDGET)) ||
        (beat === '03-depth' && bothAt(BORDER_STEP_BUDGET)) ||
        (beat === '04-inside' && s.finished && this.layersSeen.size >= s.hiddenLayers.length) ||
        (beat === '05-longer' && bothAt(LONG_STEP_BUDGET)),
    };
  }

  liveHint(): LiveHint | null {
    const s = this.snapshot;
    if (!s) return null;
    const watched = s.watched;
    if (watched) {
      const where = `Layer ${watched.layer + 1}, neuron ${watched.index + 1}`;
      const training = s.step === 0 ? ' The network is untrained: press RUN and watch this sheet settle.' : '';
      if (watched.activeShare === 0) {
        return {
          text: `${where} is dead: zero everywhere on the map, so it adds no fold and passes no error back.${training}`,
          tone: 'warn',
        };
      }
      if (watched.activeShare === 1) {
        return {
          text: `${where} is switched on everywhere, so its own fold lies off the map; the creases in its sheet are all inherited from the layers below.${training}`,
          tone: 'info',
        };
      }
      const shape =
        watched.layer === 0
          ? 'Its sheet is one flat ramp, switched off on one side of one straight fold.'
          : `Its white fold bends wherever it crosses a fold from ${watched.layer === 1 ? 'layer 1' : `layers 1 to ${watched.layer}`}, and its sheet carries their creases.`;
      return { text: `${where}: ${shape}${training}`, tone: 'info' };
    }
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
    const toggle = (key: 'points' | 'misses', label: string, on: boolean, title: string): string =>
      `<button type="button" class="toy-toggle${on ? ' active' : ''}" data-ch-show="${key}" aria-pressed="${on}" title="${title}">${label}</button>`;
    const status = /* html */ `
      <div class="toy-row">
        <span class="toy-label">NETWORK</span>
        <span class="toy-score">${describeShape(layers)} · ${this.engine.weightCount} WEIGHTS</span>
        <span class="toy-score is-live" data-ch-field="parcelOut">${this.snapshot ? this.parcelReadout(this.snapshot) : ''}</span>
        ${toggle('points', 'POINTS', this.showPoints, 'Show the 6,000 survey points the network learns from')}
        ${toggle('misses', 'MISSES', this.showMisses, 'Mark in red every part of the map the network gets wrong')}
      </div>
    `;
    const detailed = beat === '05-longer' || beat === '06-build';
    const scoreboard = /* html */ `
      <div class="toy-row toy-scoreboard">
        <span class="toy-label">SCORES</span>
        <div class="toy-score-table${detailed ? ' is-detailed' : ''}" data-ch-field="scoreboard">${this.scoreboardHtml()}</div>
      </div>
    `;
    const newStart = `<button type="button" data-ch-new-start title="Train the same shape again from different random starting weights">NEW START · NO. ${this.engine.start + 1}</button>`;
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

    if (beat === '04-inside') {
      const watched = this.engine.watched;
      const layerButton = (layer: number): string =>
        `<button type="button" data-ch-layer="${layer}" class="${watched?.layer === layer ? 'active' : ''}">${layer + 1}</button>`;
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">LAYER</span>
          ${layers.map((_, layer) => layerButton(layer)).join('')}
          <button type="button" data-ch-layer="out" class="${watched ? '' : 'active'}">OUTPUT</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">NEURON</span>
          <button type="button" data-ch-neuron="-1" aria-label="Previous neuron"${watched ? '' : ' disabled'}>◀</button>
          <span class="toy-score is-live" data-ch-field="neuronOut">${this.snapshot ? this.neuronReadout(this.snapshot) : ''}</span>
          <button type="button" data-ch-neuron="1" aria-label="Next neuron"${watched ? '' : ' disabled'}>▶</button>
        </div>
        ${lift}
      `;
    }

    if (beat === '05-longer') {
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">SHAPE</span>
          ${shapeButton(WIDE_SHAPE, 'WIDE 1 × 240')}
          ${shapeButton(DEEP_SHAPE, 'DEEP 4 × 16')}
          ${newStart}
        </div>
        ${status}
        ${scoreboard}
      `;
    }

    const depth = layers.length;
    const width = layers[0];
    const budgetButton = (steps: number): string =>
      `<button type="button" data-ch-steps="${steps}" class="${this.engine.stepBudget === steps ? 'active' : ''}">${steps.toLocaleString('en-US')}</button>`;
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
        <div class="toy-row">
          <span class="toy-label">STEPS</span>
          ${STEP_BUDGETS.map(budgetButton).join('')}
          ${newStart}
        </div>
      </div>
      ${lift}
      ${status}
      ${scoreboard}
    `;
  }

  is3DBeat(): boolean {
    const beat = this.host.beatId;
    return beat === '03-depth' || beat === '04-inside' || beat === '06-build';
  }

  /** The later beats have a taller dock, so they frame the map a little higher and smaller. */
  focusFor(preset: ViewPreset): FocusPoint {
    const tallDock = this.is3DBeat() || this.host.beatId === '05-longer';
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
    if (data.chSteps) {
      this.setStepBudget(Number(data.chSteps));
      return true;
    }
    if (data.chNewStart !== undefined) {
      this.newRandomStart();
      return true;
    }
    if (data.chLayer) {
      if (data.chLayer === 'out') this.watchOutput();
      else this.watchLayer(Number(data.chLayer));
      this.refreshInspector();
      return true;
    }
    if (data.chNeuron) {
      const watched = this.engine.watched;
      if (watched) {
        const width = layers[watched.layer];
        this.watchNeuron(watched.layer, (watched.index + Number(data.chNeuron) + width) % width);
      }
      return true;
    }
    if (data.chShow) {
      if (data.chShow === 'points') this.showPoints = !this.showPoints;
      else this.showMisses = !this.showMisses;
      this.syncOverlays();
      this.host.renderControls();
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

  /** Sets how many steps a run gets; the network on screen starts over, waiting for RUN. */
  setStepBudget(steps: number): void {
    if (!this.active) return;
    this.engine.configure({ stepBudget: steps });
    this.restart(false);
  }

  /** Trains the shape on screen again from different random starting weights. */
  newRandomStart(): void {
    if (!this.active) return;
    this.engine.configure({ start: this.engine.start + 1 });
    this.restart(true);
  }

  /** Singles out one hidden neuron: the stage shows its sheet instead of the network's answer. */
  watchNeuron(layer: number, index: number): void {
    if (!this.active) return;
    this.engine.watchNeuron(layer, index);
    const watched = this.engine.watched;
    if (watched) this.layersSeen.add(watched.layer);
    this.refreshInspector();
  }

  /** Back to the whole network's answer. */
  watchOutput(): void {
    if (!this.active) return;
    this.engine.watchOutput();
    this.refreshInspector();
  }

  private adopt(layers: readonly number[], run: boolean): void {
    this.engine.configure({ hiddenLayers: layers });
    this.restart(run);
  }

  private restart(run: boolean): void {
    this.engine.reset();
    this.scored = false;
    this.host.publish();
    this.host.running = run;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  /**
   * Opens a layer on the neuron that splits the map most evenly, which is the one whose fold is
   * easiest to see.
   */
  private watchLayer(layer: number): void {
    const shares = this.engine.snapshot().neuronActiveShare;
    const layers = this.engine.hiddenLayers;
    const safeLayer = Math.max(0, Math.min(layers.length - 1, layer));
    let offset = 0;
    for (let l = 0; l < safeLayer; l++) offset += layers[l];
    let best = 0;
    for (let i = 1; i < layers[safeLayer]; i++) {
      if (Math.abs(shares[offset + i] - 0.5) < Math.abs(shares[offset + best] - 0.5)) best = i;
    }
    this.engine.watchNeuron(safeLayer, best);
    this.layersSeen.add(safeLayer);
  }

  private refreshInspector(): void {
    this.host.publish();
    this.host.renderControls();
  }

  private syncOverlays(): void {
    this.view?.setMisses(this.showMisses);
    this.view?.showSurveyPoints(this.showPoints ? borderSurveyPoints(this.engine.seed) : null);
  }

  private parcelReadout(s: BorderNetPayload): string {
    const dead = s.deadNeuronCount > 0 ? ` · ${s.deadNeuronCount} DEAD` : '';
    return `PARCELS ${s.parcelsFound} / ${s.parcelCount}${dead}`;
  }

  private neuronReadout(s: BorderNetPayload): string {
    const watched = s.watched;
    if (!watched) return 'WHOLE NETWORK';
    return `${watched.index + 1} / ${s.hiddenLayers[watched.layer]} · ON OVER ${Math.round(watched.activeShare * 100)}%`;
  }

  private showParcelTip(parcel: number, clientX: number, clientY: number, pinned: boolean): void {
    const s = this.snapshot;
    if (!s) return;
    this.pointsPerParcel ??= surveyPointsPerParcel(this.engine.seed);
    const report = describeParcel(parcel, this.pointsPerParcel[parcel], s);
    this.host.explainTip.showVirtual({
      id: `parcel:${parcel}`,
      heading: report.heading,
      body: report.body,
      clientX,
      clientY,
      pinned,
    });
  }

  /** A pinned parcel tooltip follows the run instead of going stale. */
  private refreshParcelTip(s: BorderNetPayload): void {
    const tip = this.host.explainTip;
    const id = tip.virtualId;
    if (!id?.startsWith('parcel:') || !tip.isPinned || !this.pointsPerParcel) return;
    const parcel = Number(id.slice(7));
    const report = describeParcel(parcel, this.pointsPerParcel[parcel], s);
    tip.updateVirtualContent(id, report.heading, report.body);
  }

  private hasScore(shape: readonly number[], steps: number): boolean {
    const label = describeShape(shape);
    return this.scores.some((entry) => entry.shape === label && entry.steps === steps);
  }

  /**
   * One line per shape and step budget. A run from a new random start joins that line; a rerun
   * from the same start replaces its own earlier result.
   */
  private recordScore(s: BorderNetPayload): void {
    const shape = describeShape(s.hiddenLayers);
    const at = this.scores.findIndex((entry) => entry.shape === shape && entry.steps === s.stepBudget);
    const entry: ScoreEntry =
      at >= 0
        ? this.scores.splice(at, 1)[0]
        : { shape, weights: s.weightCount, steps: s.stepBudget, runs: new Map() };
    entry.runs.set(s.start, { accuracy: s.accuracy, parcelsFound: s.parcelsFound });
    this.scores.push(entry);
    if (this.scores.length > SCOREBOARD_SIZE) this.scores.shift();
  }

  /**
   * One line per shape and step budget, averaged over its random starts; the line that outlined
   * the most parcels is picked out. The later beats add the step budget and the number of runs.
   */
  private scoreboardHtml(): string {
    const beat = this.host.beatId;
    const detailed = beat === '05-longer' || beat === '06-build';
    const cells = (values: readonly string[]): string => values.map((value) => `<span>${value}</span>`).join('');
    const head = `<div class="toy-score-row is-head">${cells(
      detailed
        ? ['SHAPE', 'WEIGHTS', 'STEPS', 'RIGHT', 'PARCELS', 'RUNS']
        : ['SHAPE', 'WEIGHTS', 'MAP RIGHT', 'PARCELS'],
    )}</div>`;
    if (this.scores.length === 0) {
      return `${head}<div class="toy-score-empty">FINISHED RUNS ARE LISTED HERE</div>`;
    }
    const lines = this.scores.map((entry) => {
      const runs = [...entry.runs.values()];
      const parcels = runs.map((run) => run.parcelsFound);
      return {
        entry,
        runs: runs.length,
        accuracy: runs.reduce((sum, run) => sum + run.accuracy, 0) / runs.length,
        fewest: Math.min(...parcels),
        most: Math.max(...parcels),
      };
    });
    const most = Math.max(...lines.map((line) => line.most));
    const rows = lines.map((line) => {
      const best = most > 0 && line.most === most;
      const right = `${(line.accuracy * 100).toFixed(1)}%`;
      const parcels =
        line.fewest === line.most
          ? `${line.most} / ${BAARLE_PARCELS.length}`
          : `${line.fewest}–${line.most} / ${BAARLE_PARCELS.length}`;
      const { shape, weights, steps } = line.entry;
      return `<div class="toy-score-row${best ? ' is-best' : ''}">${cells(
        detailed
          ? [shape, String(weights), steps.toLocaleString('en-US'), right, parcels, String(line.runs)]
          : [shape, String(weights), right, parcels],
      )}</div>`;
    });
    return head + rows.join('');
  }
}
