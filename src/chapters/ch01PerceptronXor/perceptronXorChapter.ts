import type { ViewPreset, VisualizationSceneHandle } from '../../scene';
import {
  syncMorphSlider,
  type ChapterHost,
  type ChapterModule,
  type ChapterTelemetry,
  type FocusPoint,
  type LiveHint,
} from '../chapterModule';
import type { Chapter01Dataset, FoldActivation, HiddenUnitCount } from '../types';
import { PerceptronFoldEngine, type SpaceFoldPayload } from './perceptronFoldEngine';
import { CHAPTER_01_BEATS } from './perceptronXorBeats';
import { SpaceFoldView } from './spaceFoldView';

const PERCEPTRON_STEP_INTERVAL_SEC = 0.38;
const MLP_STEP_INTERVAL_SEC = 0.08;
const FOLD_REVEAL_RATE_PER_SEC = 0.95;

/** Chapter 01 (`DWG-001`): the perceptron, the XOR wall, and folding the plane into 3D. */
export class PerceptronXorChapter implements ChapterModule {
  readonly id = '01';
  readonly beats = CHAPTER_01_BEATS;

  private readonly host: ChapterHost;
  private readonly engine: PerceptronFoldEngine;
  private view: SpaceFoldView | null = null;
  private snapshot: SpaceFoldPayload;
  /** The fold beat opens flat and unfolds by itself until the reader takes the slider. */
  private revealActive = false;
  /** Where the SPACE FOLD slider stands: 0 is the flat plane, 1 is fully folded into 3D. */
  private morph = 1;

  constructor(host: ChapterHost) {
    this.host = host;
    this.engine = new PerceptronFoldEngine({ seed: host.baseSeed });
    this.snapshot = this.engine.snapshot();
  }

  get active(): boolean {
    return this.host.activeChapterId === this.id;
  }

  get step(): number {
    return this.engine.step;
  }

  get accuracy(): number {
    return this.snapshot.accuracy;
  }

  get errorCount(): number {
    return this.snapshot.errorCount;
  }

  get loss(): number {
    return this.snapshot.loss;
  }

  get hiddenUnits(): HiddenUnitCount {
    return this.engine.hiddenUnits;
  }

  get activation(): FoldActivation {
    return this.engine.activation;
  }

  get dataset(): Chapter01Dataset {
    return this.engine.dataset;
  }

  mount(): VisualizationSceneHandle {
    this.view = new SpaceFoldView({
      onLinearWeightsDrag: (w1, w2, bias) => this.setLinearWeights(w1, w2, bias),
    });
    return this.view;
  }

  unmount(): void {
    this.view = null;
  }

  applyBeat(opts: { readonly immediate: boolean }): void {
    const id = this.host.beatId;
    if (id === '01-linear') {
      this.revealActive = false;
      this.morph = 0;
      this.view?.setShowHinges(false);
      this.view?.setFoldMorph(0, true);
      this.engine.configure({ mode: 'perceptron', dataset: 'or', seed: this.host.baseSeed });
      this.host.running = false;
    } else if (id === '02-xor') {
      this.revealActive = false;
      this.morph = 0;
      this.view?.setShowHinges(false);
      this.view?.setFoldMorph(0, true);
      this.engine.configure({ mode: 'perceptron', dataset: 'xor-corners', seed: this.host.baseSeed });
      this.host.running = false;
    } else if (id === '03-fold') {
      this.view?.setShowHinges(false);
      this.engine.configure({
        mode: 'mlp-fold',
        dataset: 'xor-cloud',
        activation: 'tanh',
        hiddenUnits: 3,
        seed: this.host.baseSeed,
      });
      if (opts.immediate) {
        this.revealActive = false;
        this.morph = 1;
        this.view?.setFoldMorph(1, true);
        this.host.running = false;
      } else {
        this.view?.setFoldMorph(0, true);
        this.morph = 0;
        this.revealActive = true;
        this.host.running = true;
      }
    } else {
      this.revealActive = false;
      this.morph = 1;
      this.view?.setShowHinges(true);
      this.view?.setFoldMorph(1, opts.immediate);
      const keepMlpDataset =
        this.engine.dataset === 'rings' || this.engine.dataset === 'xor-cloud'
          ? this.engine.dataset
          : 'rings';
      this.engine.configure({
        mode: 'mlp-fold',
        dataset: keepMlpDataset,
        activation: 'relu',
        hiddenUnits: 3,
        seed: this.host.baseSeed,
      });
      this.host.running = !opts.immediate;
    }
  }

  settlePaused(): void {
    const beat = this.host.beatId;
    const targetMorph = beat === '03-fold' || beat === '04-toy' ? 1 : 0;
    this.revealActive = false;
    this.morph = targetMorph;
    this.view?.setFoldMorph(targetMorph, true);
  }

  trainStep(): void {
    this.engine.trainStep();
  }

  stepIntervalSec(): number {
    return this.engine.mode === 'perceptron' ? PERCEPTRON_STEP_INTERVAL_SEC : MLP_STEP_INTERVAL_SEC;
  }

  restartIfFinished(): boolean {
    if (!this.snapshot.converged || this.engine.mode !== 'mlp-fold') return false;
    this.engine.reset();
    return true;
  }

  reset(): void {
    const beat = this.host.beatId;
    this.engine.reset();
    this.host.running = beat === '03-fold' || beat === '04-toy';
  }

  shouldAutoHalt(): boolean {
    return this.snapshot.converged;
  }

  tick(dt: number): void {
    if (!this.revealActive) return;
    const next = Math.min(1, this.morph + dt * FOLD_REVEAL_RATE_PER_SEC);
    this.morph = next;
    this.view?.setFoldMorph(next, false);
    syncMorphSlider(this.host.controlsEl, next);
    if (next >= 1) this.revealActive = false;
  }

  publish(): ChapterTelemetry {
    this.snapshot = this.engine.snapshot();
    this.view?.apply(this.snapshot);
    const s = this.snapshot;
    const beat = this.host.beatId;
    return {
      step: s.step,
      metricLabel: 'ACC',
      metricText: `${Math.round(s.accuracy * 100)}%`,
      solved: s.errorCount === 0,
      readyForNext:
        (beat === '01-linear' && s.errorCount === 0) ||
        (beat === '02-xor' && s.step >= 4) ||
        (beat === '03-fold' && s.errorCount === 0) ||
        (beat === '04-toy' && s.errorCount === 0),
    };
  }

  liveHint(): LiveHint | null {
    const beat = this.host.beatId;
    let text = '';
    let tone: LiveHint['tone'] = 'info';
    const s = this.snapshot;
    if (beat === '02-xor' && s.step >= 4 && s.accuracy <= 0.75) {
      text = 'Stuck at ≤75%: every straight cut that fixes one corner breaks the opposite diagonal.';
      tone = 'warn';
    } else if (beat === '01-linear' && s.errorCount === 0) {
      text = '100% separated — one straight line is enough for linearly separable gates.';
      tone = 'good';
    } else if (
      (beat === '03-fold' || beat === '04-toy') &&
      s.errorCount === 0
    ) {
      text = 'Solved! A flat 3D cut projects back down onto the floor as a curved boundary.';
      tone = 'good';
    }
    return text ? { text, tone } : null;
  }

  renderControls(): string {
    const beat = this.host.beatId;
    const ds = this.engine.dataset;
    const act = this.engine.activation;
    const units = this.engine.hiddenUnits;

    if (beat === '01-linear') {
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">GATE</span>
          <button type="button" data-ch-dataset="or" class="${ds === 'or' ? 'active' : ''}">OR GATE</button>
          <button type="button" data-ch-dataset="and" class="${ds === 'and' ? 'active' : ''}">AND GATE</button>
          <button type="button" data-ch-dataset="linear-blobs" class="${ds === 'linear-blobs' ? 'active' : ''}">28-PT CLOUD</button>
        </div>
      `;
    }

    if (beat === '02-xor') {
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">XOR</span>
          <button type="button" data-ch-dataset="xor-corners" class="${ds === 'xor-corners' ? 'active' : ''}">4 CORNERS</button>
          <button type="button" data-ch-dataset="xor-cloud" class="${ds === 'xor-cloud' ? 'active' : ''}">QUADRANT CLOUD</button>
          <button type="button" class="breakthrough-chip" data-beat-jump="03-fold">FOLD INTO 3D ▸</button>
        </div>
      `;
    }

    if (beat === '03-fold') {
      const pct = Math.round(this.morph * 100);
      return /* html */ `
        <label class="toy-slider">
          <span class="toy-label">SPACE FOLD</span>
          <span class="fold-end">2D</span>
          <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.morph.toFixed(2)}" />
          <span class="fold-end">3D</span>
          <output data-ch-field="foldOut">${pct}%</output>
        </label>
      `;
    }

    const pct = Math.round(this.morph * 100);
    return /* html */ `
      <label class="toy-slider">
        <span class="toy-label">SPACE FOLD</span>
        <span class="fold-end">2D</span>
        <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.morph.toFixed(2)}" />
        <span class="fold-end">3D</span>
        <output data-ch-field="foldOut">${pct}%</output>
      </label>
      <div class="toy-grid-rows">
        <div class="toy-row">
          <span class="toy-label">DATA</span>
          <button type="button" data-ch-dataset="rings" class="${ds === 'rings' ? 'active' : ''}">CONCENTRIC RINGS</button>
          <button type="button" data-ch-dataset="xor-cloud" class="${ds === 'xor-cloud' ? 'active' : ''}">XOR QUADRANTS</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">CREASE</span>
          <button type="button" data-ch-act="relu" class="${act === 'relu' ? 'active' : ''}">RELU (ORIGAMI)</button>
          <button type="button" data-ch-act="tanh" class="${act === 'tanh' ? 'active' : ''}">TANH (SMOOTH)</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">UNITS</span>
          <button type="button" data-ch-units="3" class="${units === 3 ? 'active' : ''}" title="3 literal neuron axes (3-sided triangle tent)">3 (3¹)</button>
          <button type="button" data-ch-units="9" class="${units === 9 ? 'active' : ''}" title="9 creases projected into 3D output-aligned slice">9 (3²)</button>
          <button type="button" data-ch-units="81" class="${units === 81 ? 'active' : ''}" title="81 micro-creases sculpting a smooth dome">81 (9²)</button>
        </div>
      </div>
    `;
  }

  is3DBeat(): boolean {
    const beat = this.host.beatId;
    return beat === '03-fold' || beat === '04-toy';
  }

  focusFor(preset: ViewPreset): FocusPoint {
    if (preset === 'top') return [0, 0.1, 0, 1.08];
    const yFocus = (this.view?.getFoldMorph() ?? 0) > 0.25 ? 1.65 : 0.4;
    return [0, yFocus, 0, 1.05];
  }

  handleClick(button: HTMLButtonElement): boolean {
    const dataset = button.dataset.chDataset as Chapter01Dataset | undefined;
    if (dataset) {
      this.setDataset(dataset);
      return true;
    }
    const activation = button.dataset.chAct as FoldActivation | undefined;
    if (activation) {
      this.setActivation(activation);
      return true;
    }
    const units = button.dataset.chUnits;
    if (units === '3' || units === '9' || units === '81') {
      this.setHiddenUnits(Number(units) as HiddenUnitCount);
      return true;
    }
    return false;
  }

  handleInput(): void {
    // The only slider here is the fold morph, which ChapterController routes to `setMorph`.
  }

  setEmphasis(sceneKey: string | null): void {
    this.view?.setEmphasis(sceneKey);
  }

  getMorph(): number {
    return this.view?.getFoldMorph() ?? 0;
  }

  setMorph(value: number, immediate: boolean): void {
    this.revealActive = false;
    this.morph = value;
    this.view?.setFoldMorph(value, immediate);
    syncMorphSlider(this.host.controlsEl, value);
  }

  setActivation(activation: FoldActivation): void {
    if (!this.active) return;
    this.engine.configure({ mode: 'mlp-fold', activation });
    this.host.publish();
    this.host.running = true;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setHiddenUnits(units: HiddenUnitCount): void {
    if (!this.active) return;
    this.engine.configure({ mode: 'mlp-fold', hiddenUnits: units });
    this.host.publish();
    this.host.running = true;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setDataset(dataset: Chapter01Dataset): void {
    if (!this.active) return;
    this.engine.configure({ dataset });
    this.host.publish();
    this.host.running = this.engine.mode === 'mlp-fold';
    this.host.renderControls();
    this.host.syncPlayback();
  }

  /** Places the perceptron's line by hand: the drag handles on the stage, or a test. */
  setLinearWeights(w1: number, w2: number, bias: number): void {
    this.host.running = false;
    this.engine.setLinearWeights(w1, w2, bias);
    this.host.publish();
    this.host.syncPlayback();
  }
}
