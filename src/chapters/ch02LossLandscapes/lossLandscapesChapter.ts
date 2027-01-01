import type { ViewPreset, VisualizationSceneHandle } from '../../scene';
import {
  syncMorphSlider,
  type ChapterHost,
  type ChapterModule,
  type ChapterTelemetry,
  type FocusPoint,
  type LiveHint,
} from '../chapterModule';
import type { LandscapeKind, OptimizerRacerId } from '../types';
import { LossLandscapeEngine, type LossLandscapePayload } from './lossLandscapeEngine';
import { LossLandscapeView } from './lossLandscapeView';
import { CHAPTER_02_BEATS } from './lossLandscapesBeats';

const LANDSCAPE_STEP_INTERVAL_SEC = 0.11;
const ALL_RACERS: readonly OptimizerRacerId[] = ['sgd', 'momentum', 'rmsprop', 'adam'];

/** Chapter 02 (`DWG-002`): loss landscapes, step size, and the optimizer race. */
export class LossLandscapesChapter implements ChapterModule {
  readonly id = '02';
  readonly beats = CHAPTER_02_BEATS;
  readonly accuracy = 0;
  readonly errorCount = 0;

  private readonly host: ChapterHost;
  private readonly engine: LossLandscapeEngine;
  private view: LossLandscapeView | null = null;
  private snapshot: LossLandscapePayload;
  /** Where the RELIEF slider stands: 0 is a flat contour map, 1 is the full 3D surface. */
  private relief = 1;

  constructor(host: ChapterHost) {
    this.host = host;
    this.engine = new LossLandscapeEngine();
    this.snapshot = this.engine.snapshot();
  }

  get active(): boolean {
    return this.host.activeChapterId === this.id;
  }

  get step(): number {
    return this.engine.step;
  }

  get loss(): number {
    return this.snapshot.primaryLoss;
  }

  get landscape(): LandscapeKind {
    return this.engine.landscape;
  }

  get learningRate(): number {
    return this.engine.learningRate;
  }

  mount(): VisualizationSceneHandle {
    this.view = new LossLandscapeView({
      onStartWeightDrag: (w1, w2) => this.setStartWeights(w1, w2),
    });
    return this.view;
  }

  unmount(): void {
    this.view = null;
  }

  applyBeat(opts: { readonly immediate: boolean }): void {
    const id = this.host.beatId;
    this.relief = 1;
    this.view?.setReliefMorph(1, true);

    if (id === '01-staircase') {
      this.engine.configure({
        landscape: 'step-staircase',
        activeRacers: ['sgd'],
        startW1: -1.35,
        startW2: 1.25,
      });
      this.host.running = false;
    } else if (id === '02-bowl') {
      this.engine.configure({
        landscape: 'smooth-bowl',
        learningRate: 0.32,
        activeRacers: ['sgd'],
        startW1: -1.45,
        startW2: 1.35,
      });
      this.host.running = !opts.immediate;
    } else if (id === '03-ravine') {
      this.engine.configure({
        landscape: 'ravine',
        learningRate: 0.148,
        activeRacers: ['sgd'],
        startW1: -1.55,
        startW2: 1.15,
      });
      this.host.running = !opts.immediate;
    } else {
      this.engine.configure({
        landscape: 'ravine',
        learningRate: 0.148,
        activeRacers: ALL_RACERS,
        startW1: -1.55,
        startW2: 1.15,
      });
      this.host.running = !opts.immediate;
    }
  }

  settlePaused(): void {
    this.relief = 1;
    this.view?.setReliefMorph(1, true);
  }

  trainStep(): void {
    this.engine.trainStep();
  }

  stepIntervalSec(): number {
    return LANDSCAPE_STEP_INTERVAL_SEC;
  }

  restartIfFinished(): boolean {
    const s = this.snapshot;
    if (!s.converged && !s.racers.every((r) => r.diverged)) return false;
    this.engine.reset();
    return true;
  }

  reset(): void {
    this.engine.reset();
    this.host.running = this.engine.landscape !== 'step-staircase';
  }

  shouldAutoHalt(): boolean {
    const s = this.snapshot;
    return s.converged || s.stalledOnPlateau || s.racers.every((r) => r.diverged);
  }

  publish(): ChapterTelemetry {
    this.snapshot = this.engine.snapshot();
    this.view?.apply(this.snapshot);
    const s = this.snapshot;
    const beat = this.host.beatId;
    return {
      step: s.step,
      metricLabel: 'LOSS',
      metricText: s.primaryLoss.toFixed(3),
      solved: s.converged,
      readyForNext:
        (beat === '01-staircase' && s.converged) ||
        (beat === '02-bowl' && s.step >= 10) ||
        (beat === '03-ravine' && s.step >= 12) ||
        (beat === '04-optimizers' && s.step >= 12),
    };
  }

  liveHint(): LiveHint | null {
    let text = '';
    let tone: LiveHint['tone'] = 'info';
    const s = this.snapshot;
    if (s.racers.some((r) => r.diverged)) {
      text = 'Overshot the valley! Learning rate η is too large for this curvature.';
      tone = 'warn';
    } else if (s.stalledOnPlateau) {
      text = 'Stuck at ∇L = 0 — flat step terraces give calculus no downhill direction.';
      tone = 'warn';
    } else if (s.converged) {
      text = 'Converged at the bottom of the valley (∇L ≈ 0).';
      tone = 'good';
    }
    return text ? { text, tone } : null;
  }

  renderControls(): string {
    const beat = this.host.beatId;
    const land = this.engine.landscape;
    const lr = this.engine.learningRate;
    const pct = Math.round(this.relief * 100);

    if (beat === '01-staircase') {
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">SURFACE</span>
          <button type="button" data-ch-landscape="step-staircase" class="${land === 'step-staircase' ? 'active' : ''}">0-1 STEP STAIRCASE (1958)</button>
          <button type="button" data-ch-landscape="smooth-bowl" class="${land === 'smooth-bowl' ? 'active' : 'breakthrough-chip'}">SMOOTH MSE BOWL (ADALINE 1960)</button>
        </div>
      `;
    }

    if (beat === '02-bowl') {
      const near = (target: number) => Math.abs(lr - target) < 0.025;
      return /* html */ `
        <div class="toy-row">
          <span class="toy-label">STEP SIZE</span>
          <button type="button" data-ch-lr="0.08" class="${near(0.08) ? 'active' : ''}">CREEP (0.08)</button>
          <button type="button" data-ch-lr="0.32" class="${near(0.32) ? 'active' : ''}">IDEAL (0.32)</button>
          <button type="button" data-ch-lr="0.94" class="${near(0.94) ? 'active' : ''}">ZIG-ZAG (0.94)</button>
          <button type="button" data-ch-lr="1.12" class="${near(1.12) ? 'active' : ''}">EXPLODE (1.12)</button>
        </div>
        <label class="toy-slider">
          <span class="toy-label">LR (η)</span>
          <span class="fold-end">0.02</span>
          <input type="range" data-ch-input="learningRate" min="0.02" max="1.18" step="0.01" value="${lr.toFixed(2)}" />
          <span class="fold-end">1.18</span>
          <output data-ch-field="lrOut">${lr.toFixed(2)}</output>
        </label>
      `;
    }

    if (beat === '03-ravine') {
      return /* html */ `
        <label class="toy-slider">
          <span class="toy-label">RELIEF</span>
          <span class="fold-end">2D</span>
          <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.relief.toFixed(2)}" />
          <span class="fold-end">3D</span>
          <output data-ch-field="foldOut">${pct}%</output>
        </label>
        <div class="toy-row">
          <span class="toy-label">SGD LR</span>
          <button type="button" data-ch-lr="0.04" class="${Math.abs(lr - 0.04) < 0.012 ? 'active' : ''}">CRAWL (0.04)</button>
          <button type="button" data-ch-lr="0.148" class="${Math.abs(lr - 0.148) < 0.012 ? 'active' : ''}">WALL BOUNCE (0.15)</button>
          <button type="button" data-ch-lr="0.162" class="${Math.abs(lr - 0.162) < 0.012 ? 'active' : ''}">DIVERGE (0.16)</button>
          <button type="button" class="breakthrough-chip" data-beat-jump="04-optimizers">RACE MOMENTUM & ADAM ▸</button>
        </div>
      `;
    }

    // Beat 04: Full 3D Landscape & 4-Optimizer Race Toy
    const racers = new Set(this.engine.activeRacers);
    return /* html */ `
      <label class="toy-slider">
        <span class="toy-label">RELIEF</span>
        <span class="fold-end">2D</span>
        <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.relief.toFixed(2)}" />
        <span class="fold-end">3D</span>
        <output data-ch-field="foldOut">${pct}%</output>
      </label>
      <div class="toy-grid-rows">
        <div class="toy-row">
          <span class="toy-label">TERRAIN</span>
          <button type="button" data-ch-landscape="ravine" class="${land === 'ravine' ? 'active' : ''}">RAVINE</button>
          <button type="button" data-ch-landscape="saddle" class="${land === 'saddle' ? 'active' : ''}">SADDLE RIDGE</button>
          <button type="button" data-ch-landscape="banana" class="${land === 'banana' ? 'active' : ''}">ROSENBROCK</button>
          <button type="button" data-ch-landscape="dual-minima" class="${land === 'dual-minima' ? 'active' : ''}">DUAL BASINS</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">RACERS</span>
          <button type="button" data-ch-racer="sgd" class="racer-chip racer-amber ${racers.has('sgd') ? 'active' : ''}">SGD</button>
          <button type="button" data-ch-racer="momentum" class="racer-chip racer-cyan ${racers.has('momentum') ? 'active' : ''}">MOMENTUM</button>
          <button type="button" data-ch-racer="rmsprop" class="racer-chip racer-phosphor ${racers.has('rmsprop') ? 'active' : ''}">RMSPROP</button>
          <button type="button" data-ch-racer="adam" class="racer-chip racer-magenta ${racers.has('adam') ? 'active' : ''}">ADAM</button>
        </div>
        <label class="toy-slider">
          <span class="toy-label">LR (η)</span>
          <span class="fold-end">0.02</span>
          <input type="range" data-ch-input="learningRate" min="0.02" max="0.65" step="0.01" value="${lr.toFixed(2)}" />
          <span class="fold-end">0.65</span>
          <output data-ch-field="lrOut">${lr.toFixed(2)}</output>
        </label>
      </div>
    `;
  }

  is3DBeat(): boolean {
    return true;
  }

  /** Frames both the weight-space mountain (x = -1.35) and the coupled data-space plate (x = +4.65). */
  focusFor(preset: ViewPreset): FocusPoint {
    if (preset === 'top') return [0.95, 0.1, 0, 0.92];
    if (preset === 'front') return [0.85, 1.5, 0, 0.9];
    return [0.75, 1.35, 0, 0.92];
  }

  handleClick(button: HTMLButtonElement): boolean {
    const landscape = button.dataset.chLandscape as LandscapeKind | undefined;
    if (landscape) {
      this.setLandscape(landscape);
      return true;
    }
    const lrText = button.dataset.chLr;
    if (lrText !== undefined) {
      const lr = Number(lrText);
      if (Number.isFinite(lr)) this.setLearningRate(lr);
      return true;
    }
    const racerId = button.dataset.chRacer as OptimizerRacerId | undefined;
    if (racerId) {
      this.toggleRacer(racerId);
      return true;
    }
    return false;
  }

  handleInput(input: HTMLInputElement): void {
    if (input.dataset.chInput !== 'learningRate') return;
    const lr = Number(input.value);
    if (!Number.isFinite(lr) || lr <= 0) return;
    // Dragging keeps the run going: the new step size applies from the next step on.
    this.engine.setLearningRate(lr);
    const out = this.host.controlsEl.querySelector<HTMLElement>('output[data-ch-field="lrOut"]');
    if (out) out.textContent = lr.toFixed(2);
    this.host.publish();
  }

  getMorph(): number {
    return this.view?.getReliefMorph() ?? 1;
  }

  setMorph(value: number, immediate: boolean): void {
    this.relief = value;
    this.view?.setReliefMorph(value, immediate);
    syncMorphSlider(this.host.controlsEl, value);
  }

  setLandscape(kind: LandscapeKind): void {
    if (!this.active) return;
    const preserveStart =
      this.host.beatId === '01-staircase' && (kind === 'step-staircase' || kind === 'smooth-bowl');
    this.engine.configure({ landscape: kind, preserveStart });
    this.host.publish();
    this.host.running = kind !== 'step-staircase';
    this.host.renderControls();
    this.host.syncPlayback();
  }

  /** Picks a step size and starts the descent over, so runs can be compared. */
  setLearningRate(lr: number): void {
    if (!this.active) return;
    this.engine.setLearningRate(lr);
    this.engine.reset();
    this.host.publish();
    this.host.running = this.engine.landscape !== 'step-staircase';
    this.host.renderControls();
    this.host.syncPlayback();
  }

  toggleRacer(racerId: OptimizerRacerId): void {
    if (!this.active) return;
    const racers = new Set(this.engine.activeRacers);
    if (racers.has(racerId)) {
      if (racers.size <= 1) return; // keep at least 1 active racer
      racers.delete(racerId);
    } else {
      racers.add(racerId);
    }
    this.engine.setActiveRacers(ALL_RACERS.filter((id) => racers.has(id)));
    this.host.publish();
    this.host.running = true;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  /** Moves every racer's starting point: the drag handle on the stage, or a test. */
  setStartWeights(w1: number, w2: number): void {
    this.host.running = false;
    this.engine.setStartWeights(w1, w2);
    this.host.publish();
    this.host.syncPlayback();
  }
}
