import {
  SceneController,
  type RendererStats,
  type ViewOptions,
  type ViewPreset,
  type VisualizationSceneHandle,
} from '../scene';
import {
  PerceptronFoldEngine,
  type SpaceFoldPayload,
} from './ch01PerceptronXor/perceptronFoldEngine';
import { SpaceFoldView } from './ch01PerceptronXor/spaceFoldView';
import type {
  Chapter01Dataset,
  ChapterBeatId,
  ChapterBeatSpec,
  ChapterHandle,
  FoldActivation,
  HiddenUnitCount,
} from './types';

export const CHAPTER_01_BEATS: readonly ChapterBeatSpec[] = [
  {
    id: '01-linear',
    code: '01',
    shortLabel: 'LINEAR CUT',
    era: '1958 · ROSENBLATT PERCEPTRON',
    title: 'THE SINGLE STRAIGHT CUT',
    equation: 'ŷ = step(w₁·x₁ + w₂·x₂ + b)',
    narrative: [
      'Frank Rosenblatt’s Mark I Perceptron classifies inputs by taking a weighted sum of two coordinates and slicing the 2D plane along a single straight line.',
      'For logic gates like OR and AND, one flat boundary is enough to put every amber (1) and phosphor (0) point on its own side.',
    ],
    prompt:
      'DRAG ◆ DRAG w on the floor to rotate the weight vector by hand, drag ● SLIDE b to shift the line, or press STEP / RUN to watch Rosenblatt’s vector-addition rule.',
    defaultView: 'top',
  },
  {
    id: '02-xor',
    code: '02',
    shortLabel: 'XOR WALL',
    era: '1969 · MINSKY & PAPERT',
    title: 'THE LINEAR CONTRADICTION',
    equation: 'x₁ ⊕ x₂ :  (0,0),(1,1) → 0   vs   (0,1),(1,0) → 1',
    narrative: [
      'Exclusive-OR places matching classes on opposite corners. Notice the dashed phosphor and amber diagonals: their segments cross right through the origin.',
      'In 1969, Marvin Minsky and Seymour Papert proved no single hyperplane can separate crossing diagonals—trapping a 1-layer Perceptron at ≤ 75% forever.',
    ],
    prompt:
      'SPIN ◆ DRAG w a full 360° or press RUN. Watch how fixing any corner breaks another—then advance to Beat 03 to lift the sheet into 3D.',
    defaultView: 'top',
  },
  {
    id: '03-fold',
    code: '03',
    shortLabel: '3D FOLD',
    era: '1986 · HIDDEN LAYER & BACKPROP',
    title: 'FOLDING SPACE INTO 3D',
    equation: 'h = tanh(W₁·x + b₁) ∈ ℝ³   →   ŷ = σ(w₂ᵀ·h + b₂)',
    narrative: [
      'Instead of bending the output neuron—which is still just a flat plane—a 3-unit hidden layer warps the 2D floor itself into 3D space (X = H₁, Y = H₂, Z = H₃).',
      'Backpropagation lifts the two amber XOR corners up while pressing the phosphor corners down, letting one flat cyan 3D sheet slice cleanly between them.',
    ],
    prompt:
      'DRAG ANYWHERE ON THE STAGE to turn the 3D manifold over in space, or scrub SPACE FOLD below to watch the flat 3D cut project onto the floor as a curved 2D boundary.',
    defaultView: 'iso',
  },
  {
    id: '04-toy',
    code: '04',
    shortLabel: 'ORIGAMI TOY',
    era: 'UNIVERSAL APPROXIMATION · 3 → 9 → 81',
    title: 'ORIGAMI CREASES & DOMES',
    equation: 'h = ReLU(W₁·x + b₁) ∈ ℝᴴ,   H ∈ { 3, 9, 81 }',
    narrative: [
      'Each ReLU hidden unit folds the input sheet along one dashed hinge line on the floor. On CONCENTRIC RINGS, 3 units can only fold a 3-sided triangle tent around the center.',
      'Scale up to 9 and 81 units (3¹ → 3² → 9²): 81 straight piecewise-linear creases coalesce into a smooth 3D dome—demonstrating universal approximation in space.',
    ],
    prompt:
      'SWITCH DATA to RINGS, toggle RELU (ORIGAMI), and step through UNITS: 3 → 9 → 81 while orbiting between ISO, TOP, and SIDE views.',
    defaultView: 'iso',
  },
];

const PERCEPTRON_STEP_INTERVAL_SEC = 0.38;
const MLP_STEP_INTERVAL_SEC = 0.08;
const FOLD_REVEAL_RATE_PER_SEC = 0.95;

/** Minimal scene host seam so `ChapterController` can be tested deterministically in headless DOM suites. */
export interface ChapterSceneHost {
  mountScene(view: VisualizationSceneHandle | null): void;
  setView(preset: ViewPreset): void;
  focusPoint(x: number, y: number, z: number, zoom?: number): void;
  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void;
  update(dt: number): void;
  render(): void;
  getStats(): RendererStats;
  dispose(): void;
}

export interface ChapterControllerOptions {
  readonly root: HTMLElement;
  readonly initialBeatId?: ChapterBeatId;
  readonly initialStep?: number;
  readonly initialPaused?: boolean;
  readonly initialView?: ViewPreset;
  readonly seed?: number;
  readonly onOpenLab?: () => void;
  readonly createSceneController?: (container: HTMLElement) => ChapterSceneHost;
}

/**
 * Minimalist guided Monograph composition root for Chapter 01
 * (`DWG-001 // THE PERCEPTRON & THE XOR WALL`).
 */
export class ChapterController {
  private readonly root: HTMLElement;
  private readonly baseSeed: number;
  private readonly onOpenLabCallback: (() => void) | null;

  private readonly viewportEl: HTMLElement;
  private readonly hudEl: HTMLElement;
  private readonly topNavEl: HTMLElement;
  private readonly topSwitchEl: HTMLElement;
  private readonly cardEl: HTMLElement;
  private readonly toybarEl: HTMLElement;
  private readonly keysBannerEl: HTMLElement;

  private readonly scene: ChapterSceneHost;
  private readonly foldView: SpaceFoldView;
  private readonly engine: PerceptronFoldEngine;

  private activeBeat: ChapterBeatSpec;
  private activeView: ViewPreset;
  private orbitEnabled = false;
  private bloomEnabled = false;
  private cardCollapsed = false;
  private showKeys = false;

  private running = false;
  private stepAccumulatorSec = 0;
  private foldRevealActive = false;
  private manualFoldValue = 1;
  private latestSnapshot: SpaceFoldPayload;

  private rafId: number | null = null;
  private lastFrameMs = 0;
  private disposed = false;

  // Cached DOM nodes inside narrative card & toybar
  private readonly eraEl: HTMLElement;
  private readonly titleEl: HTMLElement;
  private readonly equationEl: HTMLElement;
  private readonly proseEl: HTMLElement;
  private readonly promptEl: HTMLElement;
  private readonly beatProgressEl: HTMLElement;
  private readonly prevBeatBtn: HTMLButtonElement;
  private readonly nextBeatBtn: HTMLButtonElement;
  private readonly collapseCardBtn: HTMLButtonElement;
  private readonly cardBodyEl: HTMLElement;

  private readonly playBtn: HTMLButtonElement;
  private readonly stepOutEl: HTMLElement;
  private readonly accOutEl: HTMLElement;
  private readonly contextControlsEl: HTMLElement;
  private readonly viewsRowEl: HTMLElement;

  constructor(options: ChapterControllerOptions) {
    this.root = options.root;
    this.baseSeed = options.seed ?? 1958;
    this.onOpenLabCallback = options.onOpenLab ?? null;

    const initialBeat =
      CHAPTER_01_BEATS.find((b) => b.id === options.initialBeatId) ?? CHAPTER_01_BEATS[0];
    this.activeBeat = initialBeat;
    this.activeView = options.initialView ?? initialBeat.defaultView;

    this.viewportEl = document.createElement('div');
    this.viewportEl.className = 'viewport';
    this.hudEl = document.createElement('div');
    this.hudEl.className = 'hud chapter-hud';

    // 1. Top-left chapter beat tabs
    this.topNavEl = document.createElement('header');
    this.topNavEl.className = 'panel chapter-nav';
    this.topNavEl.innerHTML = /* html */ `
      <div class="chapter-brand">
        <span class="brand-vml">VML<span class="sep">//</span>MONOGRAPH</span>
        <span class="brand-dwg">DWG-001</span>
      </div>
      <nav class="chapter-beats" aria-label="Chapter 01 Beats">
        ${CHAPTER_01_BEATS.map(
          (b) =>
            `<button type="button" data-beat-tab="${b.id}" title="${b.title}">
              <span class="beat-num">${b.code}</span>${b.shortLabel}
            </button>`,
        ).join('')}
      </nav>
    `;

    // 2. Top-right mode switch to full CAD Lab + Keys legend toggle
    this.topSwitchEl = document.createElement('div');
    this.topSwitchEl.className = 'panel chapter-mode-switch';
    this.topSwitchEl.innerHTML = /* html */ `
      <button type="button" data-chapter-action="bloom" title="Toggle CRT phosphor bloom (B)">BLOOM</button>
      <button type="button" data-chapter-action="keys" title="Toggle keyboard shortcuts">? KEYS</button>
      <button type="button" class="open-lab-btn" data-chapter-action="open-lab" title="Switch to the full multi-algorithm CAD Lab">
        CAD LAB ▸
      </button>
    `;

    // 3. Left narrative blueprint card
    this.cardEl = document.createElement('article');
    this.cardEl.className = 'panel chapter-card';
    this.cardEl.innerHTML = /* html */ `
      <div class="chapter-card-header">
        <span class="chapter-era" data-ch-field="era"></span>
        <button type="button" class="chapter-collapse-btn" data-chapter-action="toggle-card" title="Collapse or expand reading card">−</button>
      </div>
      <h1 class="chapter-title" data-ch-field="title"></h1>
      <div class="chapter-card-body" data-ch-field="cardBody">
        <code class="chapter-equation" data-ch-field="equation"></code>
        <div class="chapter-prose" data-ch-field="prose"></div>
        <div class="chapter-prompt" data-ch-field="prompt"></div>
        <div class="chapter-card-footer">
          <button type="button" data-chapter-action="prev-beat">◂ PREV</button>
          <span class="chapter-progress" data-ch-field="beatProgress"></span>
          <button type="button" class="next-beat-btn" data-chapter-action="next-beat">NEXT ▸</button>
        </div>
      </div>
    `;

    // 4. Contextual bottom tactile control strip
    this.toybarEl = document.createElement('section');
    this.toybarEl.className = 'panel chapter-toybar';
    this.toybarEl.innerHTML = /* html */ `
      <div class="toybar-context" data-ch-field="contextControls"></div>
      <div class="toybar-main">
        <div class="toybar-playback">
          <button type="button" class="primary" data-chapter-action="play">RUN</button>
          <button type="button" data-chapter-action="step">STEP</button>
          <button type="button" data-chapter-action="reset">RESET</button>
        </div>
        <div class="toybar-telemetry">
          <span>STEP <strong data-ch-field="stepOut">000</strong></span>
          <span>ACC <strong data-ch-field="accOut">0%</strong></span>
        </div>
        <div class="toybar-views" data-ch-field="viewsRow"></div>
      </div>
    `;

    this.keysBannerEl = document.createElement('div');
    this.keysBannerEl.className = 'panel chapter-keys-banner';
    this.keysBannerEl.hidden = true;
    this.keysBannerEl.textContent =
      'SPACE run/halt · . step · R reset · [ / ] prev/next beat · 1-4 camera view · O auto-orbit · B bloom · drag canvas to orbit 3D · shift/right-drag to pan · wheel zoom';

    this.hudEl.append(
      this.topNavEl,
      this.topSwitchEl,
      this.cardEl,
      this.toybarEl,
      this.keysBannerEl,
    );
    this.root.replaceChildren(this.viewportEl, this.hudEl);

    this.eraEl = this.query(this.cardEl, '[data-ch-field="era"]');
    this.titleEl = this.query(this.cardEl, '[data-ch-field="title"]');
    this.equationEl = this.query(this.cardEl, '[data-ch-field="equation"]');
    this.proseEl = this.query(this.cardEl, '[data-ch-field="prose"]');
    this.promptEl = this.query(this.cardEl, '[data-ch-field="prompt"]');
    this.beatProgressEl = this.query(this.cardEl, '[data-ch-field="beatProgress"]');
    this.prevBeatBtn = this.query(this.cardEl, '[data-chapter-action="prev-beat"]');
    this.nextBeatBtn = this.query(this.cardEl, '[data-chapter-action="next-beat"]');
    this.collapseCardBtn = this.query(this.cardEl, '[data-chapter-action="toggle-card"]');
    this.cardBodyEl = this.query(this.cardEl, '[data-ch-field="cardBody"]');

    this.playBtn = this.query(this.toybarEl, '[data-chapter-action="play"]');
    this.stepOutEl = this.query(this.toybarEl, '[data-ch-field="stepOut"]');
    this.accOutEl = this.query(this.toybarEl, '[data-ch-field="accOut"]');
    this.contextControlsEl = this.query(this.toybarEl, '[data-ch-field="contextControls"]');
    this.viewsRowEl = this.query(this.toybarEl, '[data-ch-field="viewsRow"]');

    this.scene = options.createSceneController
      ? options.createSceneController(this.viewportEl)
      : new SceneController(this.viewportEl);
    this.foldView = new SpaceFoldView({
      onLinearWeightsDrag: (w1, w2, bias) => {
        this.running = false;
        this.engine.setLinearWeights(w1, w2, bias);
        this.publishSnapshot();
        this.syncPlaybackHud();
      },
    });
    this.scene.mountScene(this.foldView);

    this.engine = new PerceptronFoldEngine({ seed: this.baseSeed });
    this.latestSnapshot = this.engine.snapshot();

    this.hudEl.addEventListener('click', this.onHudClick);
    this.hudEl.addEventListener('input', this.onHudInput);
    window.addEventListener('keydown', this.onKeyDown);

    this.applyBeatSetup(this.activeBeat, {
      immediate: Boolean(options.initialPaused),
      preserveView: options.initialView !== undefined,
    });

    const initialStep = Math.max(0, Math.trunc(options.initialStep ?? 0));
    for (let i = 0; i < initialStep; i++) {
      this.engine.trainStep();
    }
    if (initialStep > 0) {
      this.publishSnapshot();
    }

    if (options.initialPaused) {
      this.running = false;
      this.foldRevealActive = false;
      const targetMorph =
        this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy' ? 1 : 0;
      this.manualFoldValue = targetMorph;
      this.foldView.setFoldMorph(targetMorph, true);
    }

    this.syncPlaybackHud();
    this.scene.update(5);
    this.scene.render();

    this.lastFrameMs = performance.now();
    this.rafId = requestAnimationFrame(this.onFrame);
  }

  createHandle(): ChapterHandle {
    const self = this;
    return {
      get chapterId() {
        return 'ch01-perceptron-xor';
      },
      get activeBeatId() {
        return self.activeBeat.id;
      },
      get step() {
        return self.engine.step;
      },
      get accuracy() {
        return self.latestSnapshot.accuracy;
      },
      get errorCount() {
        return self.latestSnapshot.errorCount;
      },
      get foldMorph() {
        return self.foldView.getFoldMorph();
      },
      get hiddenUnits() {
        return self.engine.hiddenUnits;
      },
      get activation() {
        return self.engine.activation;
      },
      get dataset() {
        return self.engine.dataset;
      },
      selectBeat: (beatId) => this.selectBeat(beatId),
      setRunning: (running) => this.setRunning(running),
      stepOnce: () => this.stepOnce(),
      reset: () => this.reset(),
      setView: (preset) => this.setView(preset),
      setFoldMorph: (val) => this.setFoldMorph(val, true),
      setActivation: (act) => this.setActivation(act),
      setHiddenUnits: (units) => this.setHiddenUnits(units),
      setDataset: (ds) => this.setDataset(ds),
      setLinearWeights: (w1, w2, bias) => {
        this.running = false;
        this.engine.setLinearWeights(w1, w2, bias);
        this.publishSnapshot();
        this.syncPlaybackHud();
        this.scene.update(0.25);
        this.scene.render();
      },
      openLab: () => this.onOpenLabCallback?.(),
      getStats: () => this.scene.getStats(),
    };
  }

  selectBeat(beatId: ChapterBeatId): void {
    const next = CHAPTER_01_BEATS.find((b) => b.id === beatId);
    if (!next) return;
    this.activeBeat = next;
    this.applyBeatSetup(next, { immediate: false, preserveView: false });
  }

  setRunning(running: boolean): void {
    if (running && this.latestSnapshot.converged && this.engine.mode === 'mlp-fold') {
      // Restart from step 0 if user clicks RUN after MLP has already converged
      this.engine.reset();
      this.publishSnapshot();
    }
    this.running = running;
    this.stepAccumulatorSec = 0;
    this.syncPlaybackHud();
  }

  stepOnce(): void {
    this.running = false;
    this.stepAccumulatorSec = 0;
    this.engine.trainStep();
    this.publishSnapshot();
    this.syncPlaybackHud();
    this.scene.update(0.25);
    this.scene.render();
  }

  reset(): void {
    this.stepAccumulatorSec = 0;
    this.engine.reset();
    this.publishSnapshot();
    if (this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy') {
      this.running = true;
    } else {
      this.running = false;
    }
    this.syncPlaybackHud();
    this.scene.update(0.25);
    this.scene.render();
  }

  setView(preset: ViewPreset): void {
    this.activeView = preset;
    this.scene.setView(preset);
    if (preset === 'top') {
      this.scene.focusPoint(0, 0.1, 0, 1.08);
    } else {
      const yFocus = this.foldView.getFoldMorph() > 0.25 ? 1.65 : 0.4;
      this.scene.focusPoint(0, yFocus, 0, 1.05);
    }
    this.syncViewButtons();
  }

  setFoldMorph(value: number, immediate = false): void {
    const clamped = Math.max(0, Math.min(1, value));
    this.foldRevealActive = false;
    this.manualFoldValue = clamped;
    this.foldView.setFoldMorph(clamped, immediate);
    const slider = this.contextControlsEl.querySelector<HTMLInputElement>(
      'input[data-ch-input="foldMorph"]',
    );
    const out = this.contextControlsEl.querySelector<HTMLElement>(
      'output[data-ch-field="foldOut"]',
    );
    if (slider && document.activeElement !== slider) {
      slider.value = clamped.toFixed(2);
    }
    if (out) {
      out.textContent = `${Math.round(clamped * 100)}%`;
    }
    if (immediate) {
      this.scene.update(0.25);
      this.scene.render();
    }
  }

  setActivation(activation: FoldActivation): void {
    this.engine.configure({ mode: 'mlp-fold', activation });
    this.publishSnapshot();
    this.running = true;
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setHiddenUnits(units: HiddenUnitCount): void {
    this.engine.configure({ mode: 'mlp-fold', hiddenUnits: units });
    this.publishSnapshot();
    this.running = true;
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setDataset(dataset: Chapter01Dataset): void {
    this.engine.configure({ dataset });
    this.publishSnapshot();
    this.running = this.engine.mode === 'mlp-fold';
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.hudEl.removeEventListener('click', this.onHudClick);
    this.hudEl.removeEventListener('input', this.onHudInput);
    window.removeEventListener('keydown', this.onKeyDown);
    this.scene.dispose();
    this.root.replaceChildren();
  }

  private applyBeatSetup(
    beat: ChapterBeatSpec,
    opts: { readonly immediate: boolean; readonly preserveView: boolean },
  ): void {
    this.stepAccumulatorSec = 0;

    if (beat.id === '01-linear') {
      this.foldRevealActive = false;
      this.manualFoldValue = 0;
      this.foldView.setShowHinges(false);
      this.foldView.setFoldMorph(0, true);
      this.engine.configure({ mode: 'perceptron', dataset: 'or', seed: this.baseSeed });
      this.running = false;
    } else if (beat.id === '02-xor') {
      this.foldRevealActive = false;
      this.manualFoldValue = 0;
      this.foldView.setShowHinges(false);
      this.foldView.setFoldMorph(0, true);
      this.engine.configure({ mode: 'perceptron', dataset: 'xor-corners', seed: this.baseSeed });
      this.running = false;
    } else if (beat.id === '03-fold') {
      this.foldView.setShowHinges(false);
      this.engine.configure({
        mode: 'mlp-fold',
        dataset: 'xor-cloud',
        activation: 'tanh',
        hiddenUnits: 3,
        seed: this.baseSeed,
      });
      if (opts.immediate) {
        this.foldRevealActive = false;
        this.manualFoldValue = 1;
        this.foldView.setFoldMorph(1, true);
        this.running = false;
      } else {
        // Begin flat on the 2D floor and lift into 3D ISO space as backprop runs
        this.foldView.setFoldMorph(0, true);
        this.manualFoldValue = 0;
        this.foldRevealActive = true;
        this.running = true;
      }
    } else {
      // Beat 04: Origami & Rings full tactile toy
      this.foldRevealActive = false;
      this.manualFoldValue = 1;
      this.foldView.setShowHinges(true);
      this.foldView.setFoldMorph(1, opts.immediate);
      const keepMlpDataset =
        this.engine.dataset === 'rings' || this.engine.dataset === 'xor-cloud'
          ? this.engine.dataset
          : 'rings';
      this.engine.configure({
        mode: 'mlp-fold',
        dataset: keepMlpDataset,
        activation: 'relu',
        hiddenUnits: 3,
        seed: this.baseSeed,
      });
      this.running = !opts.immediate;
    }

    this.publishSnapshot();
    this.renderNarrativeCard();
    this.renderContextControls();
    this.renderViewRow();

    const nextView = opts.preserveView ? this.activeView : beat.defaultView;
    this.activeView = nextView;
    this.scene.setView(nextView);
    if (nextView === 'top') {
      this.scene.focusPoint(0, 0.1, 0, 1.08);
    } else {
      this.scene.focusPoint(0, 1.65, 0, 1.05);
    }
    this.syncBeatTabs();
    this.syncViewButtons();
    this.syncPlaybackHud();
  }

  private publishSnapshot(): void {
    this.latestSnapshot = this.engine.snapshot();
    this.foldView.apply(this.latestSnapshot);
    this.stepOutEl.textContent = String(this.latestSnapshot.step).padStart(3, '0');
    const pct = Math.round(this.latestSnapshot.accuracy * 100);
    this.accOutEl.textContent = `${pct}%`;
    this.accOutEl.classList.toggle('is-solved', this.latestSnapshot.errorCount === 0);

    // Highlight NEXT BEAT once the user sees separation (Beat 01/03) or oscillation (Beat 02)
    const beatIdx = CHAPTER_01_BEATS.findIndex((b) => b.id === this.activeBeat.id);
    const readyForNext =
      beatIdx < CHAPTER_01_BEATS.length - 1 &&
      ((this.activeBeat.id === '01-linear' && this.latestSnapshot.errorCount === 0) ||
        (this.activeBeat.id === '02-xor' && this.latestSnapshot.step >= 4) ||
        (this.activeBeat.id === '03-fold' && this.latestSnapshot.errorCount === 0));
    this.nextBeatBtn.classList.toggle('is-ready', readyForNext);
  }

  private renderNarrativeCard(): void {
    const b = this.activeBeat;
    const idx = CHAPTER_01_BEATS.findIndex((item) => item.id === b.id);
    this.eraEl.textContent = `${b.era} // BEAT ${b.code}`;
    this.titleEl.textContent = b.title;
    this.equationEl.textContent = b.equation;
    this.proseEl.replaceChildren(
      ...b.narrative.map((para) => {
        const p = document.createElement('p');
        p.textContent = para;
        return p;
      }),
    );
    this.promptEl.textContent = b.prompt;
    this.beatProgressEl.textContent = `${idx + 1} / ${CHAPTER_01_BEATS.length}`;
    this.prevBeatBtn.disabled = idx <= 0;
    this.nextBeatBtn.disabled = idx >= CHAPTER_01_BEATS.length - 1;
  }

  private renderContextControls(): void {
    const b = this.activeBeat;
    const ds = this.engine.dataset;
    const act = this.engine.activation;
    const units = this.engine.hiddenUnits;

    if (b.id === '01-linear') {
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-row">
          <span class="toy-label">GATE</span>
          <button type="button" data-ch-dataset="or" class="${ds === 'or' ? 'active' : ''}">OR GATE</button>
          <button type="button" data-ch-dataset="and" class="${ds === 'and' ? 'active' : ''}">AND GATE</button>
          <button type="button" data-ch-dataset="linear-blobs" class="${ds === 'linear-blobs' ? 'active' : ''}">28-PT CLOUD</button>
        </div>
      `;
      return;
    }

    if (b.id === '02-xor') {
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-row">
          <span class="toy-label">XOR</span>
          <button type="button" data-ch-dataset="xor-corners" class="${ds === 'xor-corners' ? 'active' : ''}">4 CORNERS</button>
          <button type="button" data-ch-dataset="xor-cloud" class="${ds === 'xor-cloud' ? 'active' : ''}">QUADRANT CLOUD</button>
          <button type="button" class="breakthrough-chip" data-beat-jump="03-fold">FOLD INTO 3D ▸</button>
        </div>
      `;
      return;
    }

    if (b.id === '03-fold') {
      const pct = Math.round(this.manualFoldValue * 100);
      this.contextControlsEl.innerHTML = /* html */ `
        <label class="toy-slider">
          <span class="toy-label">SPACE FOLD</span>
          <span class="fold-end">2D</span>
          <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
          <span class="fold-end">3D</span>
          <output data-ch-field="foldOut">${pct}%</output>
        </label>
      `;
      return;
    }

    // Beat 04: Full tactile 3D origami & universal-approximation toy
    const pct = Math.round(this.manualFoldValue * 100);
    this.contextControlsEl.innerHTML = /* html */ `
      <label class="toy-slider">
        <span class="toy-label">SPACE FOLD</span>
        <span class="fold-end">2D</span>
        <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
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

  private renderViewRow(): void {
    const is3DBeat = this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy';
    const presets: readonly ViewPreset[] = is3DBeat
      ? ['iso', 'top', 'front', 'side']
      : ['top', 'iso'];

    this.viewsRowEl.innerHTML =
      presets
        .map(
          (v) =>
            `<button type="button" data-ch-view="${v}" title="Camera preset: ${v.toUpperCase()}">${v.toUpperCase()}</button>`,
        )
        .join('') +
      (is3DBeat
        ? `<button type="button" data-chapter-action="orbit" class="${this.orbitEnabled ? 'active' : ''}" title="Slow turntable orbit (O)">ORBIT</button>`
        : '');
  }

  private syncBeatTabs(): void {
    this.topNavEl.querySelectorAll<HTMLButtonElement>('button[data-beat-tab]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.beatTab === this.activeBeat.id);
    });
  }

  private syncViewButtons(): void {
    this.viewsRowEl.querySelectorAll<HTMLButtonElement>('button[data-ch-view]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.chView === this.activeView);
    });
    const orbitBtn = this.viewsRowEl.querySelector<HTMLButtonElement>(
      'button[data-chapter-action="orbit"]',
    );
    orbitBtn?.classList.toggle('active', this.orbitEnabled);
  }

  private syncPlaybackHud(): void {
    this.playBtn.textContent = this.running ? 'HALT' : 'RUN';
    this.playBtn.classList.toggle('active', this.running);
  }

  private readonly onFrame = (nowMs: number): void => {
    if (this.disposed) return;
    const rawDt = Math.max(0, (nowMs - this.lastFrameMs) / 1000);
    const dt = Math.min(rawDt, 0.1);
    this.lastFrameMs = nowMs;

    if (this.foldRevealActive) {
      const next = Math.min(1, this.manualFoldValue + dt * FOLD_REVEAL_RATE_PER_SEC);
      this.manualFoldValue = next;
      this.foldView.setFoldMorph(next, false);
      const slider = this.contextControlsEl.querySelector<HTMLInputElement>(
        'input[data-ch-input="foldMorph"]',
      );
      const out = this.contextControlsEl.querySelector<HTMLElement>(
        'output[data-ch-field="foldOut"]',
      );
      if (slider && document.activeElement !== slider) slider.value = next.toFixed(2);
      if (out) out.textContent = `${Math.round(next * 100)}%`;
      if (next >= 1) this.foldRevealActive = false;
    }

    if (this.running) {
      const stepInterval =
        this.engine.mode === 'perceptron' ? PERCEPTRON_STEP_INTERVAL_SEC : MLP_STEP_INTERVAL_SEC;
      this.stepAccumulatorSec += dt;
      let stepped = false;
      let guard = 0;
      while (this.stepAccumulatorSec >= stepInterval && guard < 4) {
        this.stepAccumulatorSec -= stepInterval;
        this.engine.trainStep();
        stepped = true;
        guard++;
      }
      if (stepped) {
        this.publishSnapshot();
        if (this.latestSnapshot.converged) {
          // Halt cleanly once solved so the user can inspect and turn the 3D solution over in space
          this.running = false;
          this.syncPlaybackHud();
        }
      }
    }

    this.scene.update(dt);
    this.scene.render();
    this.rafId = requestAnimationFrame(this.onFrame);
  };

  private readonly onHudClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!btn) return;
    btn.blur();

    const beatTab = btn.dataset.beatTab as ChapterBeatId | undefined;
    if (beatTab) {
      this.selectBeat(beatTab);
      return;
    }

    const beatJump = btn.dataset.beatJump as ChapterBeatId | undefined;
    if (beatJump) {
      this.selectBeat(beatJump);
      return;
    }

    const dataset = btn.dataset.chDataset as Chapter01Dataset | undefined;
    if (dataset) {
      this.setDataset(dataset);
      return;
    }

    const act = btn.dataset.chAct as FoldActivation | undefined;
    if (act) {
      this.setActivation(act);
      return;
    }

    const unitsStr = btn.dataset.chUnits;
    if (unitsStr === '3' || unitsStr === '9' || unitsStr === '81') {
      this.setHiddenUnits(Number(unitsStr) as HiddenUnitCount);
      return;
    }

    const view = btn.dataset.chView as ViewPreset | undefined;
    if (view) {
      this.setView(view);
      return;
    }

    const action = btn.dataset.chapterAction;
    if (action === 'play') {
      this.setRunning(!this.running);
    } else if (action === 'step') {
      this.stepOnce();
    } else if (action === 'reset') {
      this.reset();
    } else if (action === 'prev-beat') {
      const idx = CHAPTER_01_BEATS.findIndex((b) => b.id === this.activeBeat.id);
      if (idx > 0) this.selectBeat(CHAPTER_01_BEATS[idx - 1].id);
    } else if (action === 'next-beat') {
      const idx = CHAPTER_01_BEATS.findIndex((b) => b.id === this.activeBeat.id);
      if (idx >= 0 && idx < CHAPTER_01_BEATS.length - 1) {
        this.selectBeat(CHAPTER_01_BEATS[idx + 1].id);
      }
    } else if (action === 'toggle-card') {
      this.cardCollapsed = !this.cardCollapsed;
      this.cardBodyEl.hidden = this.cardCollapsed;
      this.collapseCardBtn.textContent = this.cardCollapsed ? '+' : '−';
    } else if (action === 'orbit') {
      this.orbitEnabled = !this.orbitEnabled;
      this.scene.setOption('orbit', this.orbitEnabled);
      this.syncViewButtons();
    } else if (action === 'bloom') {
      this.bloomEnabled = !this.bloomEnabled;
      this.scene.setOption('bloom', this.bloomEnabled);
      btn.classList.toggle('active', this.bloomEnabled);
    } else if (action === 'keys') {
      this.showKeys = !this.showKeys;
      this.keysBannerEl.hidden = !this.showKeys;
      btn.classList.toggle('active', this.showKeys);
    } else if (action === 'open-lab') {
      this.onOpenLabCallback?.();
    }
  };

  private readonly onHudInput = (e: Event): void => {
    const input = e.target;
    if (!(input instanceof HTMLInputElement)) return;
    if (input.dataset.chInput === 'foldMorph') {
      this.setFoldMorph(Number(input.value), false);
    }
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLSelectElement ||
      e.target instanceof HTMLTextAreaElement ||
      e.ctrlKey ||
      e.metaKey ||
      e.altKey
    ) {
      return;
    }
    const key = e.key.toLowerCase();
    if (key === ' ') {
      e.preventDefault();
      this.setRunning(!this.running);
    } else if (key === '.' || key === 's') {
      this.stepOnce();
    } else if (key === 'r') {
      this.reset();
    } else if (key === '[') {
      const idx = CHAPTER_01_BEATS.findIndex((b) => b.id === this.activeBeat.id);
      if (idx > 0) this.selectBeat(CHAPTER_01_BEATS[idx - 1].id);
    } else if (key === ']') {
      const idx = CHAPTER_01_BEATS.findIndex((b) => b.id === this.activeBeat.id);
      if (idx >= 0 && idx < CHAPTER_01_BEATS.length - 1) {
        this.selectBeat(CHAPTER_01_BEATS[idx + 1].id);
      }
    } else if (key === '1') {
      this.setView('iso');
    } else if (key === '2') {
      this.setView('top');
    } else if (key === '3') {
      this.setView('front');
    } else if (key === '4') {
      this.setView('side');
    } else if (key === 'o') {
      this.orbitEnabled = !this.orbitEnabled;
      this.scene.setOption('orbit', this.orbitEnabled);
      this.syncViewButtons();
    } else if (key === 'b') {
      this.bloomEnabled = !this.bloomEnabled;
      this.scene.setOption('bloom', this.bloomEnabled);
      const bloomBtn = this.topSwitchEl.querySelector<HTMLButtonElement>(
        '[data-chapter-action="bloom"]',
      );
      bloomBtn?.classList.toggle('active', this.bloomEnabled);
    }
  };

  private query<T extends HTMLElement>(parent: HTMLElement, selector: string): T {
    const el = parent.querySelector<T>(selector);
    if (!el) throw new Error(`Missing chapter HUD element: ${selector}`);
    return el;
  }
}
