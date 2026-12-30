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
import {
  LossLandscapeEngine,
  type LossLandscapePayload,
} from './ch02LossLandscapes/lossLandscapeEngine';
import { LossLandscapeView } from './ch02LossLandscapes/lossLandscapeView';
import {
  MONOGRAPH_CHAPTERS,
  type Chapter01BeatId,
  type Chapter01Dataset,
  type Chapter02BeatId,
  type ChapterBeatId,
  type ChapterBeatSpec,
  type ChapterDigression,
  type ChapterHandle,
  type ChapterId,
  type FoldActivation,
  type HiddenUnitCount,
  type LandscapeKind,
  type OptimizerRacerId,
} from './types';
import { ExplainTip } from './explainTip';
import { getGlossaryEntry, listGlossaryEntries, parseGlossaryMarkup } from './glossary';

export const CHAPTER_01_BEATS: readonly ChapterBeatSpec<Chapter01BeatId>[] = [
  {
    id: '01-linear',
    code: '01',
    shortLabel: 'LINEAR CUT',
    era: '1958 · ROSENBLATT PERCEPTRON',
    title: 'THE SINGLE STRAIGHT CUT',
    lede: 'A single neuron draws one straight line across the floor to separate two groups of points.',
    equation: 'ŷ = step(w₁·x₁ + w₂·x₂ + b)',
    equationParts: [
      { text: 'ŷ', label: 'ŷ · prediction', gloss: 'The model’s 0-or-1 guess for a point on the floor.' },
      { text: ' = ' },
      { text: 'step', label: 'step(·)', gloss: 'Outputs 1 if the total inside is ≥ 0, otherwise 0.' },
      { text: '(' },
      {
        text: 'w₁·x₁ + w₂·x₂',
        label: 'w · weighted sum',
        gloss: 'Multiplies each coordinate (x₁, x₂) by a weight (w₁, w₂). The weight arrow sets the line’s angle.',
        sceneKey: 'weight-tip',
      },
      { text: ' + ' },
      {
        text: 'b',
        label: 'b · bias',
        gloss: 'Offsets the sum to slide the line back and forth without rotating it.',
        sceneKey: 'bias-anchor',
      },
      { text: ')' },
    ],
    narrative: [
      'Frank Rosenblatt’s 1958 [[perceptron]] multiplies each coordinate by [[weights]], adds a [[bias]], and slices the 2D plane along one straight [[decision boundary|decision-boundary]].',
      'For logic gates like OR and AND, the data is [[linearly separable|linearly-separable]]: one flat line puts every amber (1) and green (0) point on its own side.',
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
    lede: 'XOR answers 1 only when its two inputs differ, and no single straight line can split those answers apart.',
    equation: 'x₁ ⊕ x₂ :  (0,0),(1,1) → 0   vs   (0,1),(1,0) → 1',
    equationParts: [
      { text: 'x₁', label: 'x₁ · first input', gloss: 'Left-right position of a point on the floor: 0 or 1.' },
      { text: ' ' },
      { text: '⊕', label: '⊕ · XOR', gloss: 'Exclusive-or: the answer is 1 when exactly one of the two inputs is 1.' },
      { text: ' ' },
      { text: 'x₂', label: 'x₂ · second input', gloss: 'Front-back position of a point on the floor: 0 or 1.' },
      { text: ' :  ' },
      {
        text: '(0,0),(1,1) → 0',
        label: 'Matching inputs → 0',
        gloss: 'When both inputs are the same the answer is 0. These two green corners share one diagonal.',
        sceneKey: 'xor-diag-0',
      },
      { text: '   vs   ' },
      {
        text: '(0,1),(1,0) → 1',
        label: 'Differing inputs → 1',
        gloss: 'When the inputs differ the answer is 1. These two amber corners sit on the other diagonal, crossing the green one.',
        sceneKey: 'xor-diag-1',
      },
    ],
    narrative: [
      'Plot the four input pairs as corners of a square. The matching pairs (answer 0, green) sit on one diagonal; the differing pairs (answer 1, amber) sit on the other. The dashed diagonals cross in the middle.',
      'Any straight [[cut|decision-boundary]] that puts both amber corners on one side drags a green corner along with it. In 1969 Minsky & Papert proved a [[single-layer]] [[perceptron]] can never score better than 3 of 4 (75%) on [[XOR|xor]].',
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
    lede: 'If the line can’t bend, a hidden layer bends the floor itself into 3D so one flat cut separates XOR.',
    equation: 'h = tanh(W₁·x + b₁) ∈ ℝ³   →   ŷ = σ(w₂ᵀ·h + b₂)',
    equationParts: [
      { text: 'h', label: 'h · hidden coordinates', gloss: 'Three new coordinates (H₁, H₂, H₃) computed for every floor point, lifting it into 3D.' },
      { text: ' = ' },
      { text: 'tanh', label: 'tanh(·)', gloss: 'Smooth S-curve that squashes values between −1 and +1, bending the sheet.' },
      { text: '(W₁·x + b₁) ∈ ℝ³   →   ' },
      { text: 'ŷ', label: 'ŷ · output probability', gloss: 'Final 0-to-1 score after slicing the 3D sheet with one flat plane.' },
      { text: ' = ' },
      { text: 'σ', label: 'σ · sigmoid', gloss: 'Smooth S-curve turning the 3D plane’s distance into a probability between 0 and 1.' },
      { text: '(w₂ᵀ·h + b₂)' },
    ],
    narrative: [
      'Instead of bending the output neuron — which is still just a flat plane — a 3-unit [[hidden layer|hidden-layer]] warps the 2D floor into 3D space (X = H₁, Y = H₂, Z = H₃) using [[tanh]].',
      '[[Backpropagation|backpropagation]] lifts the two amber [[XOR|xor]] corners up while pressing the green corners down, letting one flat cyan 3D sheet slice cleanly between them.',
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
    lede: 'Each ReLU neuron folds the floor along one straight crease; stack enough creases and they form any 3D shape.',
    equation: 'h = ReLU(W₁·x + b₁) ∈ ℝᴴ,   H ∈ { 3, 9, 81 }',
    equationParts: [
      { text: 'h = ' },
      { text: 'ReLU', label: 'ReLU · origami crease', gloss: 'Outputs 0 on one side of a hinge line and ramps up linearly on the other, creasing the sheet.' },
      { text: '(W₁·x + b₁) ∈ ℝᴴ,   ' },
      { text: 'H ∈ { 3, 9, 81 }', label: 'H · hidden units', gloss: 'Number of creases available: 3 makes a triangle tent; 81 coalesces into a smooth dome.' },
    ],
    narrative: [
      'Each [[ReLU|relu]] hidden unit folds the input sheet along one dashed [[hinge line|hinge-line]] on the floor. On CONCENTRIC RINGS, 3 units can only fold a 3-sided triangle tent around the center.',
      'Scale up to 9 and 81 units (3¹ → 3² → 9²): 81 straight creases coalesce into a smooth 3D dome — demonstrating [[universal approximation|universal-approximation]] in space.',
    ],
    prompt:
      'SWITCH DATA to RINGS, toggle RELU (ORIGAMI), and step through UNITS: 3 → 9 → 81—then continue to Chapter 02 to see how weights actually navigate 3D loss mountains.',
    defaultView: 'iso',
  },
];

const LEAST_SQUARES_DIGRESSION: ChapterDigression = {
  buttonLabel: 'DIGRESSION · WHY LEAST SQUARES?',
  era: '1805 · LEGENDRE & GAUSS · OLS',
  title: 'LEAST SQUARES VS CHECKING EVERY WEIGHT',
  equation: 'w* = (XᵀX)⁻¹ Xᵀy',
  sections: [
    {
      heading: '1. WHY NOT CHECK EVERY WEIGHT?',
      body: 'Drawing this 3D surface checks a grid of (w₁, w₂) pairs. Testing 100 values per weight takes 100² = 10,000 checks for 2 weights — but 100¹⁰⁰⁰ for a small 1,000-weight network. Brute force explodes.',
    },
    {
      heading: '2. THE LEAST SQUARES SHORTCUT',
      body: 'Because L_MSE squares each error, a linear model forms one smooth bowl with a single bottom. Setting its slope ∇L = 0 gives the Normal Equation w* = (XᵀX)⁻¹Xᵀy — jumping straight to the exact best weights in one step.',
    },
    {
      heading: '3. WHY GRADIENT DESCENT STILL WINS AT SCALE',
      body: 'When a network has millions of weights or curved hidden layers, (XᵀX)⁻¹ is too huge or no closed-form formula exists. Squaring the error still gives a smooth slope −∇L, so gradient descent only evaluates one point per step.',
    },
  ],
};

export const CHAPTER_02_BEATS: readonly ChapterBeatSpec<Chapter02BeatId>[] = [
  {
    id: '01-staircase',
    code: '01',
    shortLabel: 'STEP CLIFF',
    era: '1960 · PERCEPTRON vs ADALINE',
    title: 'WHY STEP FUNCTIONS BLIND CALCULUS',
    lede: 'Hard 0-or-1 step errors create flat terraces with zero slope, so calculus has no clue which way is downhill.',
    equation: 'L₀/₁(w) = ∑ [ŷᵢ ≠ yᵢ]  (∇L = 0)   →   L_MSE(w) = ½∑(w₁xᵢ + w₂ − yᵢ)²',
    equationParts: [
      { text: 'L₀/₁(w) = ∑ [ŷᵢ ≠ yᵢ]', label: 'L₀/₁ · mistake count', gloss: 'Counts discrete misclassified points. Moving w slightly changes nothing until a point crosses the line.' },
      { text: '  (' },
      { text: '∇L = 0', label: '∇L = 0 · zero slope', gloss: 'On a flat terrace the gradient is zero, leaving gradient descent completely stuck.' },
      { text: ')   →   ' },
      { text: 'L_MSE(w)', label: 'L_MSE · squared error', gloss: 'Measures how far each prediction is from the target, turning terraces into a smooth bowl.' },
      { text: ' = ½∑(w₁xᵢ + w₂ − yᵢ)²' },
    ],
    narrative: [
      'On the left, the floor shows weights (w₁, w₂) and height shows [[loss]] L(w); on the right is the live model line ŷ = w₁·x + w₂.',
      'Counting [[step-function|step-function]] mistakes makes flat terraces with vertical cliffs where the [[gradient]] ∇L is zero. Switching to [[mean squared error|mse]] melts those cliffs into a smooth slope.',
    ],
    prompt:
      'DRAG ◆ DRAG (w₁,w₂) across the staircase terraces and watch the coupled Data Fit line move on the right. Press STEP (stuck at ∇L = 0!), then click SMOOTH MSE BOWL to melt the cliffs into a continuous slope.',
    digression: LEAST_SQUARES_DIGRESSION,
    defaultView: 'iso',
  },
  {
    id: '02-bowl',
    code: '02',
    shortLabel: 'STEP SIZE',
    era: 'COUPLED SPACES · LEARNING RATE η',
    title: 'RIDING THE GRADIENT & OVERSHOOT',
    lede: 'The slope tells you which way is downhill, but the learning rate sets how far you leap.',
    equation: 'w ← w − η · ∇L(w)',
    equationParts: [
      { text: 'w', label: 'w · weights', gloss: 'Current position (w₁, w₂) on the loss surface.' },
      { text: ' ← w − ' },
      { text: 'η', label: 'η · learning rate', gloss: 'Step-size multiplier: tiny η crawls; huge η jumps across the valley and diverges.' },
      { text: ' · ' },
      { text: '∇L(w)', label: '∇L(w) · gradient', gloss: 'Slope vector at w; subtracting it steps straight downhill.' },
    ],
    narrative: [
      'Widrow & Hoff’s 1960 ADALINE measured continuous error before thresholding, turning flat terraces into a smooth [[paraboloid]] where −[[gradient|gradient]] points downhill everywhere.',
      'Yet the gradient only gives direction, not distance: too small a [[learning rate|learning-rate]] η crawls; too large leaps clear across the valley onto a higher opposite wall and explodes.',
    ],
    prompt:
      'DRAG ◆ DRAG (w₁,w₂) anywhere up the 3D bowl rim, then test CREEP (0.08), IDEAL (0.32), ZIG-ZAG (0.94), and EXPLODE (1.12) while watching the coupled data residuals.',
    digression: LEAST_SQUARES_DIGRESSION,
    defaultView: 'iso',
  },
  {
    id: '03-ravine',
    code: '03',
    shortLabel: 'THE RAVINE',
    era: 'ILL-CONDITIONED CURVATURE',
    title: 'TRAPPED IN A NARROW CANYON',
    lede: 'When one direction is much steeper than another, plain gradient descent wastes steps bouncing wall to wall.',
    equation: 'κ = λ_max / λ_min > 100 : 1   (−∇L ⊥ contours)',
    equationParts: [
      { text: 'κ = λ_max / λ_min > 100 : 1', label: 'κ · condition number', gloss: 'Ratio of steepest to shallowest wall slope. Over 100:1 means a steep, narrow canyon.' },
      { text: '   (' },
      { text: '−∇L ⊥ contours', label: '−∇L ⊥ contours', gloss: 'Downhill always points perpendicular to elevation rings — across the canyon walls instead of along the floor.' },
      { text: ')' },
    ],
    narrative: [
      'Real networks rarely see round bowls. When one weight direction has a high [[condition number|condition-number]], the bowl stretches into a narrow canyon.',
      'Because gradients always point perpendicular to [[contour lines|contour]], −[[gradient|gradient]] aims almost straight across the narrow walls instead of down the canyon floor — forcing [[SGD|sgd]] to ricochet side-to-side.',
    ],
    prompt:
      'SCRUB RELIEF to 2D (or switch to TOP view) to see −∇L pointing perpendicular to the contour ovals, then lift back to 3D and advance to Beat 04 to unleash Momentum and Adam.',
    defaultView: 'iso',
  },
  {
    id: '04-optimizers',
    code: '04',
    shortLabel: 'OPTIMIZER RACE',
    era: '1964–2014 · POLYAK TO ADAM',
    title: 'MOMENTUM, SADDLES & ADAPTIVE STEPS',
    lede: 'Modern optimizers carry speed along the valley floor and shrink wild bounces on steep walls.',
    equation: 'v ← β·v − η·∇L  (Momentum)   ·   m̂ / (√v̂ + ε)  (Adam)',
    equationParts: [
      { text: 'v ← β·v − η·∇L', label: 'Momentum update', gloss: 'Blends past velocity (β·v) with the current downhill step so zig-zags cancel and valley speed builds.' },
      { text: '  (Momentum)   ·   ' },
      { text: 'm̂ / (√v̂ + ε)', label: 'Adam adaptive step', gloss: 'Divides each axis’s smoothed gradient m̂ by its recent scale √v̂, taming steep walls and boosting flat saddles.' },
      { text: '  (Adam)' },
    ],
    narrative: [
      'Polyak’s 1964 [[Momentum|momentum]] gives the weight ball inertia: opposing wall bounces cancel out while downhill canyon velocity compounds.',
      '[[RMSProp|rmsprop]] (2012) and [[Adam|adam]] (2014) go further, dividing each axis by its running gradient scale — damping steep canyon walls and amplifying tiny slopes to escape flat [[saddle|saddle]] ridges where [[SGD|sgd]] stalls.',
    ],
    prompt:
      'DRAG ◆ DROP START anywhere across the 3D mountain to drop all 4 racers! Switch TERRAIN to SADDLE RIDGE (watch SGD stall while RMSProp/Adam escape) or DUAL BASINS (cross the watershed divide).',
    defaultView: 'iso',
  },
];

const PERCEPTRON_STEP_INTERVAL_SEC = 0.38;
const MLP_STEP_INTERVAL_SEC = 0.08;
const LANDSCAPE_STEP_INTERVAL_SEC = 0.11;
const FOLD_REVEAL_RATE_PER_SEC = 0.95;
const ALL_RACERS: readonly OptimizerRacerId[] = ['sgd', 'momentum', 'rmsprop', 'adam'];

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
  readonly initialChapterId?: ChapterId;
  readonly initialBeatId?: ChapterBeatId;
  readonly initialStep?: number;
  readonly initialPaused?: boolean;
  readonly initialView?: ViewPreset;
  readonly seed?: number;
  readonly onOpenLab?: () => void;
  readonly onChapterChange?: (chapterId: ChapterId) => void;
  readonly createSceneController?: (container: HTMLElement) => ChapterSceneHost;
}

/**
 * Multi-chapter guided Monograph composition root (`DWG-001` & `DWG-002`).
 */
export class ChapterController {
  private readonly root: HTMLElement;
  private readonly baseSeed: number;
  private readonly onOpenLabCallback: (() => void) | null;
  private readonly onChapterChangeCallback: ((chapterId: ChapterId) => void) | null;

  private readonly viewportEl: HTMLElement;
  private readonly hudEl: HTMLElement;
  private readonly topNavEl: HTMLElement;
  private readonly chapterTabsEl: HTMLElement;
  private readonly beatTabsEl: HTMLElement;
  private readonly topSwitchEl: HTMLElement;
  private readonly cardEl: HTMLElement;
  private readonly glossaryEl: HTMLElement;
  private readonly digressionEl: HTMLElement;
  private readonly toybarEl: HTMLElement;
  private readonly keysBannerEl: HTMLElement;

  private readonly scene: ChapterSceneHost;

  // Chapter 01 & Chapter 02 engines + active 3D scene
  private activeChapterId: ChapterId;
  private readonly ch01Engine: PerceptronFoldEngine;
  private readonly ch02Engine: LossLandscapeEngine;
  private foldView: SpaceFoldView | null = null;
  private lossView: LossLandscapeView | null = null;

  private activeBeat: ChapterBeatSpec;
  private activeView: ViewPreset;
  private orbitEnabled = false;
  private bloomEnabled = false;
  private cardCollapsed = false;
  private showKeys = false;
  private showGlossary = false;
  private showDigression = false;

  private running = false;
  private stepAccumulatorSec = 0;
  private foldRevealActive = false;
  private manualFoldValue = 1;
  private latestCh01Snapshot: SpaceFoldPayload;
  private latestCh02Snapshot: LossLandscapePayload;

  private rafId: number | null = null;
  private lastFrameMs = 0;
  private disposed = false;

  // Cached DOM nodes
  private readonly eraEl: HTMLElement;
  private readonly titleEl: HTMLElement;
  private readonly ledeEl: HTMLElement;
  private readonly equationEl: HTMLElement;
  private readonly proseEl: HTMLElement;
  private readonly promptEl: HTMLElement;
  private readonly explainTip: ExplainTip;
  private readonly beatProgressEl: HTMLElement;
  private readonly prevBeatBtn: HTMLButtonElement;
  private readonly nextBeatBtn: HTMLButtonElement;
  private readonly collapseCardBtn: HTMLButtonElement;
  private readonly cardBodyEl: HTMLElement;

  private readonly playBtn: HTMLButtonElement;
  private readonly stepOutEl: HTMLElement;
  private readonly metricLabelEl: HTMLElement;
  private readonly accOutEl: HTMLElement;
  private readonly contextControlsEl: HTMLElement;
  private readonly viewsRowEl: HTMLElement;
  private readonly glossaryBtn: HTMLButtonElement;
  private readonly glossaryListEl: HTMLElement;
  private readonly glossaryFilterEl: HTMLInputElement;
  private readonly glossaryCountEl: HTMLElement;
  private readonly digressionBtn: HTMLButtonElement;
  private readonly digressionEraEl: HTMLElement;
  private readonly digressionTitleEl: HTMLElement;
  private readonly digressionEqEl: HTMLElement;
  private readonly digressionBodyEl: HTMLElement;

  constructor(options: ChapterControllerOptions) {
    this.root = options.root;
    this.baseSeed = options.seed ?? 1958;
    this.onOpenLabCallback = options.onOpenLab ?? null;
    this.onChapterChangeCallback = options.onChapterChange ?? null;

    const inferredChapter = inferChapterFromBeat(options.initialBeatId) ?? options.initialChapterId ?? '01';
    this.activeChapterId = inferredChapter;
    const beats = beatsForChapter(this.activeChapterId);
    const initialBeat =
      beats.find((b) => b.id === options.initialBeatId) ?? beats[0];
    this.activeBeat = initialBeat;
    this.activeView = options.initialView ?? initialBeat.defaultView;

    this.viewportEl = document.createElement('div');
    this.viewportEl.className = 'viewport';
    this.hudEl = document.createElement('div');
    this.hudEl.className = 'hud chapter-hud';

    // 1. Top-left Monograph chapter switcher + beat tabs
    this.topNavEl = document.createElement('header');
    this.topNavEl.className = 'panel chapter-nav';
    this.topNavEl.innerHTML = /* html */ `
      <div class="chapter-brand">
        <span class="brand-vml">VML<span class="sep">//</span>MONOGRAPH</span>
        <div class="chapter-switcher" data-ch-field="chapterTabs" role="tablist" aria-label="Chapters">
          ${MONOGRAPH_CHAPTERS.map(
            (ch) =>
              `<button type="button" data-chapter-tab="${ch.id}" title="${ch.dwg} — ${ch.fullTitle}">${ch.shortTitle}</button>`,
          ).join('')}
        </div>
      </div>
      <nav class="chapter-beats" data-ch-field="beatTabs" aria-label="Chapter Beats"></nav>
    `;

    // 2. Top-right mode switch to full CAD Lab + Keys legend + Glossary toggle
    this.topSwitchEl = document.createElement('div');
    this.topSwitchEl.className = 'panel chapter-mode-switch';
    this.topSwitchEl.innerHTML = /* html */ `
      <button type="button" data-chapter-action="glossary" aria-expanded="false" title="Toggle alphabetical glossary (G)">GLOSSARY</button>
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
        <p class="chapter-lede" data-ch-field="lede" hidden></p>
        <code class="chapter-equation" data-ch-field="equation"></code>
        <div class="chapter-prose" data-ch-field="prose"></div>
        <button type="button" class="chapter-digression-btn" data-chapter-action="digression" aria-expanded="false" hidden></button>
        <div class="chapter-prompt" data-ch-field="prompt"></div>
        <div class="chapter-card-footer">
          <button type="button" data-chapter-action="prev-beat">◂ PREV</button>
          <span class="chapter-progress" data-ch-field="beatProgress"></span>
          <button type="button" class="next-beat-btn" data-chapter-action="next-beat">NEXT ▸</button>
        </div>
      </div>
    `;

    // 3b. Right-side alphabetical Glossary drawer (toggled on demand)
    this.glossaryEl = document.createElement('aside');
    this.glossaryEl.className = 'panel chapter-glossary';
    this.glossaryEl.setAttribute('aria-label', 'Alphabetical Glossary');
    this.glossaryEl.hidden = true;
    this.glossaryEl.innerHTML = /* html */ `
      <div class="chapter-glossary-header">
        <span class="chapter-era">GLOSSARY // A–Z</span>
        <span class="chapter-glossary-count" data-ch-field="glossaryCount"></span>
        <button type="button" class="chapter-collapse-btn" data-chapter-action="close-glossary" title="Close glossary (Esc)">×</button>
      </div>
      <input
        type="search"
        class="chapter-glossary-filter"
        data-ch-input="glossaryFilter"
        placeholder="FILTER TERMS..."
        aria-label="Filter glossary terms"
      />
      <dl class="chapter-glossary-list" data-ch-field="glossaryList"></dl>
    `;

    // 3c. Right-side Digression drawer (toggled from beat card)
    this.digressionEl = document.createElement('aside');
    this.digressionEl.className = 'panel chapter-digression';
    this.digressionEl.setAttribute('aria-label', 'Topic Digression');
    this.digressionEl.hidden = true;
    this.digressionEl.innerHTML = /* html */ `
      <div class="chapter-glossary-header">
        <span class="chapter-era" data-ch-field="digressionEra"></span>
        <button type="button" class="chapter-collapse-btn" data-chapter-action="close-digression" title="Close digression (Esc)">×</button>
      </div>
      <h2 class="chapter-title" data-ch-field="digressionTitle"></h2>
      <code class="chapter-equation" data-ch-field="digressionEq" hidden></code>
      <div class="chapter-digression-body" data-ch-field="digressionBody"></div>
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
          <span><span data-ch-field="metricLabel">ACC</span> <strong data-ch-field="accOut">0%</strong></span>
        </div>
        <div class="toybar-views" data-ch-field="viewsRow"></div>
      </div>
    `;

    this.keysBannerEl = document.createElement('div');
    this.keysBannerEl.className = 'panel chapter-keys-banner';
    this.keysBannerEl.hidden = true;
    this.keysBannerEl.textContent =
      'SPACE run/halt · . step · R reset · [ / ] prev/next beat · 1-4 camera view · O auto-orbit · B bloom · G glossary · drag handles or orbit 3D canvas · shift/right-drag to pan · wheel zoom';

    this.hudEl.append(
      this.topNavEl,
      this.topSwitchEl,
      this.cardEl,
      this.glossaryEl,
      this.digressionEl,
      this.toybarEl,
      this.keysBannerEl,
    );
    this.root.replaceChildren(this.viewportEl, this.hudEl);

    this.chapterTabsEl = this.query(this.topNavEl, '[data-ch-field="chapterTabs"]');
    this.beatTabsEl = this.query(this.topNavEl, '[data-ch-field="beatTabs"]');
    this.eraEl = this.query(this.cardEl, '[data-ch-field="era"]');
    this.titleEl = this.query(this.cardEl, '[data-ch-field="title"]');
    this.ledeEl = this.query(this.cardEl, '[data-ch-field="lede"]');
    this.equationEl = this.query(this.cardEl, '[data-ch-field="equation"]');
    this.proseEl = this.query(this.cardEl, '[data-ch-field="prose"]');
    this.promptEl = this.query(this.cardEl, '[data-ch-field="prompt"]');
    this.beatProgressEl = this.query(this.cardEl, '[data-ch-field="beatProgress"]');
    this.prevBeatBtn = this.query(this.cardEl, '[data-chapter-action="prev-beat"]');
    this.nextBeatBtn = this.query(this.cardEl, '[data-chapter-action="next-beat"]');
    this.collapseCardBtn = this.query(this.cardEl, '[data-chapter-action="toggle-card"]');
    this.cardBodyEl = this.query(this.cardEl, '[data-ch-field="cardBody"]');
    this.explainTip = new ExplainTip(this.hudEl, this.cardBodyEl, {
      onEmphasis: (sceneKey) => {
        this.foldView?.setEmphasis(sceneKey);
      },
    });

    this.playBtn = this.query(this.toybarEl, '[data-chapter-action="play"]');
    this.stepOutEl = this.query(this.toybarEl, '[data-ch-field="stepOut"]');
    this.metricLabelEl = this.query(this.toybarEl, '[data-ch-field="metricLabel"]');
    this.accOutEl = this.query(this.toybarEl, '[data-ch-field="accOut"]');
    this.contextControlsEl = this.query(this.toybarEl, '[data-ch-field="contextControls"]');
    this.viewsRowEl = this.query(this.toybarEl, '[data-ch-field="viewsRow"]');
    this.glossaryBtn = this.query(this.topSwitchEl, '[data-chapter-action="glossary"]');
    this.glossaryCountEl = this.query(this.glossaryEl, '[data-ch-field="glossaryCount"]');
    this.glossaryFilterEl = this.query(this.glossaryEl, '[data-ch-input="glossaryFilter"]');
    this.glossaryListEl = this.query(this.glossaryEl, '[data-ch-field="glossaryList"]');
    this.digressionBtn = this.query(this.cardEl, '[data-chapter-action="digression"]');
    this.digressionEraEl = this.query(this.digressionEl, '[data-ch-field="digressionEra"]');
    this.digressionTitleEl = this.query(this.digressionEl, '[data-ch-field="digressionTitle"]');
    this.digressionEqEl = this.query(this.digressionEl, '[data-ch-field="digressionEq"]');
    this.digressionBodyEl = this.query(this.digressionEl, '[data-ch-field="digressionBody"]');
    this.renderGlossaryList();

    this.scene = options.createSceneController
      ? options.createSceneController(this.viewportEl)
      : new SceneController(this.viewportEl);

    this.ch01Engine = new PerceptronFoldEngine({ seed: this.baseSeed });
    this.ch02Engine = new LossLandscapeEngine();
    this.latestCh01Snapshot = this.ch01Engine.snapshot();
    this.latestCh02Snapshot = this.ch02Engine.snapshot();

    this.hudEl.addEventListener('click', this.onHudClick);
    this.hudEl.addEventListener('input', this.onHudInput);
    window.addEventListener('keydown', this.onKeyDown);

    this.mountChapterScene(this.activeChapterId);
    this.renderBeatTabStrip();
    this.applyBeatSetup(this.activeBeat, {
      immediate: Boolean(options.initialPaused),
      preserveView: options.initialView !== undefined,
    });

    const initialStep = Math.max(0, Math.trunc(options.initialStep ?? 0));
    for (let i = 0; i < initialStep; i++) {
      this.stepActiveEngine();
    }
    if (initialStep > 0) {
      this.publishSnapshot();
    }

    if (options.initialPaused) {
      this.running = false;
      this.foldRevealActive = false;
      if (this.activeChapterId === '01') {
        const targetMorph =
          this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy' ? 1 : 0;
        this.manualFoldValue = targetMorph;
        this.foldView?.setFoldMorph(targetMorph, true);
      } else {
        this.manualFoldValue = 1;
        this.lossView?.setReliefMorph(1, true);
      }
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
        return self.activeChapterId;
      },
      get activeBeatId() {
        return self.activeBeat.id;
      },
      get step() {
        return self.activeChapterId === '01' ? self.ch01Engine.step : self.ch02Engine.step;
      },
      get accuracy() {
        return self.activeChapterId === '01' ? self.latestCh01Snapshot.accuracy : 0;
      },
      get errorCount() {
        return self.activeChapterId === '01' ? self.latestCh01Snapshot.errorCount : 0;
      },
      get loss() {
        return self.activeChapterId === '01'
          ? self.latestCh01Snapshot.loss
          : self.latestCh02Snapshot.primaryLoss;
      },
      get foldMorph() {
        return self.activeChapterId === '01'
          ? (self.foldView?.getFoldMorph() ?? 0)
          : (self.lossView?.getReliefMorph() ?? 1);
      },
      get hiddenUnits() {
        return self.ch01Engine.hiddenUnits;
      },
      get activation() {
        return self.ch01Engine.activation;
      },
      get dataset() {
        return self.ch01Engine.dataset;
      },
      get landscape() {
        return self.ch02Engine.landscape;
      },
      get learningRate() {
        return self.ch02Engine.learningRate;
      },
      selectChapter: (chapterId) => this.selectChapter(chapterId),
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
        if (this.activeChapterId !== '01') return;
        this.running = false;
        this.ch01Engine.setLinearWeights(w1, w2, bias);
        this.publishSnapshot();
        this.syncPlaybackHud();
        this.scene.update(0.25);
        this.scene.render();
      },
      setStartWeights: (w1, w2) => {
        if (this.activeChapterId !== '02') return;
        this.running = false;
        this.ch02Engine.setStartWeights(w1, w2);
        this.publishSnapshot();
        this.syncPlaybackHud();
        this.scene.update(0.25);
        this.scene.render();
      },
      setLandscape: (kind) => this.setLandscape(kind),
      setLearningRate: (lr) => this.setLearningRate(lr),
      openLab: () => this.onOpenLabCallback?.(),
      getStats: () => this.scene.getStats(),
    };
  }

  selectChapter(chapterId: ChapterId, initialBeatId?: ChapterBeatId): void {
    const beats = beatsForChapter(chapterId);
    const targetBeat = beats.find((b) => b.id === initialBeatId) ?? beats[0];
    if (chapterId !== this.activeChapterId) {
      this.activeChapterId = chapterId;
      this.mountChapterScene(chapterId);
      this.renderBeatTabStrip();
      this.onChapterChangeCallback?.(chapterId);
    }
    this.activeBeat = targetBeat;
    this.applyBeatSetup(targetBeat, { immediate: false, preserveView: false });
  }

  selectBeat(beatId: ChapterBeatId): void {
    const ownerChapter = inferChapterFromBeat(beatId);
    if (ownerChapter && ownerChapter !== this.activeChapterId) {
      this.selectChapter(ownerChapter, beatId);
      return;
    }
    const beats = beatsForChapter(this.activeChapterId);
    const next = beats.find((b) => b.id === beatId);
    if (!next) return;
    this.activeBeat = next;
    this.applyBeatSetup(next, { immediate: false, preserveView: false });
  }

  setRunning(running: boolean): void {
    if (running) {
      if (
        this.activeChapterId === '01' &&
        this.latestCh01Snapshot.converged &&
        this.ch01Engine.mode === 'mlp-fold'
      ) {
        this.ch01Engine.reset();
        this.publishSnapshot();
      } else if (
        this.activeChapterId === '02' &&
        (this.latestCh02Snapshot.converged ||
          this.latestCh02Snapshot.racers.every((r) => r.diverged))
      ) {
        this.ch02Engine.reset();
        this.publishSnapshot();
      }
    }
    this.running = running;
    this.stepAccumulatorSec = 0;
    this.syncPlaybackHud();
  }

  stepOnce(): void {
    this.running = false;
    this.stepAccumulatorSec = 0;
    this.stepActiveEngine();
    this.publishSnapshot();
    this.syncPlaybackHud();
    this.scene.update(0.25);
    this.scene.render();
  }

  reset(): void {
    this.stepAccumulatorSec = 0;
    if (this.activeChapterId === '01') {
      this.ch01Engine.reset();
      this.running =
        this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy';
    } else {
      this.ch02Engine.reset();
      this.running = this.ch02Engine.landscape !== 'step-staircase';
    }
    this.publishSnapshot();
    this.syncPlaybackHud();
    this.scene.update(0.25);
    this.scene.render();
  }

  setView(preset: ViewPreset): void {
    this.activeView = preset;
    this.scene.setView(preset);
    this.frameActiveChapterView(preset);
    this.syncViewButtons();
  }

  setFoldMorph(value: number, immediate = false): void {
    const clamped = Math.max(0, Math.min(1, value));
    this.foldRevealActive = false;
    this.manualFoldValue = clamped;
    if (this.activeChapterId === '01') {
      this.foldView?.setFoldMorph(clamped, immediate);
    } else {
      this.lossView?.setReliefMorph(clamped, immediate);
    }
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
    if (this.activeChapterId !== '01') return;
    this.ch01Engine.configure({ mode: 'mlp-fold', activation });
    this.publishSnapshot();
    this.running = true;
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setHiddenUnits(units: HiddenUnitCount): void {
    if (this.activeChapterId !== '01') return;
    this.ch01Engine.configure({ mode: 'mlp-fold', hiddenUnits: units });
    this.publishSnapshot();
    this.running = true;
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setDataset(dataset: Chapter01Dataset): void {
    if (this.activeChapterId !== '01') return;
    this.ch01Engine.configure({ dataset });
    this.publishSnapshot();
    this.running = this.ch01Engine.mode === 'mlp-fold';
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setLandscape(kind: LandscapeKind): void {
    if (this.activeChapterId !== '02') return;
    const preserveStart =
      this.activeBeat.id === '01-staircase' &&
      (kind === 'step-staircase' || kind === 'smooth-bowl');
    this.ch02Engine.configure({ landscape: kind, preserveStart });
    this.publishSnapshot();
    this.running = kind !== 'step-staircase';
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setLearningRate(lr: number): void {
    if (this.activeChapterId !== '02') return;
    this.ch02Engine.setLearningRate(lr);
    this.ch02Engine.reset();
    this.publishSnapshot();
    this.running = this.ch02Engine.landscape !== 'step-staircase';
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  toggleRacer(racerId: OptimizerRacerId): void {
    if (this.activeChapterId !== '02') return;
    const cur = new Set(this.ch02Engine.activeRacers);
    if (cur.has(racerId)) {
      if (cur.size <= 1) return; // keep at least 1 active racer
      cur.delete(racerId);
    } else {
      cur.add(racerId);
    }
    const ordered = ALL_RACERS.filter((id) => cur.has(id));
    this.ch02Engine.setActiveRacers(ordered);
    this.publishSnapshot();
    this.running = true;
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
    this.explainTip.dispose();
    this.scene.dispose();
    this.foldView = null;
    this.lossView = null;
    this.root.replaceChildren();
  }

  private mountChapterScene(chapterId: ChapterId): void {
    if (chapterId === '01') {
      this.lossView = null;
      this.foldView = new SpaceFoldView({
        onLinearWeightsDrag: (w1, w2, bias) => {
          this.running = false;
          this.ch01Engine.setLinearWeights(w1, w2, bias);
          this.publishSnapshot();
          this.syncPlaybackHud();
        },
      });
      this.scene.mountScene(this.foldView);
    } else {
      this.foldView = null;
      this.lossView = new LossLandscapeView({
        onStartWeightDrag: (w1, w2) => {
          this.running = false;
          this.ch02Engine.setStartWeights(w1, w2);
          this.publishSnapshot();
          this.syncPlaybackHud();
        },
      });
      this.scene.mountScene(this.lossView);
    }
    this.syncChapterTabs();
  }

  private renderBeatTabStrip(): void {
    const beats = beatsForChapter(this.activeChapterId);
    this.beatTabsEl.innerHTML = beats
      .map(
        (b) =>
          `<button type="button" data-beat-tab="${b.id}" title="${b.title}">
            <span class="beat-num">${b.code}</span>${b.shortLabel}
          </button>`,
      )
      .join('');
    this.syncBeatTabs();
  }

  private stepActiveEngine(): void {
    if (this.activeChapterId === '01') {
      this.ch01Engine.trainStep();
    } else {
      this.ch02Engine.trainStep();
    }
  }

  private frameActiveChapterView(preset: ViewPreset): void {
    if (this.activeChapterId === '01') {
      if (preset === 'top') {
        this.scene.focusPoint(0, 0.1, 0, 1.08);
      } else {
        const yFocus = (this.foldView?.getFoldMorph() ?? 0) > 0.25 ? 1.65 : 0.4;
        this.scene.focusPoint(0, yFocus, 0, 1.05);
      }
      return;
    }

    // Chapter 02 frames both Weight-Space mountain (X=-1.35) and Coupled Data-Space plate (X=+4.65)
    if (preset === 'top') {
      this.scene.focusPoint(0.95, 0.1, 0, 0.92);
    } else if (preset === 'front') {
      this.scene.focusPoint(0.85, 1.5, 0, 0.9);
    } else {
      this.scene.focusPoint(0.75, 1.35, 0, 0.92);
    }
  }

  private applyBeatSetup(
    beat: ChapterBeatSpec,
    opts: { readonly immediate: boolean; readonly preserveView: boolean },
  ): void {
    this.stepAccumulatorSec = 0;

    if (this.activeChapterId === '01') {
      this.applyChapter01Beat(beat.id as Chapter01BeatId, opts);
    } else {
      this.applyChapter02Beat(beat.id as Chapter02BeatId, opts);
    }

    this.publishSnapshot();
    this.renderNarrativeCard();
    this.renderContextControls();
    this.renderViewRow();

    const nextView = opts.preserveView ? this.activeView : beat.defaultView;
    this.activeView = nextView;
    this.scene.setView(nextView);
    this.frameActiveChapterView(nextView);
    this.syncChapterTabs();
    this.syncBeatTabs();
    this.syncViewButtons();
    this.syncPlaybackHud();
  }

  private applyChapter01Beat(
    id: Chapter01BeatId,
    opts: { readonly immediate: boolean },
  ): void {
    if (id === '01-linear') {
      this.foldRevealActive = false;
      this.manualFoldValue = 0;
      this.foldView?.setShowHinges(false);
      this.foldView?.setFoldMorph(0, true);
      this.ch01Engine.configure({ mode: 'perceptron', dataset: 'or', seed: this.baseSeed });
      this.running = false;
    } else if (id === '02-xor') {
      this.foldRevealActive = false;
      this.manualFoldValue = 0;
      this.foldView?.setShowHinges(false);
      this.foldView?.setFoldMorph(0, true);
      this.ch01Engine.configure({ mode: 'perceptron', dataset: 'xor-corners', seed: this.baseSeed });
      this.running = false;
    } else if (id === '03-fold') {
      this.foldView?.setShowHinges(false);
      this.ch01Engine.configure({
        mode: 'mlp-fold',
        dataset: 'xor-cloud',
        activation: 'tanh',
        hiddenUnits: 3,
        seed: this.baseSeed,
      });
      if (opts.immediate) {
        this.foldRevealActive = false;
        this.manualFoldValue = 1;
        this.foldView?.setFoldMorph(1, true);
        this.running = false;
      } else {
        this.foldView?.setFoldMorph(0, true);
        this.manualFoldValue = 0;
        this.foldRevealActive = true;
        this.running = true;
      }
    } else {
      this.foldRevealActive = false;
      this.manualFoldValue = 1;
      this.foldView?.setShowHinges(true);
      this.foldView?.setFoldMorph(1, opts.immediate);
      const keepMlpDataset =
        this.ch01Engine.dataset === 'rings' || this.ch01Engine.dataset === 'xor-cloud'
          ? this.ch01Engine.dataset
          : 'rings';
      this.ch01Engine.configure({
        mode: 'mlp-fold',
        dataset: keepMlpDataset,
        activation: 'relu',
        hiddenUnits: 3,
        seed: this.baseSeed,
      });
      this.running = !opts.immediate;
    }
  }

  private applyChapter02Beat(
    id: Chapter02BeatId,
    opts: { readonly immediate: boolean },
  ): void {
    this.foldRevealActive = false;
    this.manualFoldValue = 1;
    this.lossView?.setReliefMorph(1, true);

    if (id === '01-staircase') {
      this.ch02Engine.configure({
        landscape: 'step-staircase',
        activeRacers: ['sgd'],
        startW1: -1.35,
        startW2: 1.25,
      });
      this.running = false;
    } else if (id === '02-bowl') {
      this.ch02Engine.configure({
        landscape: 'smooth-bowl',
        learningRate: 0.32,
        activeRacers: ['sgd'],
        startW1: -1.45,
        startW2: 1.35,
      });
      this.running = !opts.immediate;
    } else if (id === '03-ravine') {
      this.ch02Engine.configure({
        landscape: 'ravine',
        learningRate: 0.148,
        activeRacers: ['sgd'],
        startW1: -1.55,
        startW2: 1.15,
      });
      this.running = !opts.immediate;
    } else {
      this.ch02Engine.configure({
        landscape: 'ravine',
        learningRate: 0.148,
        activeRacers: ALL_RACERS,
        startW1: -1.55,
        startW2: 1.15,
      });
      this.running = !opts.immediate;
    }
  }

  private publishSnapshot(): void {
    const beats = beatsForChapter(this.activeChapterId);
    const beatIdx = beats.findIndex((b) => b.id === this.activeBeat.id);

    if (this.activeChapterId === '01') {
      this.latestCh01Snapshot = this.ch01Engine.snapshot();
      this.foldView?.apply(this.latestCh01Snapshot);
      this.stepOutEl.textContent = String(this.latestCh01Snapshot.step).padStart(3, '0');
      this.metricLabelEl.textContent = 'ACC';
      const pct = Math.round(this.latestCh01Snapshot.accuracy * 100);
      this.accOutEl.textContent = `${pct}%`;
      this.accOutEl.classList.toggle('is-solved', this.latestCh01Snapshot.errorCount === 0);

      const readyForNext =
        (this.activeBeat.id === '01-linear' && this.latestCh01Snapshot.errorCount === 0) ||
        (this.activeBeat.id === '02-xor' && this.latestCh01Snapshot.step >= 4) ||
        (this.activeBeat.id === '03-fold' && this.latestCh01Snapshot.errorCount === 0) ||
        (this.activeBeat.id === '04-toy' && this.latestCh01Snapshot.errorCount === 0);
      this.nextBeatBtn.classList.toggle('is-ready', readyForNext);
      return;
    }

    // Chapter 02 telemetry
    this.latestCh02Snapshot = this.ch02Engine.snapshot();
    this.lossView?.apply(this.latestCh02Snapshot);
    this.stepOutEl.textContent = String(this.latestCh02Snapshot.step).padStart(3, '0');
    this.metricLabelEl.textContent = 'LOSS';
    this.accOutEl.textContent = this.latestCh02Snapshot.primaryLoss.toFixed(3);
    this.accOutEl.classList.toggle('is-solved', this.latestCh02Snapshot.converged);

    const readyForNext =
      beatIdx < beats.length - 1 &&
      ((this.activeBeat.id === '01-staircase' && this.latestCh02Snapshot.converged) ||
        (this.activeBeat.id === '02-bowl' && this.latestCh02Snapshot.step >= 10) ||
        (this.activeBeat.id === '03-ravine' && this.latestCh02Snapshot.step >= 12));
    this.nextBeatBtn.classList.toggle('is-ready', readyForNext);
  }

  private renderNarrativeCard(): void {
    const beats = beatsForChapter(this.activeChapterId);
    const b = this.activeBeat;
    const idx = beats.findIndex((item) => item.id === b.id);
    const chMeta = MONOGRAPH_CHAPTERS.find((c) => c.id === this.activeChapterId)!;

    this.explainTip.hide();
    this.eraEl.textContent = `${chMeta.dwg} · ${b.era}`;
    this.titleEl.textContent = b.title;
    if (b.lede) {
      this.ledeEl.textContent = b.lede;
      this.ledeEl.hidden = false;
    } else {
      this.ledeEl.textContent = '';
      this.ledeEl.hidden = true;
    }

    if (b.equationParts && b.equationParts.length > 0) {
      this.equationEl.dataset.hasParts = 'true';
      this.equationEl.replaceChildren(
        ...b.equationParts.map((part) => {
          if (!part.gloss) {
            return document.createTextNode(part.text);
          }
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'eq-sym';
          btn.textContent = part.text;
          btn.dataset.tipHeading = part.label ?? part.text;
          btn.dataset.tipBody = part.gloss;
          if (part.sceneKey) btn.dataset.tipScene = part.sceneKey;
          btn.setAttribute('aria-expanded', 'false');
          return btn;
        }),
      );
    } else {
      this.equationEl.dataset.hasParts = 'false';
      this.equationEl.textContent = b.equation;
    }

    this.proseEl.replaceChildren(
      ...b.narrative.map((para) => {
        const p = document.createElement('p');
        for (const seg of parseGlossaryMarkup(para)) {
          if (seg.kind === 'text') {
            p.appendChild(document.createTextNode(seg.text));
          } else {
            const entry = getGlossaryEntry(seg.id);
            if (!entry) {
              p.appendChild(document.createTextNode(seg.text));
            } else {
              const btn = document.createElement('button');
              btn.type = 'button';
              btn.className = 'glossary-term';
              btn.textContent = seg.text;
              btn.dataset.tipHeading = entry.term;
              btn.dataset.tipBody = entry.definition;
              btn.setAttribute('aria-expanded', 'false');
              p.appendChild(btn);
            }
          }
        }
        return p;
      }),
    );
    this.promptEl.textContent = b.prompt;
    this.beatProgressEl.textContent = `CH.${this.activeChapterId} · ${idx + 1}/${beats.length}`;

    const hasPrevChapter = this.activeChapterId === '02' && idx === 0;
    const hasNextChapter = this.activeChapterId === '01' && idx === beats.length - 1;

    this.prevBeatBtn.disabled = idx <= 0 && !hasPrevChapter;
    this.prevBeatBtn.textContent = hasPrevChapter ? '◂ CH.01' : '◂ PREV';

    this.nextBeatBtn.disabled = idx >= beats.length - 1 && !hasNextChapter;
    this.nextBeatBtn.textContent = hasNextChapter ? 'CH.02: LOSS ▸' : 'NEXT ▸';

    if (b.digression) {
      this.digressionBtn.textContent = b.digression.buttonLabel;
      this.digressionBtn.hidden = false;
      this.renderDigression(b.digression);
    } else {
      this.digressionBtn.hidden = true;
      this.setDigressionOpen(false);
    }
  }

  private renderContextControls(): void {
    if (this.activeChapterId === '01') {
      this.renderChapter01Controls();
    } else {
      this.renderChapter02Controls();
    }
  }

  private renderChapter01Controls(): void {
    const b = this.activeBeat;
    const ds = this.ch01Engine.dataset;
    const act = this.ch01Engine.activation;
    const units = this.ch01Engine.hiddenUnits;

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

  private renderChapter02Controls(): void {
    const b = this.activeBeat;
    const land = this.ch02Engine.landscape;
    const lr = this.ch02Engine.learningRate;
    const pct = Math.round(this.manualFoldValue * 100);

    if (b.id === '01-staircase') {
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-row">
          <span class="toy-label">SURFACE</span>
          <button type="button" data-ch-landscape="step-staircase" class="${land === 'step-staircase' ? 'active' : ''}">0-1 STEP STAIRCASE (1958)</button>
          <button type="button" data-ch-landscape="smooth-bowl" class="${land === 'smooth-bowl' ? 'active' : 'breakthrough-chip'}">SMOOTH MSE BOWL (ADALINE 1960)</button>
        </div>
      `;
      return;
    }

    if (b.id === '02-bowl') {
      const near = (target: number) => Math.abs(lr - target) < 0.025;
      this.contextControlsEl.innerHTML = /* html */ `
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
      return;
    }

    if (b.id === '03-ravine') {
      this.contextControlsEl.innerHTML = /* html */ `
        <label class="toy-slider">
          <span class="toy-label">RELIEF</span>
          <span class="fold-end">2D</span>
          <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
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
      return;
    }

    // Beat 04: Full 3D Landscape & 4-Optimizer Race Toy
    const racers = new Set(this.ch02Engine.activeRacers);
    this.contextControlsEl.innerHTML = /* html */ `
      <label class="toy-slider">
        <span class="toy-label">RELIEF</span>
        <span class="fold-end">2D</span>
        <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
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

  private renderViewRow(): void {
    const is3DBeat =
      this.activeChapterId === '02' ||
      this.activeBeat.id === '03-fold' ||
      this.activeBeat.id === '04-toy';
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

  private syncChapterTabs(): void {
    this.chapterTabsEl
      .querySelectorAll<HTMLButtonElement>('button[data-chapter-tab]')
      .forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.chapterTab === this.activeChapterId);
      });
  }

  private syncBeatTabs(): void {
    this.beatTabsEl.querySelectorAll<HTMLButtonElement>('button[data-beat-tab]').forEach((btn) => {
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

    if (this.foldRevealActive && this.activeChapterId === '01') {
      const next = Math.min(1, this.manualFoldValue + dt * FOLD_REVEAL_RATE_PER_SEC);
      this.manualFoldValue = next;
      this.foldView?.setFoldMorph(next, false);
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
        this.activeChapterId === '02'
          ? LANDSCAPE_STEP_INTERVAL_SEC
          : this.ch01Engine.mode === 'perceptron'
            ? PERCEPTRON_STEP_INTERVAL_SEC
            : MLP_STEP_INTERVAL_SEC;
      this.stepAccumulatorSec += dt;
      let stepped = false;
      let guard = 0;
      while (this.stepAccumulatorSec >= stepInterval && guard < 4) {
        this.stepAccumulatorSec -= stepInterval;
        this.stepActiveEngine();
        stepped = true;
        guard++;
      }
      if (stepped) {
        this.publishSnapshot();
        const shouldAutoHalt =
          this.activeChapterId === '01'
            ? this.latestCh01Snapshot.converged
            : this.latestCh02Snapshot.converged ||
              this.latestCh02Snapshot.stalledOnPlateau ||
              this.latestCh02Snapshot.racers.every((r) => r.diverged);
        if (shouldAutoHalt) {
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

    const chapterTab = btn.dataset.chapterTab as ChapterId | undefined;
    if (chapterTab === '01' || chapterTab === '02') {
      if (chapterTab !== this.activeChapterId) {
        this.selectChapter(chapterTab);
      }
      return;
    }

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

    const landscape = btn.dataset.chLandscape as LandscapeKind | undefined;
    if (landscape) {
      this.setLandscape(landscape);
      return;
    }

    const lrStr = btn.dataset.chLr;
    if (lrStr !== undefined) {
      const parsed = Number(lrStr);
      if (Number.isFinite(parsed)) this.setLearningRate(parsed);
      return;
    }

    const racerId = btn.dataset.chRacer as OptimizerRacerId | undefined;
    if (racerId) {
      this.toggleRacer(racerId);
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
      this.stepBeatNavigation(-1);
    } else if (action === 'next-beat') {
      this.stepBeatNavigation(1);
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
    } else if (action === 'glossary') {
      this.setGlossaryOpen(!this.showGlossary);
    } else if (action === 'close-glossary') {
      this.setGlossaryOpen(false);
    } else if (action === 'digression') {
      this.setDigressionOpen(!this.showDigression);
    } else if (action === 'close-digression') {
      this.setDigressionOpen(false);
    } else if (action === 'open-lab') {
      this.onOpenLabCallback?.();
    }
  };

  private setGlossaryOpen(open: boolean): void {
    this.showGlossary = open;
    this.glossaryEl.hidden = !open;
    this.glossaryBtn.classList.toggle('active', open);
    this.glossaryBtn.setAttribute('aria-expanded', String(open));
    if (open) {
      this.setDigressionOpen(false);
      this.renderGlossaryList(this.glossaryFilterEl.value);
    }
  }

  private setDigressionOpen(open: boolean): void {
    this.showDigression = open && Boolean(this.activeBeat.digression);
    this.digressionEl.hidden = !this.showDigression;
    this.digressionBtn.classList.toggle('active', this.showDigression);
    this.digressionBtn.setAttribute('aria-expanded', String(this.showDigression));
    if (this.showDigression) {
      this.setGlossaryOpen(false);
    }
  }

  private renderDigression(d: ChapterDigression): void {
    this.digressionEraEl.textContent = d.era;
    this.digressionTitleEl.textContent = d.title;
    if (d.equation) {
      this.digressionEqEl.textContent = d.equation;
      this.digressionEqEl.hidden = false;
    } else {
      this.digressionEqEl.hidden = true;
    }
    this.digressionBodyEl.replaceChildren(
      ...d.sections.map((sec) => {
        const block = document.createElement('div');
        block.className = 'chapter-digression-section';
        const h3 = document.createElement('h3');
        h3.textContent = sec.heading;
        const p = document.createElement('p');
        p.textContent = sec.body;
        block.append(h3, p);
        return block;
      }),
    );
  }

  private renderGlossaryList(filter = ''): void {
    const query = filter.trim().toLowerCase();
    const all = listGlossaryEntries();
    const matched = query
      ? all.filter(
          (entry) =>
            entry.term.toLowerCase().includes(query) ||
            entry.definition.toLowerCase().includes(query),
        )
      : all;

    this.glossaryCountEl.textContent = query
      ? `${matched.length}/${all.length}`
      : `${all.length} TERMS`;

    if (matched.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'chapter-glossary-empty';
      empty.textContent = 'No matching terms.';
      this.glossaryListEl.replaceChildren(empty);
      return;
    }

    this.glossaryListEl.replaceChildren(
      ...matched.map((entry) => {
        const item = document.createElement('div');
        item.className = 'chapter-glossary-item';
        const dt = document.createElement('dt');
        dt.textContent = entry.term;
        const dd = document.createElement('dd');
        dd.textContent = entry.definition;
        item.append(dt, dd);
        return item;
      }),
    );
  }

  private stepBeatNavigation(delta: -1 | 1): void {
    const beats = beatsForChapter(this.activeChapterId);
    const idx = beats.findIndex((b) => b.id === this.activeBeat.id);
    const nextIdx = idx + delta;
    if (nextIdx >= 0 && nextIdx < beats.length) {
      this.selectBeat(beats[nextIdx].id);
      return;
    }
    if (delta === 1 && this.activeChapterId === '01') {
      this.selectChapter('02', CHAPTER_02_BEATS[0].id);
    } else if (delta === -1 && this.activeChapterId === '02') {
      this.selectChapter('01', CHAPTER_01_BEATS[CHAPTER_01_BEATS.length - 1].id);
    }
  }

  private readonly onHudInput = (e: Event): void => {
    const input = e.target;
    if (!(input instanceof HTMLInputElement)) return;
    if (input.dataset.chInput === 'foldMorph') {
      this.setFoldMorph(Number(input.value), false);
    } else if (input.dataset.chInput === 'learningRate') {
      const lr = Number(input.value);
      if (Number.isFinite(lr) && lr > 0) {
        this.ch02Engine.setLearningRate(lr);
        const out = this.contextControlsEl.querySelector<HTMLElement>(
          'output[data-ch-field="lrOut"]',
        );
        if (out) out.textContent = lr.toFixed(2);
        this.publishSnapshot();
      }
    } else if (input.dataset.chInput === 'glossaryFilter') {
      this.renderGlossaryList(input.value);
    }
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (e.key === 'Escape' && (this.showGlossary || this.showDigression)) {
      this.setGlossaryOpen(false);
      this.setDigressionOpen(false);
      return;
    }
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
      this.stepBeatNavigation(-1);
    } else if (key === ']') {
      this.stepBeatNavigation(1);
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
    } else if (key === 'g') {
      this.setGlossaryOpen(!this.showGlossary);
    }
  };

  private query<T extends HTMLElement>(parent: HTMLElement, selector: string): T {
    const el = parent.querySelector<T>(selector);
    if (!el) throw new Error(`Missing chapter HUD element: ${selector}`);
    return el;
  }
}

export function beatsForChapter(chapterId: ChapterId): readonly ChapterBeatSpec[] {
  return chapterId === '02' ? CHAPTER_02_BEATS : CHAPTER_01_BEATS;
}

export function inferChapterFromBeat(beatId: ChapterBeatId | undefined): ChapterId | undefined {
  if (!beatId) return undefined;
  if (CHAPTER_02_BEATS.some((b) => b.id === beatId)) return '02';
  if (CHAPTER_01_BEATS.some((b) => b.id === beatId)) return '01';
  return undefined;
}
