import { NetlifyIdentityClient, type IdentityClient, type IdentityUserInfo } from './auth/identityClient';
import {
  completedMissionIds,
  type GameMode,
  GameProgressStore,
  isComponentAvailable,
  isMissionAvailable,
  missionById,
  MISSIONS,
  type MissionRunState,
  observeDuel,
  rankedMatchups,
  observeTraining,
  rankFor,
  recordDuel,
  recordMission,
  startMission,
} from './game';
import {
  ComparisonPanel,
  type ComparisonEndpoint,
  type ComparisonSeriesEntry,
  EmbeddingInspector,
  GamePanel,
  HyperparamForm,
  starString,
  PersistenceController,
  PipelineConfigurator,
  type PersistableCheckpoint,
  type PersistableSimulation,
  SoftmaxInspector,
  Sparkline,
  TanhInspector,
} from './hud';
import {
  type AlgorithmEngine,
  AlgorithmRegistry,
  type AlgorithmEntry,
  type AlgorithmTelemetrySummary,
  type AlgorithmWeights,
  BASELINE_LINKABLE_ALGORITHMS,
  BaselineOptimizerBridge,
  BaselineProbeBridge,
  DEFAULT_TRAINER_CONFIG,
  describeStage,
  findSpeedStopIndex,
  formatSpeedLabel,
  formatStageSwap,
  HOT_SWAPPABLE_STAGE_KEYS,
  isBaselinePointCloudConsumer,
  isPipelineCore,
  LinkedProbeEngine,
  LiveEmbeddingFeed,
  PIPELINE_CORE_IDS,
  SecondaryFixtureScheduler,
  ShadowBaselineComparator,
  type ShadowBaselineComparison,
  SimulationLoop,
  SPEED_STOPS,
  speedStopAt,
  STAGE_PARAM_KEYS,
  SwapDuel,
  STAGE_SLOTS,
  stageSlotForParamKey,
  isStageClocked,
  splitStageRecord,
  withStageRecord,
  type StageSlotId,
  type StageSwapMarker,
  Trainer,
  trailingMean,
} from './model';
import {
  BanditGaugeView,
  CompositePipelineScene,
  DEFAULT_VIEW_OPTIONS,
  LossSurfaceView,
  type RendererStats,
  SceneController,
  type ViewOptions,
  type ViewPreset,
  type VisualizationSceneHandle,
} from './scene';
import {
  createApiRuntimeStorage,
  createMemoryRuntimeStorage,
  probeStorageHealth,
  StorageApiClient,
  type RuntimeStorage,
} from './storage';
import type {
  HyperparameterValue,
  NetworkInspectionTarget,
  TelemetryState,
  TokenProbability,
  TrainingSnapshot,
} from './telemetry/types';

export interface WorkstationOptions {
  readonly root: HTMLElement;
  readonly initialAlgorithmId?: string;
  readonly initialStep?: number;
  readonly initialPaused?: boolean;
  readonly initialView?: ViewPreset;
  /** Stage components to mount at boot, keyed by hyperparameter (from a shared link). */
  readonly initialStage?: Readonly<Record<string, string>>;
  readonly seed?: number;
  /** Optional callback to return from the open CAD Lab to guided Monograph Mode. */
  readonly onOpenMonograph?: () => void;
}

export interface WorkstationHandle {
  readonly activeAlgorithmId: string;
  /** Every model the Lab can mount, in registry order. */
  readonly algorithmIds: readonly string[];
  readonly step: number;
  selectAlgorithm(id: string): void;
  setRunning(running: boolean): void;
  stepOnce(): void;
  reset(): void;
  setView(preset: ViewPreset): void;
  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void;
  setCompareMode(enabled: boolean): void;
  setBaselineLinked(enabled: boolean): void;
  openMonograph?(): void;
  getStats(): RendererStats;
  getLossHistoryLength(): number;
  getPersistenceSummary(): ReturnType<PersistenceController['getStateSummary']>;
}

type BooleanViewOption = 'grid' | 'links' | 'pulses' | 'orbit' | 'bloom' | 'manifold';

/** World-X extent shown by the EMBED view (context column to embedding block). */
const EMBED_SPAN_X: readonly [number, number] = [-13.4, -1.2];
const EMBED_MAX_ZOOM = 1.55;

const VIEWS: readonly ViewPreset[] = ['iso', 'top', 'front', 'side', 'embed'];
const TOGGLES: readonly BooleanViewOption[] = ['grid', 'links', 'pulses', 'orbit', 'bloom', 'manifold'];
const TOGGLE_KEYS: Record<string, BooleanViewOption> = {
  g: 'grid',
  l: 'links',
  p: 'pulses',
  o: 'orbit',
  b: 'bloom',
  m: 'manifold',
};
const HISTORY_LIMIT = 400;
const CONVERGED_HOLD_DURATION_SEC = 2.5;
/** Hyperparameters that may be adjusted live on a resumed/saved run without invalidating prior weights. */
const LIVE_TUNABLE_HYPERPARAMS: ReadonlySet<string> = new Set([
  'learningRate',
  ...HOT_SWAPPABLE_STAGE_KEYS,
]);
const DEFAULT_PIPELINE_CORE_ID = 'char-mlp';
/** Core the campaign is played on. */
const CAMPAIGN_CORE_ID = 'char-mlp';
const DUEL_HORIZON_STEPS = 120;
const TOAST_DURATION_MS = 5000;

/**
 * Unified Multi-Algorithm Workstation composition root.
 *
 * Composes `AlgorithmRegistry`, `SceneController`, `SimulationLoop`, modular
 * CAD HUD panels (`PipelineConfigurator`, `HyperparamForm`, `RunScrubber` /
 * `PersistenceController`, telemetry trace, conditional Softmax readout), and
 * guarantees leak-free GPU + simulation disposal when switching algorithms.
 */
export class WorkstationController {
  private readonly root: HTMLElement;
  private readonly registry: AlgorithmRegistry;
  private readonly scene: SceneController;
  private readonly baseSeed: number;
  private readonly onOpenMonograph: (() => void) | null;
  private readonly viewOptions: ViewOptions = { ...DEFAULT_VIEW_OPTIONS };
  private activeView: ViewPreset;

  // Layout containers
  private readonly viewportEl: HTMLElement;
  private readonly hudEl: HTMLElement;
  private readonly leftColEl: HTMLElement;
  private readonly rightColEl: HTMLElement;
  private readonly titlePanelEl: HTMLElement;
  private readonly metricsPanelEl: HTMLElement;
  private readonly softmaxPanelEl: HTMLElement;
  private readonly viewportBarEl: HTMLElement;
  private readonly controlsEl: HTMLElement;

  // Modular widgets
  private readonly stage: PipelineConfigurator;
  private readonly hyperparams: HyperparamForm;
  private readonly comparison: ComparisonPanel;
  private readonly sparkline: Sparkline;
  private readonly persistence: PersistenceController;
  private identityClient: IdentityClient | null = null;
  private unsubscribeIdentity: (() => void) | null = null;
  private readonly inspector: EmbeddingInspector;
  private readonly tanhInspector: TanhInspector;
  private readonly softmaxInspector: SoftmaxInspector;

  // Dynamic HUD element caches
  private readonly fieldEls = new Map<string, HTMLElement>();
  private readonly topkListEl: HTMLOListElement;
  private topkRows: { label: HTMLElement; bar: HTMLElement; value: HTMLElement }[] = [];
  private readonly playBtn: HTMLButtonElement;
  private readonly compareBtn: HTMLButtonElement;
  private readonly loopBtn: HTMLButtonElement;
  private readonly linkBaseBtn: HTMLButtonElement;
  private readonly keysBtn: HTMLButtonElement;
  private readonly keysLegendEl: HTMLElement;
  private readonly baselineLinkBarEl: HTMLElement;
  private readonly inspectRowEl: HTMLElement;
  private readonly hiddenInspectBtn: HTMLButtonElement;
  private readonly outputInspectBtn: HTMLButtonElement;
  private readonly embedViewBtn: HTMLButtonElement;
  private readonly manifoldToggleBtn: HTMLButtonElement;
  private readonly spreadRowEl: HTMLElement;
  private readonly spreadInput: HTMLInputElement;
  private readonly spreadOutEl: HTMLElement;
  private readonly speedInput: HTMLInputElement;
  private readonly speedOutEl: HTMLElement;
  private activeInspection: NetworkInspectionTarget | null = null;

  // Active simulation state
  private activeEntry: AlgorithmEntry;
  private activeScene: VisualizationSceneHandle | null = null;
  private activeEngine: AlgorithmEngine<unknown, unknown> | null = null;
  private simulation!: SimulationLoop<unknown, unknown>;
  private readonly lossHistory: number[] = [];
  private readonly seriesHistories = new Map<string, number[]>();
  private readonly enabledSeries = new Set<string>();
  private compareMode = false;
  private autoLoop = true;
  private linkBaseline = false;
  private showKeys = false;
  private convergedHoldSec = 0;
  private shadowBaseline: ShadowBaselineComparator | null = null;
  private probeBridge: BaselineProbeBridge | null = null;
  private activeProbeId = 'none';
  private readonly fixtureScheduler = new SecondaryFixtureScheduler({ maxFrameBudgetMs: 2.0 });
  private sidecarOptimizerBridge: BaselineOptimizerBridge | null = null;
  private sidecarProbeEngine: AlgorithmEngine<unknown, unknown> | null = null;
  private sidecarProbeEntry: AlgorithmEntry | null = null;
  private mountedProbeId = 'none';
  private sidecarOptimizerKey = '';
  private sidecarSignature = '';
  private lastPipelineCoreId = DEFAULT_PIPELINE_CORE_ID;
  private readonly stageMarkers: StageSwapMarker[] = [];
  private lossSampleTotal = 0;
  private readonly game: GamePanel;
  private readonly gameStore = new GameProgressStore();
  private readonly toastEl: HTMLElement;
  private toastUntil = 0;
  private duel: SwapDuel | null = null;
  private duelStartSample = 0;
  private duelSlotId: StageSlotId | null = null;
  private activeMission: MissionRunState | null = null;
  private latestShadowComparison: ShadowBaselineComparison | null = null;
  private latestSnapshot: unknown = null;
  private latestSummary: AlgorithmTelemetrySummary | null = null;
  private pinnedBaseline: {
    readonly endpoint: ComparisonEndpoint;
    readonly snapshot: unknown;
  } | null = null;
  private selectedCkptA: number | null = null;
  private selectedCkptB: number | null = null;
  private rateSample: { step: number; time: number } | null = null;
  private stepsPerSecond = 0;

  private rafId: number | null = null;
  private lastFrameTime = 0;
  private disposed = false;

  constructor(options: WorkstationOptions) {
    this.root = options.root;
    this.registry = new AlgorithmRegistry();
    this.baseSeed = options.seed ?? 1337;
    this.onOpenMonograph = options.onOpenMonograph ?? null;
    this.activeView =
      options.initialView && VIEWS.includes(options.initialView) ? options.initialView : 'iso';

    this.viewportEl = document.createElement('div');
    this.viewportEl.className = 'viewport';
    this.hudEl = document.createElement('div');
    this.hudEl.className = 'hud';

    this.leftColEl = document.createElement('div');
    this.leftColEl.className = 'hud-col-left';
    this.rightColEl = document.createElement('div');
    this.rightColEl.className = 'hud-col-right';

    this.titlePanelEl = document.createElement('section');
    this.titlePanelEl.className = 'panel title-block';
    this.titlePanelEl.innerHTML = /* html */ `
      <div class="title-block-top">
        <div class="title">VML<span class="sep">//</span>CAD-1</div>
        ${
          this.onOpenMonograph
            ? '<button type="button" class="open-monograph-btn" data-action="open-monograph" title="Return to guided Monograph Mode">◂ MONOGRAPH</button>'
            : ''
        }
      </div>
      <div class="subtitle" data-field="subtitle">CHAR-MLP · PIPELINE</div>
      <div class="meta">
        <span>DWG VML-001</span>
        <span data-field="waveBadge">STAGE</span>
        <span data-field="viewKind">NETWORK</span>
      </div>
    `;

    this.metricsPanelEl = document.createElement('section');
    this.metricsPanelEl.className = 'panel metrics';
    this.metricsPanelEl.innerHTML = /* html */ `
      <h2>TELEMETRY</h2>
      <div class="baseline-link-bar" data-field="baselineLinkBar" hidden></div>
      <dl>
        <dt>STATE</dt><dd data-field="state">HALTED</dd>
        <dt>STEP</dt><dd data-field="step">000000</dd>
        <dt data-field="primaryLabel">LOSS</dt><dd data-field="primaryVal">--</dd>
        <dt data-field="secondaryLabel">METRIC</dt><dd data-field="secondaryVal">--</dd>
        <dt>STEPS/S</dt><dd data-field="sps">0</dd>
      </dl>
      <h3>METRIC TRACE</h3>
      <canvas class="sparkline"></canvas>
      <div class="stage-swap-readout" data-field="swapReadout" hidden></div>
    `;

    const paramsRoot = document.createElement('section');
    const gameRoot = document.createElement('section');
    this.leftColEl.append(this.titlePanelEl, this.metricsPanelEl, paramsRoot, gameRoot);
    this.toastEl = document.createElement('div');
    this.toastEl.className = 'game-toast';
    this.toastEl.hidden = true;
    this.toastEl.setAttribute('role', 'status');

    const pickerRoot = document.createElement('section');
    this.softmaxPanelEl = document.createElement('section');
    this.softmaxPanelEl.className = 'panel softmax';
    this.softmaxPanelEl.hidden = true;
    this.softmaxPanelEl.innerHTML = /* html */ `
      <h2>SOFTMAX<span class="sep">//</span>NEXT TOKEN</h2>
      <div class="probe">
        <span>CTX</span><code data-field="context"></code>
        <span>TGT</span><code data-field="target"></code>
        <span>P</span><code data-field="targetP"></code>
      </div>
      <ol class="topk"></ol>
    `;
    const compareRoot = document.createElement('section');
    const scrubberRoot = document.createElement('section');
    this.rightColEl.append(pickerRoot, this.softmaxPanelEl, compareRoot, scrubberRoot);

    this.viewportBarEl = document.createElement('section');
    this.viewportBarEl.className = 'panel viewport-bar';
    this.viewportBarEl.innerHTML = /* html */ `
      <div class="row views">
        <span class="row-label">VIEW</span>
        ${VIEWS.map((v) => `<button type="button" data-view="${v}">${v.toUpperCase()}</button>`).join('')}
      </div>
      <div class="row toggles">
        <span class="row-label">LAYER</span>
        ${TOGGLES.map((t) => `<button type="button" data-toggle="${t}">${t.toUpperCase()}</button>`).join('')}
      </div>
      <label class="slider spread-row" data-spread-row="true">
        <span class="row-label">SPREAD</span>
        <input type="range" data-input="manifoldSpread" min="1" max="3" step="0.1" value="1" />
        <output data-field="spreadOut">1.0×</output>
      </label>
    `;

    this.controlsEl = document.createElement('section');
    this.controlsEl.className = 'panel controls';
    this.controlsEl.innerHTML = /* html */ `
      <div class="controls-header">
        <h2>CONTROL</h2>
        <button type="button" class="keys-toggle" data-action="keys" title="Toggle keyboard shortcuts">? KEYS</button>
      </div>
      <div class="row">
        <button type="button" data-action="play" class="primary">RUN</button>
        <button type="button" data-action="step">STEP</button>
        <button type="button" data-action="reset">RESET</button>
      </div>
      <label class="slider">
        <span>SPD</span>
        <input type="range" data-input="speed" step="1" min="0" max="${SPEED_STOPS.length - 1}" />
        <output data-field="speedOut"></output>
      </label>
      <div class="row modes">
        <span class="row-label">MODE</span>
        <button type="button" data-action="compare">COMPARE</button>
        <button type="button" data-action="loop">LOOP</button>
        <button type="button" data-action="link-baseline">LINK BASE</button>
      </div>
      <div class="row inspect-row" data-inspect-row="true">
        <span class="row-label">INSPECT</span>
        <button type="button" data-inspect="embedding">TABLE C</button>
        <button type="button" data-inspect="hidden">TANH 24</button>
        <button type="button" data-inspect="output">SOFTMAX 27</button>
      </div>
      <div class="keys" data-keys-legend="true" hidden>SPACE run/halt · . step · R reset · 1-5 view · G L P O B M C U K toggles · drag orbit · right/shift-drag pan · wheel zoom</div>
    `;

    const inspectorRoot = document.createElement('section');
    const tanhRoot = document.createElement('section');
    const softmaxRoot = document.createElement('section');
    this.hudEl.append(
      this.leftColEl,
      this.rightColEl,
      this.viewportBarEl,
      this.controlsEl,
      inspectorRoot,
      this.toastEl,
      tanhRoot,
      softmaxRoot,
    );
    this.root.replaceChildren(this.viewportEl, this.hudEl);

    this.hudEl.querySelectorAll<HTMLElement>('[data-field]').forEach((el) => {
      this.fieldEls.set(el.dataset.field ?? '', el);
    });
    this.topkListEl = this.query<HTMLOListElement>(this.softmaxPanelEl, '.topk');
    this.playBtn = this.query<HTMLButtonElement>(this.controlsEl, '[data-action="play"]');
    this.compareBtn = this.query<HTMLButtonElement>(this.controlsEl, '[data-action="compare"]');
    this.loopBtn = this.query<HTMLButtonElement>(this.controlsEl, '[data-action="loop"]');
    this.linkBaseBtn = this.query<HTMLButtonElement>(this.controlsEl, '[data-action="link-baseline"]');
    this.keysBtn = this.query<HTMLButtonElement>(this.controlsEl, '[data-action="keys"]');
    this.keysLegendEl = this.query<HTMLElement>(this.controlsEl, '[data-keys-legend="true"]');
    this.baselineLinkBarEl = this.query<HTMLElement>(this.metricsPanelEl, '[data-field="baselineLinkBar"]');
    this.inspectRowEl = this.query<HTMLElement>(this.controlsEl, '[data-inspect-row="true"]');
    this.hiddenInspectBtn = this.query<HTMLButtonElement>(this.controlsEl, '[data-inspect="hidden"]');
    this.outputInspectBtn = this.query<HTMLButtonElement>(this.controlsEl, '[data-inspect="output"]');
    this.embedViewBtn = this.query<HTMLButtonElement>(this.viewportBarEl, '[data-view="embed"]');
    this.manifoldToggleBtn = this.query<HTMLButtonElement>(this.viewportBarEl, '[data-toggle="manifold"]');
    this.spreadRowEl = this.query<HTMLElement>(this.viewportBarEl, '[data-spread-row="true"]');
    this.spreadInput = this.query<HTMLInputElement>(this.viewportBarEl, '[data-input="manifoldSpread"]');
    this.spreadOutEl = this.query<HTMLElement>(this.viewportBarEl, '[data-field="spreadOut"]');
    this.speedInput = this.query<HTMLInputElement>(this.controlsEl, '[data-input="speed"]');
    this.speedOutEl = this.query<HTMLElement>(this.controlsEl, '[data-field="speedOut"]');
    this.sparkline = new Sparkline(this.query<HTMLCanvasElement>(this.metricsPanelEl, 'canvas.sparkline'));

    this.scene = new SceneController(this.viewportEl);
    this.scene.setView(this.activeView);
    this.scene.update(5);

    this.stage = new PipelineConfigurator(pickerRoot, {
      onSwap: (slotId, value) => this.handleStageSwap(slotId, value),
      onFocus: (slotId) => this.focusStageSlot(slotId),
      onSelectSandbox: (id) => {
        if (id !== this.activeEntry.descriptor.id) this.selectAlgorithm(id);
      },
      onEnterPipeline: () => this.selectAlgorithm(this.lastPipelineCoreId),
      onShare: () => this.copyStageLink(),
    });

    this.game = new GamePanel(gameRoot, {
      onSetMode: (mode) => this.setGameMode(mode),
      onStartMission: (id) => this.startMissionRun(id),
      onAbandonMission: () => {
        this.activeMission = null;
        this.syncHyperparamForm();
        this.renderGame();
      },
    });

    this.hyperparams = new HyperparamForm(paramsRoot, {
      onChange: (key, value) => this.handleHyperparamChange(key, value),
    });

    this.comparison = new ComparisonPanel(compareRoot, {
      onToggleSeries: (seriesId) => this.toggleSeries(seriesId),
      onPinBaseline: () => this.pinBaseline(),
      onClearBaseline: () => this.clearBaseline(),
      onSelectCheckpointPair: (idxA, idxB) => {
        this.selectedCkptA = idxA;
        this.selectedCkptB = idxB;
        this.renderComparison();
        void Promise.all([
          idxA !== null ? this.persistence.hydrateCheckpointAtIndex(idxA) : Promise.resolve(null),
          idxB !== null ? this.persistence.hydrateCheckpointAtIndex(idxB) : Promise.resolve(null),
        ]).then(() => {
          if (!this.disposed) this.renderComparison();
        });
      },
    });

    const persistable: PersistableSimulation = {
      get currentStep() {
        return 0;
      },
      pause: () => this.simulation.pause(),
      getRunMetadata: () => this.buildRunMetadata(),
      captureCheckpoint: () => this.captureCheckpoint(),
      restoreCheckpoint: (cp, history) => this.restoreCheckpoint(cp, history),
      selectAlgorithm: (id) => {
        if (this.registry.has(id) && id !== this.activeEntry.descriptor.id) {
          this.selectAlgorithm(id, { preservePersistence: true });
        }
      },
      applyRunConfig: (config) => this.applyRunConfig(config),
    };
    Object.defineProperty(persistable, 'currentStep', {
      get: () => this.simulation.currentEngine.step,
    });

    this.persistence = new PersistenceController({
      storage: createMemoryRuntimeStorage(),
      storagePromise: this.bootstrapCloudStorage(),
      simulation: persistable,
      root: scrubberRoot,
      autoSaveEvery: 50,
      onCheckpointApplied: () => this.scene.clearTransient(),
      onCheckpointsChanged: () => {
        this.renderComparison();
        this.syncHyperparamForm();
      },
      onSignIn: () => this.identityClient?.openLogin(),
      onSignOut: () => {
        void this.identityClient?.logout();
      },
    });

    this.inspector = new EmbeddingInspector(inspectorRoot, {
      onSelectRow: (row) =>
        this.setInspectionTarget(row !== null ? { kind: 'embedding', index: row } : null),
    });
    this.tanhInspector = new TanhInspector(tanhRoot, {
      onSelectUnit: (unit) =>
        this.setInspectionTarget(unit !== null ? { kind: 'hidden', index: unit } : null),
      onSelectEmbeddingRow: (row) =>
        this.setInspectionTarget({ kind: 'embedding', index: row }),
    });
    this.softmaxInspector = new SoftmaxInspector(softmaxRoot, {
      onSelectToken: (token) =>
        this.setInspectionTarget(token !== null ? { kind: 'output', index: token } : null),
      onSelectHiddenUnit: (unit) =>
        this.setInspectionTarget({ kind: 'hidden', index: unit }),
    });
    this.scene.setOnInspectTargetSelect((target) => this.setInspectionTarget(target));

    this.titlePanelEl.addEventListener('click', this.onControlsClick);
    this.viewportBarEl.addEventListener('click', this.onControlsClick);
    this.viewportBarEl.addEventListener('input', this.onControlsInput);
    this.controlsEl.addEventListener('click', this.onControlsClick);
    this.controlsEl.addEventListener('input', this.onControlsInput);
    window.addEventListener('keydown', this.onKey);
    this.root.addEventListener('dragover', this.onDragOver);
    this.root.addEventListener('dragleave', this.onDragLeave);
    this.root.addEventListener('drop', this.onDrop);

    this.activeEntry = this.registry.getOrDefault(options.initialAlgorithmId);
    this.mountAlgorithm(this.activeEntry, true);
    if (options.initialStage) this.applyRunConfig(options.initialStage);
    this.enforceInventory();
    this.renderGame();

    const initialStep = Math.max(0, Math.trunc(options.initialStep ?? 0));
    for (let i = 0; i < initialStep; i++) {
      this.simulation.stepOnce();
    }
    this.scene.update(0.25);

    if (!options.initialPaused) {
      this.simulation.play();
    }
    this.syncControlButtons();
    this.scene.render();

    void this.persistence.init();

    this.lastFrameTime = performance.now();
    this.rafId = requestAnimationFrame(this.onFrame);
  }

  get activeAlgorithmId(): string {
    return this.activeEntry.descriptor.id;
  }

  get currentStep(): number {
    return this.simulation.currentEngine.step;
  }

  getSceneStats(): RendererStats {
    return this.scene.getStats();
  }

  getLossHistoryLength(): number {
    return this.lossHistory.length;
  }

  getPersistenceSummary(): ReturnType<PersistenceController['getStateSummary']> {
    return this.persistence.getStateSummary();
  }

  selectAlgorithm(id: string, opts: { readonly preservePersistence?: boolean } = {}): void {
    const nextEntry = this.registry.get(id);
    this.simulation.pause();
    this.activeEntry = nextEntry;
    this.mountAlgorithm(nextEntry, !opts.preservePersistence);
    this.scene.update(0.25);
    this.scene.render();
  }

  setRunning(running: boolean): void {
    if (running) {
      this.persistence.notifyResumed();
      this.simulation.play();
    } else {
      this.convergedHoldSec = 0;
      this.simulation.pause();
    }
  }

  stepOnce(): void {
    this.convergedHoldSec = 0;
    this.persistence.notifyResumed();
    this.scene.triggerStagedStep(3.0);
    this.simulation.stepOnce();
    this.scene.update(0.25);
    this.scene.render();
  }

  reset(): void {
    this.convergedHoldSec = 0;
    this.simulation.reset();
    this.persistence.notifyReset();
    this.scene.update(0.25);
    this.scene.render();
  }

  /** Applies the active view preset, widened to take in an upstream corpus station if one is mounted. */
  private frameMountedScene(): void {
    if (this.activeView === 'embed' && this.activeEntry.descriptor.id !== 'char-mlp') this.activeView = 'iso';
    this.setView(this.activeView);
    if (this.hasCorpusFixture() && this.activeView !== 'embed') {
      this.scene.frameSpanX(undefined, undefined, 1, this.freeViewportFraction());
    }
  }

  /** True when the scene carries corpus and sample panels upstream of the core (own slot, or built into Char-MLP). */
  private hasCorpusFixture(): boolean {
    if (this.activeEntry.descriptor.id === 'char-mlp') return true;
    return this.activeScene instanceof CompositePipelineScene && this.activeScene.getSlotFixture('corpus') !== null;
  }

  /** Share of the viewport width left between the two HUD columns. */
  private freeViewportFraction(): number {
    const total = this.viewportEl.clientWidth;
    const covered = this.leftColEl.offsetWidth + this.rightColEl.offsetWidth;
    if (!(total > 0) || !(covered > 0)) return 0.6;
    return Math.max(0.3, Math.min(1, (total - covered - 48) / total));
  }

  setView(preset: ViewPreset): void {
    this.activeView = preset;
    this.scene.setView(preset);
    // Orthographic presets assume the whole viewport; fit the rail between the HUD columns.
    const free = this.freeViewportFraction();
    if (preset === 'front' || preset === 'top') this.scene.frameSpanX(undefined, undefined, 1, free);
    // The embedding close-up spans corpus stream to embedding block; keep it between the HUD columns.
    else if (preset === 'embed') {
      // The core's berth moves when sidecar fixtures mount, so measure from where it stands now.
      const core = this.activeScene instanceof CompositePipelineScene ? this.activeScene.getSlotSpanX('core') : null;
      const minX = core?.minX ?? EMBED_SPAN_X[0];
      this.scene.frameSpanX(minX, minX + (EMBED_SPAN_X[1] - EMBED_SPAN_X[0]), EMBED_MAX_ZOOM, free, 1.75, 0.2);
    }
    this.scene.update(5);
    this.scene.render();
    this.syncControlButtons();
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    this.viewOptions[key] = value;
    this.scene.setOption(key, value);
    this.scene.render();
    this.syncControlButtons();
  }

  setCompareMode(enabled: boolean): void {
    this.compareMode = enabled;
    this.syncControlButtons();
    this.renderComparison();
  }

  setAutoLoop(enabled: boolean): void {
    this.autoLoop = enabled;
    if (!enabled) this.convergedHoldSec = 0;
    this.syncControlButtons();
  }

  setBaselineLinked(enabled: boolean): void {
    if (this.linkBaseline === enabled) return;
    const wasRunning = this.simulation?.isRunning ?? false;
    this.linkBaseline = enabled;
    this.mountAlgorithm(this.activeEntry, false);
    this.syncControlButtons();
    if (wasRunning) {
      this.simulation.play();
    } else {
      this.scene.update(0.25);
      this.scene.render();
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.titlePanelEl.removeEventListener('click', this.onControlsClick);
    this.viewportBarEl.removeEventListener('click', this.onControlsClick);
    this.viewportBarEl.removeEventListener('input', this.onControlsInput);
    this.controlsEl.removeEventListener('click', this.onControlsClick);
    this.controlsEl.removeEventListener('input', this.onControlsInput);
    window.removeEventListener('keydown', this.onKey);
    this.root.removeEventListener('dragover', this.onDragOver);
    this.root.removeEventListener('dragleave', this.onDragLeave);
    this.root.removeEventListener('drop', this.onDrop);

    this.simulation.pause();
    this.unsubscribeIdentity?.();
    this.unsubscribeIdentity = null;
    this.identityClient?.dispose();
    this.identityClient = null;
    this.inspector.dispose();
    this.tanhInspector.dispose();
    this.softmaxInspector.dispose();
    this.persistence.dispose();
    this.comparison.dispose();
    this.stage.dispose();
    this.hyperparams.dispose();
    this.game.dispose();
    this.scene.dispose();
    this.activeScene = null;
    this.root.replaceChildren();
  }

  createHandle(): WorkstationHandle {
    const controller = this;
    return {
      get activeAlgorithmId() {
        return controller.activeAlgorithmId;
      },
      get algorithmIds() {
        return controller.registry.listDescriptors().map((d) => d.id);
      },
      get step() {
        return controller.currentStep;
      },
      selectAlgorithm: (id) => this.selectAlgorithm(id),
      setRunning: (running) => this.setRunning(running),
      stepOnce: () => this.stepOnce(),
      reset: () => this.reset(),
      setView: (preset) => this.setView(preset),
      setOption: (key, value) => this.setOption(key, value),
      setCompareMode: (enabled) => this.setCompareMode(enabled),
      setBaselineLinked: (enabled) => this.setBaselineLinked(enabled),
      openMonograph: () => this.onOpenMonograph?.(),
      getStats: () => this.getSceneStats(),
      getLossHistoryLength: () => this.getLossHistoryLength(),
      getPersistenceSummary: () => this.getPersistenceSummary(),
    };
  }

  private mountAlgorithm(entry: AlgorithmEntry, resetPersistence: boolean): void {
    this.clearLossHistory();
    this.seriesHistories.clear();
    this.enabledSeries.clear();
    this.pinnedBaseline = null;
    this.selectedCkptA = null;
    this.selectedCkptB = null;
    this.latestSnapshot = null;
    this.latestSummary = null;
    this.latestShadowComparison = null;
    this.shadowBaseline = null;
    this.probeBridge = null;
    this.activeProbeId = 'none';
    this.clearPipelineSidecars();
    this.convergedHoldSec = 0;
    this.rateSample = null;
    this.stepsPerSecond = 0;

    if (resetPersistence) {
      this.persistence.notifyReset();
    }

    const desc = entry.descriptor;
    const linkable = BASELINE_LINKABLE_ALGORITHMS.has(desc.id);
    this.linkBaseBtn.disabled = !linkable;
    this.linkBaseBtn.title = linkable
      ? 'Link baseline char-mlp state & action comparison'
      : 'Baseline linking not available for this algorithm';
    const isCharMlp = desc.id === 'char-mlp';
    this.inspectRowEl.hidden = !isCharMlp;
    this.embedViewBtn.hidden = !isCharMlp;
    this.manifoldToggleBtn.hidden = !isCharMlp;
    this.setInspectionTarget(null);
    const onStage = isPipelineCore(desc.id);
    if (onStage) this.lastPipelineCoreId = desc.id;
    if (desc.id !== CAMPAIGN_CORE_ID) this.activeMission = null;
    this.setField('subtitle', `${desc.shortName.toUpperCase()} · ${onStage ? 'PIPELINE' : 'SANDBOX'}`);
    this.setField('waveBadge', onStage ? 'STAGE' : 'SANDBOX');
    this.setField('viewKind', (desc.supportedViews[0] ?? 'scene').toUpperCase());

    this.simulation = new SimulationLoop(
      ({ seed, hyperparameters }) => {
        if (this.linkBaseline && desc.id === 'gradient-optimizers') {
          const lr =
            typeof hyperparameters.learningRate === 'number'
              ? hyperparameters.learningRate
              : DEFAULT_TRAINER_CONFIG.learningRate;
          return new BaselineOptimizerBridge({ seed, learningRate: lr });
        }
        const baseEngine = entry.createEngine(seed, hyperparameters);
        if (this.linkBaseline && desc.id !== 'char-mlp' && isBaselinePointCloudConsumer(baseEngine)) {
          const bridge = new BaselineProbeBridge({ seed: this.baseSeed });
          this.probeBridge = bridge;
          return new LinkedProbeEngine(baseEngine, bridge);
        }
        return baseEngine;
      },
      {
        seed: this.baseSeed,
        stepsPerTick: entry.defaultStepsPerTick,
        stepIntervalSec: entry.defaultStepIntervalSec ?? 0,
        hooks: {
          onEngineChanged: (engine, reason) => {
            // A fresh engine is a fresh attempt at the active order.
            const mission = missionById(this.activeMission?.missionId);
            if (mission && this.activeMission?.phase === 'active') {
              this.activeMission = startMission(mission);
            }
            this.activeEngine = engine;
            this.shadowBaseline =
              this.linkBaseline && engine instanceof Trainer
                ? new ShadowBaselineComparator({
                    seed: this.baseSeed,
                    learningRate: engine.learningRate,
                    corpusId: engine.corpusId,
                  })
                : null;
            this.latestShadowComparison = null;
            if (!(engine instanceof LinkedProbeEngine)) {
              this.probeBridge = null;
            }
            const nextScene = entry.createScene(engine);
            this.activeScene = nextScene;
            this.scene.mountScene(nextScene);
            this.syncPipelineSidecars(engine);
            // A newly selected core starts from a clean framing; a reset keeps the operator's camera.
            if (reason === 'initial') this.frameMountedScene();
            this.clearLossHistory();
            this.seriesHistories.clear();
            this.pinnedBaseline = null;
            this.syncHyperparamForm(engine);
          },
          onSnapshot: (snapshot) => this.handleSnapshot(snapshot),
          onStatus: (status) =>
            this.handleStatus(status.running, status.stepsPerTick, status.stepIntervalSec),
          onReset: () => {
            this.clearLossHistory();
            this.seriesHistories.clear();
            this.pinnedBaseline = null;
            this.latestShadowComparison = null;
            this.selectedCkptA = null;
            this.selectedCkptB = null;
            this.rateSample = null;
            this.scene.clearTransient();
          },
        },
      },
    );
    this.syncControlButtons();
  }

  private handleHyperparamChange(key: string, value: HyperparameterValue): void {
    const hasActiveSavedRun = this.persistence?.getStateSummary().activeRunId !== null;
    if (hasActiveSavedRun && !LIVE_TUNABLE_HYPERPARAMS.has(key)) {
      this.syncHyperparamForm();
      return;
    }

    if (key === 'probe') {
      const nextProbe = typeof value === 'string' ? value : 'none';
      if (nextProbe !== this.activeProbeId) {
        this.activeProbeId = nextProbe;
        const engine = this.activeEngine ?? this.simulation?.currentEngine;
        if (engine) this.syncPipelineSidecars(engine);
        this.syncHyperparamForm();
        this.scene.update(0.25);
        this.scene.render();
      }
      return;
    }

    const prevStep = this.simulation.currentEngine.step;
    this.simulation.setHyperparameter(key, value);
    if (this.rebuildForStructuralSwap(key)) return;
    const engine = this.simulation.currentEngine;
    const corpusChanged = engine instanceof Trainer && key === 'corpus';
    const topologyChanged = engine instanceof Trainer && (key === 'corpus' || key === 'hiddenLayers');
    const structuralReset = (engine.step === 0 && prevStep > 0) || topologyChanged;
    const modifierChange =
      engine instanceof Trainer &&
      (key === 'optimizer' || key === 'activation' || key === 'lrPolicy');
    if (topologyChanged) {
      this.setInspectionTarget(null);
      if (corpusChanged && this.linkBaseline) {
        this.shadowBaseline = new ShadowBaselineComparator({
          seed: this.baseSeed,
          learningRate: engine.learningRate,
          corpusId: engine.corpusId,
        });
      }
      this.latestShadowComparison = null;
      this.clearPipelineSidecars();
      const nextScene = this.activeEntry.createScene(engine);
      this.activeScene = nextScene;
      this.scene.mountScene(nextScene);
    }
    if (topologyChanged || modifierChange) {
      this.syncPipelineSidecars(engine);
    }
    if (structuralReset) {
      this.clearLossHistory();
      this.seriesHistories.clear();
      this.enabledSeries.clear();
      this.pinnedBaseline = null;
      this.selectedCkptA = null;
      this.selectedCkptB = null;
      this.convergedHoldSec = 0;
      this.scene.clearTransient();
      this.persistence.notifyReset();
    }
    this.syncHyperparamForm();
    if (!this.simulation.isRunning || structuralReset || modifierChange) {
      const snap = engine.snapshot();
      this.handleSnapshot(snap);
      this.scene.update(0.25);
      this.scene.render();
    }
  }

  /**
   * Cores other than the Char-MLP cannot re-initialize in place: a structural
   * stage swap (e.g. the corpus) is stored on the engine and applied by
   * rebuilding it, which restarts the run.
   */
  private rebuildForStructuralSwap(key: string): boolean {
    const slot = stageSlotForParamKey(key);
    if (!slot || slot.hotSwappable || this.simulation.currentEngine instanceof Trainer) return false;
    if (!this.activeEntry.descriptor.hyperparameters.some((h) => h.key === key && h.kind === 'select')) {
      return false;
    }
    const wasRunning = this.simulation.isRunning;
    this.setInspectionTarget(null);
    this.reset();
    if (wasRunning) this.simulation.play();
    this.syncHyperparamForm();
    return true;
  }

  private applyRunConfig(config: Readonly<Record<string, unknown>>): void {
    const engine = this.simulation?.currentEngine;
    if (!engine) return;
    const specs =
      engine instanceof BaselineOptimizerBridge
        ? engine.topology().hyperparameters
        : this.activeEntry.descriptor.hyperparameters;
    // Apply `corpus` and `hiddenLayers` first so vocabulary & layer count match before restoring weights.
    const orderedSpecs = [...specs].sort((a, b) =>
      a.key === 'corpus' ? -2 : b.key === 'corpus' ? 2 : a.key === 'hiddenLayers' ? -1 : b.key === 'hiddenLayers' ? 1 : 0,
    );
    let topologyChanged = false;
    // Cores other than the Char-MLP apply a structural slot (e.g. CORPUS) only when the engine is rebuilt.
    let needsRebuild = false;
    for (const spec of orderedSpecs) {
      const raw = config[spec.key];
      if (raw === undefined) continue;
      if (spec.kind === 'number' && typeof raw === 'number' && Number.isFinite(raw)) {
        if (raw >= spec.min && raw <= spec.max) {
          this.simulation.setHyperparameter(spec.key, raw);
        }
      } else if (spec.kind === 'select') {
        const strVal = typeof raw === 'number' ? String(raw) : raw;
        if (typeof strVal !== 'string' || !spec.options.some((opt) => opt.value === strVal)) continue;
        if (spec.key === 'probe') {
          this.activeProbeId = strVal;
          continue;
        }
        const prevCorpus = engine instanceof Trainer ? engine.corpusId : null;
        const prevHidden = engine instanceof Trainer ? engine.hiddenLayers : null;
        const slot = stageSlotForParamKey(spec.key);
        if (
          !(engine instanceof Trainer) &&
          slot &&
          !slot.hotSwappable &&
          engine.getHyperparameters()[spec.key] !== strVal
        ) {
          needsRebuild = true;
        }
        this.simulation.setHyperparameter(spec.key, strVal);
        if (
          engine instanceof Trainer &&
          ((spec.key === 'corpus' && engine.corpusId !== prevCorpus) ||
            (spec.key === 'hiddenLayers' && engine.hiddenLayers !== prevHidden))
        ) {
          topologyChanged = true;
        }
      } else if (spec.kind === 'boolean' && typeof raw === 'boolean') {
        this.simulation.setHyperparameter(spec.key, raw);
      }
    }
    if (topologyChanged && engine instanceof Trainer) {
      this.setInspectionTarget(null);
      this.clearPipelineSidecars();
      const nextScene = this.activeEntry.createScene(engine);
      this.activeScene = nextScene;
      this.scene.mountScene(nextScene);
    }
    if (needsRebuild) {
      // Rebuilds the engine from its hyperparameters; onEngineChanged remounts the scene and form.
      this.simulation.reset();
      return;
    }
    this.syncPipelineSidecars(engine);
    this.syncHyperparamForm(engine);
  }

  private syncHyperparamForm(
    engine: AlgorithmEngine<unknown, unknown> | null = this.activeEngine ?? this.simulation?.currentEngine ?? null,
  ): void {
    if (!engine) return;
    const allSpecs =
      engine instanceof BaselineOptimizerBridge
        ? engine.topology().hyperparameters
        : this.activeEntry.descriptor.hyperparameters;
    const onStage = isPipelineCore(this.activeEntry.descriptor.id);
    // Swappable components live in the stage configurator; the form keeps the tuning knobs.
    const specs = onStage ? allSpecs.filter((s) => !STAGE_PARAM_KEYS.has(s.key)) : allSpecs;
    const hasActiveSavedRun = this.persistence?.getStateSummary().activeRunId !== null;
    const lockedKeys = hasActiveSavedRun
      ? new Set(allSpecs.filter((s) => !LIVE_TUNABLE_HYPERPARAMS.has(s.key)).map((s) => s.key))
      : undefined;
    const baseValues = engine.getHyperparameters();
    const values =
      engine instanceof Trainer ? { ...baseValues, probe: this.activeProbeId } : baseValues;
    const lockedFormKeys = lockedKeys
      ? new Set(specs.filter((s) => lockedKeys.has(s.key)).map((s) => s.key))
      : undefined;
    this.hyperparams.render({
      specs,
      values,
      lockedKeys: lockedFormKeys,
      lockNote: lockedFormKeys && lockedFormKeys.size > 0 ? 'LOCKED · RESET FOR NEW RUN' : undefined,
    });
    this.syncStage(values, lockedKeys);
  }

  /** Renders the stage configurator from the active core's slots and mounted fixtures. */
  private syncStage(
    values: Readonly<Record<string, HyperparameterValue>>,
    lockedKeys?: ReadonlySet<string>,
  ): void {
    const active = this.activeEntry.descriptor;
    const onStage = isPipelineCore(active.id);
    const descriptors = this.registry.listDescriptors();
    const cores = descriptors.filter((d) => PIPELINE_CORE_IDS.has(d.id));
    const core = onStage ? active : this.registry.getOrDefault(this.lastPipelineCoreId).descriptor;
    const progress = this.gameStore.progress;
    const slots = describeStage(core, onStage ? values : core.defaultHyperparams, cores).map((slot) => ({
      ...slot,
      options: slot.options.map((o) => ({
        ...o,
        locked: !isComponentAvailable(progress, slot.id, o.value, slot.baselineValue),
      })),
    }));

    const lockedSlots = new Set<StageSlotId>();
    const focusable = new Set<StageSlotId>();
    const pipeline = this.activeScene instanceof CompositePipelineScene ? this.activeScene : null;
    // Orders are calibrated on the baseline corpus, so it stays put while one is running.
    if (this.activeMission?.phase === 'active') lockedSlots.add('corpus');
    for (const slot of slots) {
      if (slot.paramKey !== null && lockedKeys?.has(slot.paramKey)) lockedSlots.add(slot.id);
      if (!slot.supported || !onStage) continue;
      if (slot.id === 'model') focusable.add(slot.id);
      else if (slot.id === 'optimizer' && pipeline?.getSlotFixture('optimizer')) focusable.add(slot.id);
      else if (slot.id === 'lrPolicy' && pipeline?.getSlotFixture('policy')) focusable.add(slot.id);
      else if (slot.id === 'probe' && (pipeline?.getSlotFixture('probe') || pipeline?.getNetworkView())) {
        focusable.add(slot.id);
      } else if ((slot.id === 'corpus' || slot.id === 'activation') && pipeline) focusable.add(slot.id);
    }

    this.stage.render({
      slots,
      sandbox: descriptors.filter((d) => !PIPELINE_CORE_IDS.has(d.id)),
      activeId: active.id,
      activeIsPipeline: onStage,
      description: active.description,
      lockedSlots,
      focusableSlots: focusable,
    });
  }

  /** Swaps the component mounted in a stage slot and marks the swap on the metric trace. */
  private handleStageSwap(slotId: StageSlotId, value: string): void {
    const baseline =
      slotId === 'model'
        ? CAMPAIGN_CORE_ID
        : String(this.activeEntry.descriptor.defaultHyperparams[slotId] ?? '');
    if (!isComponentAvailable(this.gameStore.progress, slotId, value, baseline)) {
      this.syncHyperparamForm();
      return;
    }
    if (slotId === 'corpus' && this.activeMission?.phase === 'active') {
      this.syncHyperparamForm();
      return;
    }
    if (slotId === 'model') {
      if (value !== this.activeEntry.descriptor.id && this.registry.has(value)) {
        this.selectAlgorithm(value);
      }
      return;
    }
    const slot = STAGE_SLOTS.find((s) => s.id === slotId);
    if (!slot || slot.paramKey === null) return;
    const key = slot.paramKey;
    const spec = this.activeEntry.descriptor.hyperparameters.find((h) => h.key === key);
    if (!spec || spec.kind !== 'select') return;
    const option = spec.options.find((o) => o.value === value);
    if (!option) return;

    const engine = this.simulation.currentEngine;
    const readValue = (): unknown =>
      key === 'probe' ? this.activeProbeId : this.simulation.currentEngine.getHyperparameters()[key];
    const before = readValue();
    const stepBefore = engine.step;
    const lossBefore = trailingMean(this.lossHistory);
    // Fork the ghost before the swap so it keeps the outgoing component and its optimizer state.
    const previousOption = spec.options.find((o) => o.value === String(before));
    const pendingDuel =
      engine instanceof Trainer && slot.hotSwappable && key !== 'probe' && String(before) !== value
        ? new SwapDuel(engine, { horizon: DUEL_HORIZON_STEPS })
        : null;
    this.handleHyperparamChange(key, value);

    // Probes only observe; structural swaps restart the run. Neither leaves a marker.
    const applied = String(readValue()) === value && String(before) !== value;
    const keptRun = this.simulation.currentEngine === engine && engine.step === stepBefore;
    if (applied && keptRun && slot.hotSwappable && key !== 'probe') {
      this.stageMarkers.push({
        label: formatStageSwap(slot, option.label),
        step: stepBefore,
        sampleIndex: this.lossSampleTotal,
        lossBefore,
      });
      if (pendingDuel && engine instanceof Trainer) {
        pendingDuel.begin(
          engine,
          formatStageSwap(slot, option.label),
          formatStageSwap(slot, previousOption?.label ?? String(before)),
        );
        this.duel = pendingDuel;
        this.duelStartSample = this.lossSampleTotal;
        this.duelSlotId = slotId;
      }
      this.renderMetricTrace();
      this.renderGame();
    }
  }

  /** Advances the duel and the active work order with the latest training telemetry. */
  private tickGame(engine: AlgorithmEngine<unknown, unknown>, snapshot: unknown): void {
    if (!(engine instanceof Trainer)) return;
    const verdict = this.duel?.advance(engine) ?? null;
    if (verdict !== null && this.duel) {
      const { margin, challenger, defender } = this.duel.status();
      const before = this.gameStore.progress.xp;
      this.gameStore.update(recordDuel(this.gameStore.progress, verdict, margin, { challenger, defender }));
      const xp = this.gameStore.progress.xp - before;
      const headline =
        verdict === 'won'
          ? `DUEL WON // ${challenger} BEAT ${defender} BY ${margin.toFixed(3)}`
          : verdict === 'lost'
            ? `DUEL LOST // ${defender} HELD ON BY ${Math.abs(margin).toFixed(3)}`
            : `DUEL DRAWN // ${challenger} VS ${defender}`;
      this.showToast(`${headline} \u00B7 +${xp} XP`, verdict);
      const mission = missionById(this.activeMission?.missionId);
      if (mission && this.activeMission) {
        this.settleMission(observeDuel(mission, this.activeMission, { verdict, margin, slotId: this.duelSlotId ?? undefined }));
      }
    }

    const mission = missionById(this.activeMission?.missionId);
    if (mission && this.activeMission?.phase === 'active') {
      const snap = snapshot as TrainingSnapshot;
      this.settleMission(
        observeTraining(mission, this.activeMission, {
          step: snap.step,
          loss: snap.smoothedLoss,
          components: engine.getHyperparameters(),
        }),
      );
    }
  }

  /** Stores the order's new state and pays out when it has just been completed. */
  private settleMission(next: MissionRunState): void {
    const previous = this.activeMission;
    this.activeMission = next;
    if (!previous || previous.phase !== 'active' || next.phase === 'active') return;
    const mission = missionById(next.missionId);
    if (!mission) return;
    if (next.phase === 'failed') {
      this.showToast(`ORDER ${mission.code} FAILED // OUT OF STEPS`, 'lost');
    } else {
      const reward = recordMission(this.gameStore.progress, mission, next.stars, next.step);
      this.gameStore.update(reward.progress);
      const unlock = reward.firstClear && mission.unlockLabel ? ` \u00B7 UNLOCKED ${mission.unlockLabel}` : '';
      this.showToast(
        `ORDER ${mission.code} COMPLETE ${starString(next.stars)} \u00B7 +${reward.xpGained} XP${unlock}`,
        'won',
      );
    }
    this.syncHyperparamForm();
  }

  private renderGame(): void {
    const progress = this.gameStore.progress;
    const completed = completedMissionIds(progress);
    this.game.render({
      mode: progress.mode,
      xp: progress.xp,
      rank: rankFor(progress.xp),
      duels: progress.duels,
      duel: this.duel?.started ? this.duel.status() : null,
      missions: MISSIONS.map((mission) => ({
        mission,
        stars: progress.missions[mission.id]?.stars ?? 0,
        bestSteps: progress.missions[mission.id]?.bestSteps,
        available: isMissionAvailable(mission.id, completed),
      })),
      activeMission: this.activeMission,
      matchups: rankedMatchups(progress),
    });
  }

  private setGameMode(mode: GameMode): void {
    if (mode !== this.gameStore.progress.mode) {
      this.gameStore.update({ ...this.gameStore.progress, mode });
    }
    if (mode === 'free') this.activeMission = null;
    this.enforceInventory();
    this.syncHyperparamForm();
    this.renderGame();
  }

  /** Starts (or retries) a work order on a fresh baseline-corpus run. */
  private startMissionRun(missionId: string): void {
    const mission = missionById(missionId);
    const progress = this.gameStore.progress;
    if (!mission || !isMissionAvailable(mission.id, completedMissionIds(progress))) return;
    if (progress.mode !== 'campaign') this.gameStore.update({ ...progress, mode: 'campaign' });
    this.activeMission = null;
    if (this.activeEntry.descriptor.id !== CAMPAIGN_CORE_ID) this.selectAlgorithm(CAMPAIGN_CORE_ID);
    this.reset();
    this.handleHyperparamChange('corpus', DEFAULT_TRAINER_CONFIG.corpusId);
    this.enforceInventory();
    this.activeMission = startMission(mission);
    // Orders are measured in steps; leave slow-motion stepping so they play at a usable pace.
    if (this.simulation.stepIntervalSec > 0) this.simulation.setSpeed(1, 0);
    this.syncHyperparamForm();
    this.renderGame();
    this.setRunning(true);
  }

  /** In the campaign, dismounts any component that has not been earned yet. */
  private enforceInventory(): void {
    const progress = this.gameStore.progress;
    if (progress.mode !== 'campaign') return;
    const activeId = this.activeEntry.descriptor.id;
    if (isPipelineCore(activeId) && !isComponentAvailable(progress, 'model', activeId, CAMPAIGN_CORE_ID)) {
      this.selectAlgorithm(CAMPAIGN_CORE_ID);
    }
    const desc = this.activeEntry.descriptor;
    if (!isPipelineCore(desc.id)) return;
    const values: Record<string, HyperparameterValue> = {
      ...this.simulation.currentEngine.getHyperparameters(),
      probe: this.activeProbeId,
    };
    for (const slot of STAGE_SLOTS) {
      if (slot.paramKey === null) continue;
      const spec = desc.hyperparameters.find((h) => h.key === slot.paramKey);
      if (!spec || spec.kind !== 'select') continue;
      const current = String(values[slot.paramKey] ?? spec.defaultValue);
      if (isComponentAvailable(progress, slot.id, current, spec.defaultValue)) continue;
      if (!slot.hotSwappable) this.reset();
      this.handleHyperparamChange(slot.paramKey, spec.defaultValue);
    }
  }

  /** Builds a link that reopens the app with the current stage components mounted. */
  getStageLink(): string {
    const desc = this.activeEntry.descriptor;
    const values: Record<string, HyperparameterValue> = {
      ...this.simulation.currentEngine.getHyperparameters(),
      probe: this.activeProbeId,
    };
    const cores = this.registry.listDescriptors().filter((d) => PIPELINE_CORE_IDS.has(d.id));
    const swapped = describeStage(desc, values, cores)
      .filter((slot) => slot.paramKey !== null && slot.supported && slot.swapped)
      .map((slot) => `${slot.paramKey}:${slot.value}`);
    const params = new URLSearchParams();
    if (desc.id !== DEFAULT_PIPELINE_CORE_ID) params.set('algo', desc.id);
    if (swapped.length > 0) params.set('stage', swapped.join(','));
    const query = params.toString();
    return `${window.location.origin}${window.location.pathname}${query ? `?${query}` : ''}`;
  }

  private copyStageLink(): void {
    const link = this.getStageLink();
    const done = (ok: boolean): void =>
      this.showToast(ok ? 'STAGE LINK COPIED TO CLIPBOARD' : `STAGE LINK // ${link}`, 'draw');
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(link).then(
        () => done(true),
        () => done(false),
      );
    } else {
      done(false);
    }
  }

  private showToast(text: string, kind: 'won' | 'lost' | 'draw'): void {
    this.toastEl.textContent = text;
    this.toastEl.className = `game-toast is-${kind}`;
    this.toastEl.hidden = false;
    this.toastUntil = performance.now() + TOAST_DURATION_MS;
  }

  /** Frames the 3D fixture belonging to a stage slot. */
  private focusStageSlot(slotId: StageSlotId): void {
    const pipeline = this.activeScene instanceof CompositePipelineScene ? this.activeScene : null;
    if (!pipeline) {
      this.setView('iso');
      return;
    }
    const span = (id: 'corpus' | 'core' | 'probe' | 'optimizer' | 'policy') => pipeline.getSlotSpanX(id);
    const core = span('core');
    let target: { readonly minX: number; readonly maxX: number } | null = null;
    let maxZoom = 1.15;
    if (slotId === 'probe') {
      target = span('probe');
      if (!target) {
        this.setView('embed');
        return;
      }
    } else if (slotId === 'optimizer') target = span('optimizer');
    else if (slotId === 'lrPolicy') target = span('policy');
    else if (slotId === 'corpus' && span('corpus')) {
      target = span('corpus');
      maxZoom = 1.5;
    } else if (slotId === 'corpus' && core) target = { minX: core.minX, maxX: core.minX + 9 };
    else if (slotId === 'activation' && core) {
      target = { minX: core.minX + (core.maxX - core.minX) * 0.45, maxX: core.maxX };
    } else {
      target = core;
      maxZoom = 1;
    }
    if (!target) return;
    this.scene.frameSpanX(target.minX, target.maxX, maxZoom, this.freeViewportFraction());
    this.scene.update(5);
    this.scene.render();
  }

  private clearLossHistory(): void {
    this.duel = null;
    this.lossHistory.length = 0;
    this.stageMarkers.length = 0;
    this.lossSampleTotal = 0;
    this.setSwapReadout(null);
  }

  /** Draws the metric trace with swap markers and the before/after readout of the last swap. */
  private renderMetricTrace(): void {
    const offset = this.lossSampleTotal - this.lossHistory.length;
    while (this.stageMarkers.length > 0 && this.stageMarkers[0].sampleIndex < offset) {
      this.stageMarkers.shift();
    }
    this.sparkline.draw(
      this.lossHistory,
      undefined,
      this.stageMarkers.map((m) => ({ index: m.sampleIndex - offset, label: m.label })),
      this.duel?.started
        ? { startIndex: this.duelStartSample - offset, values: this.duel.ghostTrace }
        : undefined,
    );
    const last = this.stageMarkers[this.stageMarkers.length - 1];
    if (!last) {
      this.setSwapReadout(null);
      return;
    }
    const since = this.lossHistory.slice(Math.max(0, last.sampleIndex - offset));
    const now = trailingMean(since);
    const delta = now - last.lossBefore;
    const deltaText = Number.isFinite(delta)
      ? `${delta >= 0 ? '+' : '\u2212'}${Math.abs(delta).toFixed(3)}`
      : '--';
    this.setSwapReadout(`SWAP ${last.label} @${last.step} \u00B7 \u0394 ${deltaText}`);
  }

  private setSwapReadout(text: string | null): void {
    const el = this.fieldEls.get('swapReadout');
    if (!el) return;
    el.hidden = text === null;
    if (text !== null && el.textContent !== text) el.textContent = text;
  }

  private clearPipelineSidecars(): void {
    this.fixtureScheduler.clear();
    this.sidecarOptimizerBridge = null;
    this.sidecarProbeEngine = null;
    this.sidecarProbeEntry = null;
    this.mountedProbeId = 'none';
    this.sidecarOptimizerKey = '';
    this.sidecarSignature = '';
  }

  private syncPipelineSidecars(engine: AlgorithmEngine<unknown, unknown>): void {
    if (!(engine instanceof Trainer) || !(this.activeScene instanceof CompositePipelineScene)) {
      this.clearPipelineSidecars();
      return;
    }
    const pipeline = this.activeScene;

    // 1. Optimizer slot: hidden on default SGD, lazily mounted on Momentum / RMSProp / Adam.
    // The race shares the stage's corpus and hidden unit, so it is rebuilt when either is swapped.
    if (engine.optimizer === 'sgd') {
      pipeline.mountSlot('optimizer', null);
      this.sidecarOptimizerBridge = null;
      this.sidecarOptimizerKey = '';
      this.fixtureScheduler.unregister('optimizer');
    } else {
      const optEntry = this.registry.get('gradient-optimizers');
      const optimizerKey = `${engine.corpusId}|${engine.activation}`;
      if (!this.sidecarOptimizerBridge || this.sidecarOptimizerKey !== optimizerKey) {
        this.sidecarOptimizerBridge = new BaselineOptimizerBridge({
          seed: this.baseSeed,
          learningRate: engine.learningRate,
          stage: { corpusId: engine.corpusId, activation: engine.activation },
        });
        this.sidecarOptimizerKey = optimizerKey;
        const mounted = pipeline.getSlotFixture('optimizer');
        if (mounted instanceof LossSurfaceView) {
          optEntry.applySnapshot(mounted, this.sidecarOptimizerBridge.snapshot());
        }
      }
      if (!pipeline.getSlotFixture('optimizer')) {
        const optView = new LossSurfaceView();
        pipeline.mountSlot('optimizer', optView, 0.52);
        optEntry.applySnapshot(optView, this.sidecarOptimizerBridge.snapshot());
      }
      this.fixtureScheduler.register({
        id: 'optimizer',
        minStepInterval: 1,
        run: () => {
          const bridge = this.sidecarOptimizerBridge;
          const view = pipeline.getSlotFixture('optimizer');
          if (!bridge || !(view instanceof LossSurfaceView)) return;
          bridge.trainStep();
          optEntry.applySnapshot(view, bridge.snapshot());
        },
      });
    }

    // 2. LR Policy slot: lazily mounted when Bandit UCB1 is selected
    if (engine.lrPolicy === 'bandit') {
      if (!pipeline.getSlotFixture('policy')) {
        const gauge = new BanditGaugeView();
        pipeline.mountSlot('policy', gauge, 0.9);
        gauge.apply(engine.getBanditTelemetry());
      }
      this.fixtureScheduler.register({
        id: 'policy',
        minStepInterval: 1,
        run: () => {
          const view = pipeline.getSlotFixture('policy');
          if (view instanceof BanditGaugeView) {
            const live = this.simulation?.currentEngine;
            view.apply((live instanceof Trainer ? live : engine).getBanditTelemetry());
          }
        },
      });
    } else {
      pipeline.mountSlot('policy', null);
      this.fixtureScheduler.unregister('policy');
    }

    // 3. Embedding Probe slot: lazily mounted, fed by the embedding table of the trainer on stage
    const feed = new LiveEmbeddingFeed(() => {
      const live = this.simulation?.currentEngine;
      return live instanceof Trainer ? live : engine;
    });
    if (this.activeProbeId !== 'none' && this.registry.has(this.activeProbeId)) {
      if (this.mountedProbeId !== this.activeProbeId || !pipeline.getSlotFixture('probe')) {
        const entry = this.registry.get(this.activeProbeId);
        const probeEngine = entry.createEngine(this.baseSeed);
        if (isBaselinePointCloudConsumer(probeEngine)) feed.push(probeEngine);
        const probeScene = entry.createScene(probeEngine);
        entry.applySnapshot(probeScene, probeEngine.snapshot());
        pipeline.mountSlot('probe', probeScene, 0.55);
        this.sidecarProbeEngine = probeEngine;
        this.sidecarProbeEntry = entry;
        this.mountedProbeId = this.activeProbeId;
      }
      this.fixtureScheduler.register({
        id: 'probe',
        minStepInterval: 1,
        run: () => {
          const pEngine = this.sidecarProbeEngine;
          const pEntry = this.sidecarProbeEntry;
          const view = pipeline.getSlotFixture('probe');
          if (!pEngine || !pEntry || !view) return;
          if (isBaselinePointCloudConsumer(pEngine)) feed.push(pEngine);
          pEngine.trainStep();
          pEntry.applySnapshot(view, pEngine.snapshot());
        },
      });
    } else {
      pipeline.mountSlot('probe', null);
      this.sidecarProbeEngine = null;
      this.sidecarProbeEntry = null;
      this.mountedProbeId = 'none';
      this.fixtureScheduler.unregister('probe');
    }

    this.scene.syncDynamicBounds();

    // Reframe when the set of mounted fixtures changes so a new one never lands off-screen.
    const signature = pipeline
      .getMountedSlotIds()
      .filter((id) => id !== 'core' && id !== 'output')
      .join('|');
    if (signature !== this.sidecarSignature) {
      this.sidecarSignature = signature;
      if (signature === '' && !this.hasCorpusFixture()) this.scene.setView(this.activeView);
      else if (this.activeView === 'embed') this.setView('embed');
      else this.scene.frameSpanX(undefined, undefined, 1, this.freeViewportFraction());
    }
  }

  private handleSnapshot(snapshot: unknown): void {
    const engine = this.activeEngine ?? this.simulation.currentEngine;
    this.latestSnapshot = snapshot;
    const summary = this.activeEntry.summarize(snapshot, engine);
    this.latestSummary = summary;

    const shadowComp =
      this.linkBaseline && this.shadowBaseline && engine instanceof Trainer
        ? this.shadowBaseline.getComparison(engine, snapshot as TrainingSnapshot)
        : null;
    this.latestShadowComparison = shadowComp;

    const activeSeries = shadowComp?.series ?? summary.series;
    if (activeSeries) {
      for (const s of activeSeries) {
        if (!this.seriesHistories.has(s.id)) {
          this.seriesHistories.set(s.id, []);
          this.enabledSeries.add(s.id);
        }
        const arr = this.seriesHistories.get(s.id)!;
        if (Number.isFinite(s.value)) {
          arr.push(s.value);
          if (arr.length > 300) arr.splice(0, arr.length - 300);
        }
      }
    }

    this.applySceneWithComparison(snapshot);
    this.fixtureScheduler.tick(summary.step);
    this.tickGame(engine, snapshot);

    if (Number.isFinite(summary.loss)) {
      this.lossHistory.push(summary.loss);
      this.lossSampleTotal++;
      if (this.lossHistory.length > HISTORY_LIMIT) {
        this.lossHistory.splice(0, this.lossHistory.length - HISTORY_LIMIT);
      }
    }

    this.measureRate(
      summary.step,
      this.simulation?.isRunning ?? false,
      this.simulation?.stepIntervalSec ?? 0,
    );
    this.setField('step', summary.step.toString().padStart(6, '0'));
    this.setField('primaryLabel', summary.primaryLabel);
    this.setField('primaryVal', summary.primaryValue);
    this.setField('secondaryLabel', summary.secondaryLabel ?? 'WAVE');
    this.setField('secondaryVal', summary.secondaryValue ?? `W${this.activeEntry.descriptor.wave}`);
    this.renderMetricTrace();

    if (summary.prediction) {
      this.softmaxPanelEl.hidden = false;
      this.setField('context', `"${visible(summary.prediction.context)}"`);
      this.setField('target', `"${visible(summary.prediction.target)}"`);
      this.setField('targetP', summary.prediction.targetProbability.toFixed(3));
      this.renderTopK(summary.prediction.topK, summary.prediction.target);
    } else {
      this.softmaxPanelEl.hidden = true;
    }

    const telemetryState: TelemetryState =
      engine instanceof Trainer
        ? {
            topology: engine.topology(),
            latest: snapshot as TrainingSnapshot,
            status: {
              running: this.simulation?.isRunning ?? false,
              learningRate: (snapshot as TrainingSnapshot).learningRate,
              stepsPerTick: this.simulation?.stepsPerTick ?? 1,
              stepIntervalSec: this.simulation?.stepIntervalSec ?? 0,
            },
            lossHistory: this.lossHistory,
          }
        : {
            topology: null,
            latest: null,
            status: {
              running: false,
              learningRate: 0,
              stepsPerTick: 1,
              stepIntervalSec: 0,
            },
            lossHistory: this.lossHistory,
          };
    if (engine instanceof Trainer) {
      const topo = engine.topology();
      const hiddenLabel = topo.layers.find((l) => l.kind === 'hidden')?.label ?? 'TANH 24';
      if (this.hiddenInspectBtn.textContent !== hiddenLabel) {
        this.hiddenInspectBtn.textContent = hiddenLabel;
      }
      const outputLabel = topo.layers.find((l) => l.kind === 'output')?.label ?? 'SOFTMAX';
      if (this.outputInspectBtn.textContent !== outputLabel) {
        this.outputInspectBtn.textContent = outputLabel;
      }
    }
    this.inspector.render(telemetryState);
    this.tanhInspector.render(telemetryState);
    this.softmaxInspector.render(telemetryState);

    this.renderComparison();
    this.updateBaselineLinkBanner(engine);
    this.updateStateBadge(this.simulation?.isRunning ?? false);
    this.renderGame();
    this.persistence.onLiveSnapshot({ step: summary.step });
  }

  private applySceneWithComparison(snapshot: unknown): void {
    if (!this.activeScene) return;
    this.activeEntry.applySnapshot(this.activeScene, snapshot, {
      enabledSeriesIds:
        this.seriesHistories.size > 1 ? this.enabledSeries : undefined,
      baselineSnapshot: this.pinnedBaseline?.snapshot,
    });
  }

  private toggleSeries(seriesId: string): void {
    if (this.enabledSeries.has(seriesId)) {
      if (this.enabledSeries.size > 1) this.enabledSeries.delete(seriesId);
    } else {
      this.enabledSeries.add(seriesId);
    }
    if (this.latestSnapshot) {
      this.applySceneWithComparison(this.latestSnapshot);
      this.scene.render();
    }
    this.renderComparison();
  }

  private pinBaseline(): void {
    if (!this.latestSummary) return;
    this.pinnedBaseline = {
      endpoint: {
        label: `STEP ${this.latestSummary.step}`,
        step: this.latestSummary.step,
        loss: this.latestSummary.loss,
        weights: cloneWeights(this.simulation.getWeights()),
      },
      snapshot: this.latestSnapshot,
    };
    this.selectedCkptA = null;
    if (this.latestSnapshot) {
      this.applySceneWithComparison(this.latestSnapshot);
      this.scene.render();
    }
    this.renderComparison();
  }

  private clearBaseline(): void {
    this.pinnedBaseline = null;
    this.selectedCkptA = null;
    this.selectedCkptB = null;
    if (this.latestSnapshot) {
      this.applySceneWithComparison(this.latestSnapshot);
      this.scene.render();
    }
    this.renderComparison();
  }

  private renderComparison(): void {
    const rawSeries = this.latestShadowComparison?.series ?? this.latestSummary?.series ?? [];
    const series: ComparisonSeriesEntry[] = rawSeries.map((s) => ({
      id: s.id,
      label: s.label,
      colorKey: s.colorKey,
      value: s.value,
      extra: s.extra,
      history: this.seriesHistories.get(s.id) ?? [],
      enabled: this.enabledSeries.has(s.id),
    }));

    const ckptSummaries = this.persistence?.getCheckpointSummaries() ?? [];
    const ckptA =
      this.selectedCkptA !== null ? this.persistence?.getHydratedCheckpoint(this.selectedCkptA) ?? null : null;
    const ckptB =
      this.selectedCkptB !== null ? this.persistence?.getHydratedCheckpoint(this.selectedCkptB) ?? null : null;

    const baseline: ComparisonEndpoint | null = ckptA
      ? { label: `CKPT ${ckptA.step}`, step: ckptA.step, loss: ckptA.loss, weights: ckptA.weights }
      : this.pinnedBaseline?.endpoint ?? this.latestShadowComparison?.baselineEndpoint ?? null;

    const activeEngine = this.activeEngine ?? this.simulation?.currentEngine;
    const current: ComparisonEndpoint | null = ckptB
      ? { label: `CKPT ${ckptB.step}`, step: ckptB.step, loss: ckptB.loss, weights: ckptB.weights }
      : this.latestSummary && activeEngine
        ? {
            label: 'LIVE',
            step: this.latestSummary.step,
            loss: this.latestSummary.loss,
            weights: cloneWeights(activeEngine.getWeights()),
          }
        : null;

    this.comparison.render({
      visible:
        this.compareMode ||
        series.length > 1 ||
        baseline !== null ||
        (this.linkBaseline && this.activeEntry.descriptor.id === 'char-mlp'),
      compareMode: this.compareMode,
      series,
      baseline,
      current,
      checkpoints: ckptSummaries.map((c, index) => ({ index, step: c.step, loss: c.loss })),
      selectedCheckpointA: this.selectedCkptA,
      selectedCheckpointB: this.selectedCkptB,
    });
  }

  private async bootstrapCloudStorage(): Promise<RuntimeStorage> {
    const health = await probeStorageHealth();
    if (!health?.ok) {
      return createMemoryRuntimeStorage();
    }
    const backendLabel = health.backend ? health.backend.toUpperCase() : 'SQLITE';
    if (!health.authRequired) {
      return createApiRuntimeStorage(new StorageApiClient('/api'), '/api', {
        backendLabel,
        authRequired: false,
      });
    }

    const identity = new NetlifyIdentityClient();
    this.identityClient = identity;
    const makeStorageForUser = (user: IdentityUserInfo | null): RuntimeStorage =>
      user
        ? createApiRuntimeStorage(
            new StorageApiClient({
              baseUrl: '/api',
              getAuthToken: () => identity.getAccessToken(),
            }),
            '/api',
            { backendLabel, authRequired: true },
          )
        : createMemoryRuntimeStorage(undefined, { backendLabel: 'LOCAL', authRequired: true });

    const initialUser = await identity.init();
    if (this.disposed) {
      identity.dispose();
      return createMemoryRuntimeStorage();
    }

    this.unsubscribeIdentity = identity.onAuthChange((user) => {
      if (this.disposed) return;
      const nextStorage = makeStorageForUser(user);
      void this.persistence.resetForAccountSwitch(
        nextStorage,
        user ? 'signed-in' : 'signed-out',
        user?.displayName,
      );
    });

    this.persistence.setAuthState(
      initialUser ? 'signed-in' : 'signed-out',
      initialUser?.displayName,
    );
    return makeStorageForUser(initialUser);
  }

  private updateBaselineLinkBanner(engine: AlgorithmEngine<unknown, unknown>): void {
    const id = this.activeEntry.descriptor.id;
    if (!this.linkBaseline || !BASELINE_LINKABLE_ALGORITHMS.has(id)) {
      this.baselineLinkBarEl.hidden = true;
      return;
    }
    this.baselineLinkBarEl.hidden = false;
    if (id === 'char-mlp' && engine instanceof Trainer) {
      const policy =
        engine.lrPolicy === 'bandit'
          ? `UCB1(${engine.activeBanditMultiplier}×)`
          : engine.lrPolicy === 'fixed'
            ? 'FIXED'
            : `${engine.lrPolicy.toUpperCase()}(${engine.lrMultiplier.toFixed(2)}×)`;
      this.baselineLinkBarEl.textContent = `LINKED // ${engine.optimizer.toUpperCase()} · ${engine.activation.toUpperCase()} · ${policy}`;
    } else if (id === 'gradient-optimizers') {
      this.baselineLinkBarEl.textContent = 'LINKED // CHAR-MLP 2D LOSS SLICE';
    } else if (this.probeBridge) {
      const st = this.probeBridge.getStatus();
      this.baselineLinkBarEl.textContent = `LINKED // CHAR-MLP STEP ${st.step} · PPL ${st.ppl.toFixed(1)}`;
    } else {
      this.baselineLinkBarEl.textContent = 'LINKED // CHAR-MLP';
    }
  }

  private handleStatus(running: boolean, stepsPerTick: number, stepIntervalSec: number): void {
    this.scene.setStepInterval(stepIntervalSec);
    this.playBtn.textContent = running ? 'HALT' : 'RUN';
    this.playBtn.classList.toggle('active', running);
    this.updateStateBadge(running);
    if (document.activeElement !== this.speedInput) {
      this.speedInput.value = String(findSpeedStopIndex(stepsPerTick, stepIntervalSec));
    }
    this.speedOutEl.textContent = formatSpeedLabel(stepsPerTick, stepIntervalSec);
    if (!running) {
      this.stepsPerSecond = 0;
      this.rateSample = null;
      this.setField('sps', '0');
    } else if (stepIntervalSec > 0) {
      const targetSps = 1 / stepIntervalSec;
      this.stepsPerSecond = targetSps;
      this.setField('sps', targetSps < 10 ? targetSps.toFixed(2) : targetSps.toFixed(0));
    }
  }

  private buildRunMetadata() {
    const engine = this.simulation.currentEngine;
    const desc = this.activeEntry.descriptor;
    const vocabSize = engine instanceof Trainer ? engine.vocab.size : 0;
    let config: Record<string, unknown>;
    if (engine instanceof Trainer) {
      // Omit raw corpus text from engine.config so only the compact corpus ID from getHyperparameters() is stored.
      const { corpus: _rawCorpusText, ...trainerConfig } = engine.config;
      config = {
        ...trainerConfig,
        ...this.simulation.getHyperparameters(),
        probe: this.activeProbeId,
        algorithmId: desc.id,
      };
    } else {
      config = { ...this.simulation.getHyperparameters(), algorithmId: desc.id };
    }
    return {
      algorithmId: desc.id,
      namePrefix: desc.id,
      corpusName: engine instanceof Trainer ? engine.corpusId : desc.category,
      vocabSize,
      config,
    };
  }

  private captureCheckpoint(): PersistableCheckpoint {
    const engine = this.simulation.currentEngine;
    const snap = engine.snapshot();
    const summary = this.activeEntry.summarize(snap, engine);
    const hyperparams = this.simulation.getHyperparameters();
    const lr =
      typeof hyperparams.learningRate === 'number' ? hyperparams.learningRate : 0.1;

    return {
      step: summary.step,
      loss: Number.isFinite(summary.loss) ? summary.loss : 0,
      learningRate: lr,
      context: summary.prediction?.context ?? `${this.activeEntry.descriptor.shortName}@${summary.step}`,
      topPredictions: summary.prediction?.topK ?? [],
      weights: withStageRecord(
        this.simulation.getWeights(),
        hyperparams,
        isStageClocked(engine) ? engine.getStageClocks() : null,
      ),
    };
  }

  private restoreCheckpoint(
    cp: {
      readonly step: number;
      readonly loss: number;
      readonly learningRate: number;
      readonly context?: string;
      readonly weights: Record<string, Float32Array>;
    },
    lossHistoryPrefix?: readonly number[],
  ): void {
    this.simulation.pause();
    const engine = this.simulation.currentEngine;
    const { weights, stage, clocks } = splitStageRecord(cp.weights);
    // Remount the components recorded with the checkpoint before its weights load.
    let stageChanged = false;
    const mounted = engine.getHyperparameters();
    for (const [key, value] of Object.entries(stage)) {
      const spec = this.activeEntry.descriptor.hyperparameters.find((h) => h.key === key);
      if (spec?.kind !== 'select' || !spec.options.some((o) => o.value === value)) continue;
      if (mounted[key] === value) continue;
      // A checkpoint saved in free play must not mount a component the campaign has not unlocked.
      const slot = stageSlotForParamKey(key);
      const progress = this.gameStore.progress;
      if (
        slot &&
        progress.mode === 'campaign' &&
        !isComponentAvailable(progress, slot.id, value, spec.defaultValue)
      ) {
        continue;
      }
      engine.setHyperparameter(key, value);
      stageChanged = true;
    }
    if (stageChanged) {
      this.stageMarkers.length = 0;
      this.syncPipelineSidecars(engine);
    }
    if (this.activeEntry.restoreCheckpoint) {
      this.activeEntry.restoreCheckpoint(engine, { ...cp, weights }, cp.step);
    } else {
      this.simulation.loadWeights(weights);
      const hp = engine.getHyperparameters();
      if (Object.hasOwn(hp, 'learningRate') && cp.learningRate > 0) {
        engine.setHyperparameter('learningRate', cp.learningRate);
      }
    }

    // A swap restarts the optimizer and schedule clocks, so they can trail the step.
    if (clocks && isStageClocked(engine)) engine.setStageClocks(clocks);

    // Loading saved weights would let an order or duel skip the training it measures.
    this.activeMission = null;
    this.clearLossHistory();
    if (lossHistoryPrefix) {
      for (const value of lossHistoryPrefix) {
        if (Number.isFinite(value)) this.lossHistory.push(value);
      }
    }
    this.lossSampleTotal = this.lossHistory.length;

    this.syncHyperparamForm();
    const snap = engine.snapshot();
    this.handleSnapshot(snap);
    this.handleStatus(
      this.simulation.isRunning,
      this.simulation.stepsPerTick,
      this.simulation.stepIntervalSec,
    );
    this.scene.update(0.1);
    this.scene.render();
  }

  private renderTopK(topK: readonly TokenProbability[], target: string): void {
    if (this.topkRows.length !== topK.length) {
      this.topkListEl.replaceChildren();
      this.topkRows = topK.map(() => {
        const li = document.createElement('li');
        const label = document.createElement('code');
        const track = document.createElement('span');
        track.className = 'track';
        const bar = document.createElement('span');
        bar.className = 'bar';
        track.appendChild(bar);
        const value = document.createElement('span');
        value.className = 'value';
        li.append(label, track, value);
        this.topkListEl.appendChild(li);
        return { label, bar, value };
      });
    }
    topK.forEach((t, i) => {
      const row = this.topkRows[i];
      row.label.textContent = visible(t.token);
      row.bar.style.width = `${(t.probability * 100).toFixed(1)}%`;
      row.value.textContent = t.probability.toFixed(3);
      row.label.parentElement?.classList.toggle('is-target', t.token === target);
    });
  }

  private measureRate(step: number, running: boolean, stepIntervalSec: number): void {
    const now = performance.now();
    if (!running) return;
    if (stepIntervalSec > 0) {
      const targetSps = 1 / stepIntervalSec;
      this.stepsPerSecond = targetSps;
      this.setField('sps', targetSps < 10 ? targetSps.toFixed(2) : targetSps.toFixed(0));
      this.rateSample = { step, time: now };
      return;
    }
    if (this.rateSample && now > this.rateSample.time) {
      const inst = ((step - this.rateSample.step) * 1000) / (now - this.rateSample.time);
      this.stepsPerSecond += (inst - this.stepsPerSecond) * 0.1;
      this.setField('sps', this.stepsPerSecond < 10 ? this.stepsPerSecond.toFixed(2) : this.stepsPerSecond.toFixed(0));
    }
    this.rateSample = { step, time: now };
  }

  private setInspectionTarget(target: NetworkInspectionTarget | null): void {
    this.activeInspection = target;
    this.scene.setSelectedTarget(target);
    this.inspector.setSelectedRow(target?.kind === 'embedding' ? target.index : null);
    this.tanhInspector.setSelectedUnit(target?.kind === 'hidden' ? target.index : null);
    this.softmaxInspector.setSelectedToken(target?.kind === 'output' ? target.index : null);
    this.syncControlButtons();
  }

  private defaultIndexForInspectionKind(kind: NetworkInspectionTarget['kind']): number {
    const snap = this.latestSnapshot as TrainingSnapshot | null;
    if (!snap || !(this.activeEngine instanceof Trainer)) return 0;
    if (kind === 'embedding') return snap.embedding?.contextIndices[0] ?? 0;
    if (kind === 'output') return snap.layerMath?.targetIndex ?? 0;
    const hidden = snap.layers.find((l) => l.id === 'hidden')?.activations;
    if (!hidden || hidden.length === 0) return 0;
    let bestIdx = 0;
    let bestMag = -1;
    for (let j = 0; j < hidden.length; j++) {
      const mag = Math.abs(hidden[j]);
      if (mag > bestMag) {
        bestMag = mag;
        bestIdx = j;
      }
    }
    return bestIdx;
  }

  private updateStateBadge(running: boolean): void {
    const stateEl = this.fieldEls.get('state');
    const converged = Boolean(running && this.latestSummary?.converged);
    if (converged) {
      this.setField('state', 'CONVERGED');
      stateEl?.classList.remove('live');
      stateEl?.classList.add('converged');
    } else if (running) {
      this.setField('state', 'RUNNING');
      stateEl?.classList.add('live');
      stateEl?.classList.remove('converged');
    } else {
      this.convergedHoldSec = 0;
      this.setField('state', 'HALTED');
      stateEl?.classList.remove('live', 'converged');
    }
  }

  private syncControlButtons(): void {
    this.viewportBarEl.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === this.activeView);
    });
    this.viewportBarEl.querySelectorAll<HTMLButtonElement>('[data-toggle]').forEach((btn) => {
      const key = btn.dataset.toggle as BooleanViewOption;
      btn.classList.toggle('active', this.viewOptions[key]);
    });
    const showSpread =
      this.activeEntry.descriptor.id === 'char-mlp' && this.viewOptions.manifold;
    this.spreadRowEl.hidden = !showSpread;
    this.spreadInput.value = String(this.viewOptions.manifoldSpread);
    this.spreadOutEl.textContent = `${this.viewOptions.manifoldSpread.toFixed(1)}×`;
    this.controlsEl.querySelectorAll<HTMLButtonElement>('[data-inspect]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.inspect === this.activeInspection?.kind);
    });
    this.compareBtn.classList.toggle('active', this.compareMode);
    this.loopBtn.classList.toggle('active', this.autoLoop);
    this.linkBaseBtn.classList.toggle(
      'active',
      this.linkBaseline && BASELINE_LINKABLE_ALGORITHMS.has(this.activeEntry.descriptor.id),
    );
    this.keysBtn.classList.toggle('active', this.showKeys);
    this.keysLegendEl.hidden = !this.showKeys;
  }

  private setField(field: string, text: string): void {
    const el = this.fieldEls.get(field);
    if (el && el.textContent !== text) el.textContent = text;
  }

  private query<T extends Element>(parent: ParentNode, selector: string): T {
    const el = parent.querySelector<T>(selector);
    if (!el) throw new Error(`Workstation element not found: ${selector}`);
    return el;
  }

  private readonly onFrame = (now: number): void => {
    if (this.disposed) return;
    const dt = Math.min(0.1, Math.max(0, (now - this.lastFrameTime) / 1000));
    this.lastFrameTime = now;
    this.simulation.tick(dt);
    if (this.simulation.isRunning && this.autoLoop && this.latestSummary?.converged) {
      this.convergedHoldSec += dt;
      if (this.convergedHoldSec >= CONVERGED_HOLD_DURATION_SEC) {
        this.convergedHoldSec = 0;
        this.simulation.reset();
        this.persistence.notifyReset();
        this.simulation.play();
      }
    } else {
      this.convergedHoldSec = 0;
    }
    if (!this.toastEl.hidden && now >= this.toastUntil) this.toastEl.hidden = true;
    this.scene.update(dt);
    this.scene.render();
    this.rafId = requestAnimationFrame(this.onFrame);
  };

  private readonly onControlsClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!btn) return;
    btn.blur();
    const { action, view, toggle, inspect } = btn.dataset;
    if (action === 'play') this.setRunning(!this.simulation.isRunning);
    else if (action === 'step') this.stepOnce();
    else if (action === 'reset') this.reset();
    else if (action === 'compare') this.setCompareMode(!this.compareMode);
    else if (action === 'loop') this.setAutoLoop(!this.autoLoop);
    else if (action === 'link-baseline') this.setBaselineLinked(!this.linkBaseline);
    else if (action === 'keys') {
      this.showKeys = !this.showKeys;
      this.syncControlButtons();
    } else if (action === 'open-monograph') {
      this.onOpenMonograph?.();
    }
    else if (
      inspect === 'embedding' ||
      inspect === 'hidden' ||
      inspect === 'output'
    ) {
      if (this.activeInspection?.kind === inspect) {
        this.setInspectionTarget(null);
      } else {
        this.setInspectionTarget({
          kind: inspect,
          index: this.defaultIndexForInspectionKind(inspect),
        });
      }
    } else if (view && (VIEWS as readonly string[]).includes(view)) {
      this.setView(view as ViewPreset);
    } else if (toggle && (TOGGLES as readonly string[]).includes(toggle)) {
      const key = toggle as BooleanViewOption;
      this.setOption(key, !this.viewOptions[key]);
    }
  };

  private readonly onControlsInput = (e: Event): void => {
    if (e.target === this.speedInput) {
      const stop = speedStopAt(Number(this.speedInput.value));
      this.simulation.setSpeed(stop.stepsPerTick, stop.stepIntervalSec);
    } else if (e.target === this.spreadInput) {
      this.setOption('manifoldSpread', Number(this.spreadInput.value));
    }
  };

  private readonly onKey = (e: KeyboardEvent): void => {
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
      this.setRunning(!this.simulation.isRunning);
    } else if (key === '.' || key === 's') {
      this.stepOnce();
    } else if (key === 'r') {
      this.reset();
    } else if (key === 'c') {
      this.setCompareMode(!this.compareMode);
    } else if (key === 'u') {
      this.setAutoLoop(!this.autoLoop);
    } else if (key === 'k') {
      if (BASELINE_LINKABLE_ALGORITHMS.has(this.activeEntry.descriptor.id)) {
        this.setBaselineLinked(!this.linkBaseline);
      }
    } else if (key === '?') {
      this.showKeys = !this.showKeys;
      this.syncControlButtons();
    } else if (/^[1-5]$/.test(key)) {
      this.setView(VIEWS[Number(key) - 1]);
    } else if (Object.hasOwn(TOGGLE_KEYS, key)) {
      const toggleKey = TOGGLE_KEYS[key];
      this.setOption(toggleKey, !this.viewOptions[toggleKey]);
    }
  };

  private readonly onDragOver = (e: DragEvent): void => {
    if (e.dataTransfer?.types.includes('Files')) {
      e.preventDefault();
      this.rightColEl.querySelector('.run-scrubber')?.classList.add('is-drag-over');
    }
  };

  private readonly onDragLeave = (e: DragEvent): void => {
    if (e.relatedTarget === null) {
      this.rightColEl.querySelector('.run-scrubber')?.classList.remove('is-drag-over');
    }
  };

  private readonly onDrop = (e: DragEvent): void => {
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    e.preventDefault();
    const scrubberEl = this.rightColEl.querySelector('.run-scrubber');
    scrubberEl?.classList.remove('is-drag-over');
    if (e.target instanceof Node && scrubberEl?.contains(e.target)) return;
    void this.persistence.importJsonFile(file);
  };
}

function visible(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '⏎');
}

function cloneWeights(weights: AlgorithmWeights): AlgorithmWeights {
  const out: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(weights)) out[k] = v.slice();
  return out;
}
