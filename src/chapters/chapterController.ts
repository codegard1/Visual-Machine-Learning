import type { RendererStats, ViewOptions, ViewPreset, VisualizationSceneHandle } from '../scene';
// Imported from its own module, not the `../scene` barrel: the barrel re-exports every CAD Lab
// view, and a value import through it would put them all in the Monograph's chunk.
import { SceneController } from '../scene/sceneController';
import type { ChapterHost, ChapterModule } from './chapterModule';
import { ExplainTip } from './explainTip';
import { getGlossaryEntry, listGlossaryEntries, parseGlossaryMarkup } from './glossary';
import {
  adjacentChapter,
  beatsForChapter,
  createChapterModules,
  type ChapterModuleOptions,
  inferChapterFromBeat,
  isChapterId,
  type ChapterModules,
} from './registry';
import {
  MONOGRAPH_CHAPTERS,
  type ChapterBeatId,
  type ChapterBeatSpec,
  type ChapterDigression,
  type ChapterHandle,
  type ChapterId,
} from './types';

/** Must match the narrow-screen breakpoint of the chapter HUD in `style.css`. */
const NARROW_SCREEN_QUERY = '(max-width: 820px)';
/** Must match the phone breakpoint in `style.css`, below which a drawer replaces the card. */
const PHONE_SCREEN_QUERY = '(max-width: 743px)';

/** Signs that the reader is about to press something. */
const INTENT_EVENTS = ['pointerover', 'touchstart', 'focusin'] as const;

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
  /** Test hook: where Chapter 01's photo beat gets its photographs instead of the storage API. */
  readonly loadPhotoSet?: ChapterModuleOptions['loadPhotoSet'];
  /** Test hook: where the code of Chapters 02 onwards comes from. */
  readonly chapterCode?: ChapterModuleOptions['chapterCode'];
}

/**
 * Guided Monograph composition root: the shared HUD (chapter and beat tabs, reading card,
 * glossary, dock) and the playback loop. Whatever one chapter does differently from another
 * lives in its `ChapterModule`; this class drives the active one and knows no chapter by name.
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

  private activeChapterId: ChapterId;
  private readonly chapters: ChapterModules;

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
  /** Counts chapter changes, so code that arrives late can tell whether it is still wanted. */
  private chapterVisit = 0;

  private rafId: number | null = null;
  private lastFrameMs = 0;
  private disposed = false;

  // Cached DOM nodes
  private readonly eraEl: HTMLElement;
  private readonly titleEl: HTMLElement;
  private readonly ledeEl: HTMLElement;
  private readonly equationEl: HTMLElement;
  private readonly proseEl: HTMLElement;
  private readonly liveHintEl: HTMLElement;
  private readonly promptEl: HTMLElement;
  private readonly explainTip: ExplainTip;
  private readonly beatProgressEl: HTMLElement;
  private readonly prevBeatBtn: HTMLButtonElement;
  private readonly nextBeatBtn: HTMLButtonElement;
  private readonly collapseCardBtn: HTMLButtonElement;
  private readonly cardBodyEl: HTMLElement;
  private readonly cardMainEl: HTMLElement;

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
    this.chapters = createChapterModules(this.createHost(), {
      loadPhotoSet: options.loadPhotoSet,
      chapterCode: options.chapterCode,
    });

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
              `<button type="button" data-chapter-tab="${ch.id}" title="${ch.dwg} — ${ch.fullTitle}">${ch.id}<span class="chapter-tab-name"> · ${ch.shortTitle}</span></button>`,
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
        <button type="button" class="chapter-collapse-btn" data-chapter-action="toggle-card" aria-expanded="true" title="Collapse or expand the detail text">−</button>
      </div>
      <div class="chapter-card-main" data-ch-field="cardMain">
        <h1 class="chapter-title" data-ch-field="title"></h1>
        <p class="chapter-lede" data-ch-field="lede" hidden></p>
        <div class="chapter-card-body" data-ch-field="cardBody">
          <code class="chapter-equation" data-ch-field="equation"></code>
          <div class="chapter-prose" data-ch-field="prose"></div>
          <button type="button" class="chapter-digression-btn" data-chapter-action="digression" aria-expanded="false" hidden></button>
          <div class="chapter-prompt" data-ch-field="prompt"></div>
        </div>
        <div class="chapter-live-hint" data-ch-field="liveHint" hidden></div>
      </div>
      <div class="chapter-card-footer">
        <button type="button" data-chapter-action="prev-beat">◂ PREV</button>
        <span class="chapter-progress" data-ch-field="beatProgress"></span>
        <button type="button" class="next-beat-btn" data-chapter-action="next-beat">NEXT ▸</button>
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
    this.keysBannerEl.className = 'chapter-keys-banner';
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
    );
    this.toybarEl.prepend(this.keysBannerEl);
    this.root.replaceChildren(this.viewportEl, this.hudEl);

    this.chapterTabsEl = this.query(this.topNavEl, '[data-ch-field="chapterTabs"]');
    this.beatTabsEl = this.query(this.topNavEl, '[data-ch-field="beatTabs"]');
    this.eraEl = this.query(this.cardEl, '[data-ch-field="era"]');
    this.titleEl = this.query(this.cardEl, '[data-ch-field="title"]');
    this.ledeEl = this.query(this.cardEl, '[data-ch-field="lede"]');
    this.equationEl = this.query(this.cardEl, '[data-ch-field="equation"]');
    this.proseEl = this.query(this.cardEl, '[data-ch-field="prose"]');
    this.liveHintEl = this.query(this.cardEl, '[data-ch-field="liveHint"]');
    this.promptEl = this.query(this.cardEl, '[data-ch-field="prompt"]');

    this.beatProgressEl = this.query(this.cardEl, '[data-ch-field="beatProgress"]');
    this.prevBeatBtn = this.query(this.cardEl, '[data-chapter-action="prev-beat"]');
    this.nextBeatBtn = this.query(this.cardEl, '[data-chapter-action="next-beat"]');
    this.collapseCardBtn = this.query(this.cardEl, '[data-chapter-action="toggle-card"]');
    this.cardBodyEl = this.query(this.cardEl, '[data-ch-field="cardBody"]');
    this.cardMainEl = this.query(this.cardEl, '[data-ch-field="cardMain"]');
    this.explainTip = new ExplainTip(this.hudEl, this.cardBodyEl, {
      onEmphasis: (sceneKey) => this.module.setEmphasis?.(sceneKey),
    });

    // On narrow screens the full card would hide the stage, so start with the detail folded.
    if (typeof window.matchMedia === 'function' && window.matchMedia(NARROW_SCREEN_QUERY).matches) {
      this.setCardCollapsed(true);
    }
    this.cardEl.addEventListener('scroll', this.onCardScroll, { passive: true, capture: true });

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

    this.hudEl.addEventListener('click', this.onHudClick);
    this.hudEl.addEventListener('input', this.onHudInput);
    window.addEventListener('keydown', this.onKeyDown);

    for (const kind of INTENT_EVENTS) {
      this.hudEl.addEventListener(kind, this.onChapterIntent, { passive: true });
    }

    /** The state a deep link asks for. Waits for the chapter's code when that is still on its way. */
    const openInitialBeat = (keepCard: boolean): void => {
      this.applyBeatSetup(this.activeBeat, {
        immediate: Boolean(options.initialPaused),
        preserveView: options.initialView !== undefined,
        keepCard,
      });
      const initialStep = Math.max(0, Math.trunc(options.initialStep ?? 0));
      for (let i = 0; i < initialStep; i++) {
        this.module.trainStep();
      }
      if (initialStep > 0) {
        this.publishSnapshot();
      }
      if (options.initialPaused) {
        this.running = false;
        this.module.settlePaused?.();
      }
    };
    this.mountChapterScene(this.activeChapterId, () => {
      if (this.activeBeat === initialBeat) openInitialBeat(true);
      else this.openArrivedBeat();
    });
    this.renderBeatTabStrip();
    openInitialBeat(false);

    this.syncPlaybackHud();
    this.scene.update(5);
    this.scene.render();

    this.lastFrameMs = performance.now();
    this.rafId = requestAnimationFrame(this.onFrame);
  }

  createHandle(): ChapterHandle {
    const self = this;
    return this.chapters.buildHandle({
      get chapterId() {
        return self.activeChapterId;
      },
      get chapterReady() {
        return self.chapters.isReady(self.activeChapterId);
      },
      get activeBeatId() {
        return self.activeBeat.id;
      },
      selectChapter: (chapterId) => this.selectChapter(chapterId),
      selectBeat: (beatId) => this.selectBeat(beatId),
      setRunning: (running) => this.setRunning(running),
      stepOnce: () => this.stepOnce(),
      reset: () => this.reset(),
      setView: (preset) => this.setView(preset),
      setFoldMorph: (value) => this.setFoldMorph(value, true),
      openLab: () => this.onOpenLabCallback?.(),
      getStats: () => this.scene.getStats(),
      redraw: () => {
        this.scene.update(0.25);
        this.scene.render();
      },
    });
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
    if (running && this.module.restartIfFinished()) {
      this.publishSnapshot();
    }
    this.running = running;
    this.stepAccumulatorSec = 0;
    this.syncPlaybackHud();
  }

  stepOnce(): void {
    this.running = false;
    this.stepAccumulatorSec = 0;
    this.module.trainStep();
    this.module.afterManualStep?.();
    this.publishSnapshot();
    this.syncPlaybackHud();
    this.scene.update(0.25);
    this.scene.render();
  }

  reset(): void {
    this.stepAccumulatorSec = 0;
    this.module.reset();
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

  /** Flat (0) to full relief (1), on chapters whose stage unfolds from 2D into 3D. */
  setFoldMorph(value: number, immediate = false): void {
    const clamped = Math.max(0, Math.min(1, value));
    this.module.setMorph?.(clamped, immediate);
    if (immediate) {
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
    this.hudEl.removeEventListener('click', this.onHudClick);
    this.hudEl.removeEventListener('input', this.onHudInput);
    this.cardEl.removeEventListener('scroll', this.onCardScroll, { capture: true });
    window.removeEventListener('keydown', this.onKeyDown);
    for (const kind of INTENT_EVENTS) this.hudEl.removeEventListener(kind, this.onChapterIntent);
    this.explainTip.dispose();
    this.scene.dispose();
    for (const chapter of this.chapters.all) chapter.unmount();
    this.root.replaceChildren();
  }

  private get module(): ChapterModule {
    return this.chapters.byId(this.activeChapterId);
  }

  /** The narrow view of this controller that chapter modules work against. */
  private createHost(): ChapterHost {
    const self = this;
    return {
      baseSeed: this.baseSeed,
      get activeChapterId() {
        return self.activeChapterId;
      },
      get beatId() {
        return self.activeBeat.id;
      },
      get controlsEl() {
        return self.contextControlsEl;
      },
      get explainTip() {
        return self.explainTip;
      },
      get running() {
        return self.running;
      },
      set running(value: boolean) {
        self.running = value;
      },
      publish: () => this.publishSnapshot(),
      renderControls: () => this.renderContextControls(),
      syncPlayback: () => this.syncPlaybackHud(),
    };
  }

  /**
   * Puts a chapter on the stage. If its code is not here yet, an empty stage is mounted, and
   * once the code arrives the chapter itself, followed by `onArrival`.
   */
  private mountChapterScene(
    chapterId: ChapterId,
    onArrival: () => void = () => this.openArrivedBeat(),
  ): void {
    for (const chapter of this.chapters.all) chapter.unmount();
    this.explainTip.hide();
    const visit = ++this.chapterVisit;
    const wasReady = this.chapters.isReady(chapterId);
    this.scene.mountScene(this.chapters.byId(chapterId).mount());
    this.syncChapterTabs();
    if (wasReady) return;

    // The reader may have gone elsewhere, or come back, before the answer: only the latest visit counts.
    const stillHere = (): boolean => !this.disposed && visit === this.chapterVisit;
    this.chapters.fetch(chapterId).then(
      () => {
        if (!stillHere()) return;
        this.scene.mountScene(this.module.mount());
        onArrival();
      },
      (error: unknown) => {
        console.error(`Chapter ${chapterId} failed to load`, error);
        if (!stillHere()) return;
        this.publishSnapshot();
        this.renderContextControls();
      },
    );
  }

  /** The stage catches up with the beat the reader is already reading. */
  private openArrivedBeat(): void {
    this.applyBeatSetup(this.activeBeat, { immediate: false, preserveView: false, keepCard: true });
  }

  /** Fetches a chapter ahead of time. A failure is reported only if the reader then goes there. */
  private warmChapter(chapterId: ChapterId | undefined): void {
    if (!chapterId || this.chapters.isReady(chapterId)) return;
    this.chapters.fetch(chapterId).catch(() => {});
  }

  /** Reaching for a chapter's tab starts its fetch, so the click seldom has to wait for it. */
  private readonly onChapterIntent = (e: Event): void => {
    const tab = e.target instanceof Element ? e.target.closest<HTMLElement>('[data-chapter-tab]') : null;
    const chapterId = tab?.dataset.chapterTab;
    if (isChapterId(chapterId)) this.warmChapter(chapterId);
  };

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

  private frameActiveChapterView(preset: ViewPreset): void {
    this.scene.focusPoint(...this.module.focusFor(preset));
  }

  private applyBeatSetup(
    beat: ChapterBeatSpec,
    opts: {
      readonly immediate: boolean;
      readonly preserveView: boolean;
      /** Leaves the card as the reader has it: scrolled, folded, with a term open. */
      readonly keepCard?: boolean;
    },
  ): void {
    this.stepAccumulatorSec = 0;

    this.module.applyBeat(opts);

    this.publishSnapshot();
    if (!opts.keepCard) this.renderNarrativeCard();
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

    // NEXT on the last beat leads into the next chapter, so have it ready.
    const beats = beatsForChapter(this.activeChapterId);
    if (beat === beats[beats.length - 1]) this.warmChapter(adjacentChapter(this.activeChapterId, 1)?.id);
  }

  private publishSnapshot(): void {
    const telemetry = this.module.publish();
    this.stepOutEl.textContent = String(telemetry.step).padStart(3, '0');
    this.metricLabelEl.textContent = telemetry.metricLabel;
    this.accOutEl.textContent = telemetry.metricText;
    this.accOutEl.classList.toggle('is-solved', telemetry.solved);
    this.nextBeatBtn.classList.toggle('is-ready', telemetry.readyForNext);
    this.syncLiveHint();
  }

  private syncLiveHint(): void {
    const hint = this.module.liveHint();
    if (hint) {
      this.liveHintEl.textContent = hint.text;
      this.liveHintEl.dataset.tone = hint.tone;
      this.liveHintEl.hidden = false;
    } else {
      this.liveHintEl.textContent = '';
      this.liveHintEl.hidden = true;
    }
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
    this.cardBodyEl.scrollTop = 0;
    this.cardMainEl.scrollTop = 0;
    this.beatProgressEl.textContent = `CH.${this.activeChapterId} · ${idx + 1}/${beats.length}`;

    // The first and last beat of a chapter lead on into its neighbour, where there is one.
    const prevChapter = idx === 0 ? adjacentChapter(this.activeChapterId, -1) : undefined;
    const nextChapter =
      idx === beats.length - 1 ? adjacentChapter(this.activeChapterId, 1) : undefined;

    this.prevBeatBtn.disabled = idx <= 0 && !prevChapter;
    this.prevBeatBtn.textContent = prevChapter ? `◂ CH.${prevChapter.id}` : '◂ PREV';

    this.nextBeatBtn.disabled = idx >= beats.length - 1 && !nextChapter;
    this.nextBeatBtn.textContent = nextChapter
      ? `CH.${nextChapter.id}: ${nextChapter.navLabel} ▸`
      : 'NEXT ▸';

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
    this.contextControlsEl.innerHTML = this.module.renderControls();
  }

  private renderViewRow(): void {
    const is3DBeat = this.module.is3DBeat();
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

    this.module.tick?.(dt);

    if (this.running) {
      const stepInterval = this.module.stepIntervalSec();
      this.stepAccumulatorSec += dt;
      let stepped = false;
      let guard = 0;
      while (this.stepAccumulatorSec >= stepInterval && guard < 4) {
        this.stepAccumulatorSec -= stepInterval;
        this.module.trainStep();
        stepped = true;
        guard++;
      }
      if (stepped) {
        this.publishSnapshot();
        if (this.module.shouldAutoHalt()) {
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

    const chapterTab = btn.dataset.chapterTab;
    if (isChapterId(chapterTab)) {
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

    // The chapter's own controls come first; what is left belongs to the shared HUD.
    if (this.module.handleClick(btn)) return;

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
      this.setCardCollapsed(!this.cardCollapsed);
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

  /** Collapsed keeps the title, lede, live hint and PREV/NEXT; only the detail text folds away. */
  private setCardCollapsed(collapsed: boolean): void {
    this.cardCollapsed = collapsed;
    this.cardBodyEl.hidden = collapsed;
    this.cardEl.classList.toggle('is-collapsed', collapsed);
    this.collapseCardBtn.textContent = collapsed ? '+' : '−';
    this.collapseCardBtn.setAttribute('aria-expanded', String(!collapsed));
    if (collapsed) this.explainTip.hide();
  }

  private setGlossaryOpen(open: boolean): void {
    this.showGlossary = open;
    this.glossaryEl.hidden = !open;
    this.glossaryBtn.classList.toggle('active', open);
    this.glossaryBtn.setAttribute('aria-expanded', String(open));
    if (open) {
      this.setDigressionOpen(false);
      this.renderGlossaryList(this.glossaryFilterEl.value);
    }
    this.syncDrawerFlag();
  }

  private setDigressionOpen(open: boolean): void {
    this.showDigression = open && Boolean(this.activeBeat.digression);
    this.digressionEl.hidden = !this.showDigression;
    this.digressionBtn.classList.toggle('active', this.showDigression);
    this.digressionBtn.setAttribute('aria-expanded', String(this.showDigression));
    if (this.showDigression) {
      this.setGlossaryOpen(false);
    }
    this.syncDrawerFlag();
  }

  /** On a phone an open drawer takes the card's grid cell (see `.has-drawer` in style.css). */
  private syncDrawerFlag(): void {
    const open = this.showGlossary || this.showDigression;
    this.hudEl.classList.toggle('has-drawer', open);
    // The card disappears with its terms, so a tip anchored to one of them has to go too.
    const cardHidden =
      open && typeof window.matchMedia === 'function' && window.matchMedia(PHONE_SCREEN_QUERY).matches;
    if (cardHidden && this.explainTip.virtualId === null) this.explainTip.hide();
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
    // Past either end of a chapter: carry on into the neighbouring one.
    const neighbour = adjacentChapter(this.activeChapterId, delta);
    if (!neighbour) return;
    const neighbourBeats = beatsForChapter(neighbour.id);
    const entryBeat = delta === 1 ? neighbourBeats[0] : neighbourBeats[neighbourBeats.length - 1];
    this.selectChapter(neighbour.id, entryBeat.id);
  }

  /** A tip is anchored to where its term was when opened; scrolling the card would strand it. */
  private readonly onCardScroll = (): void => {
    if (this.explainTip.virtualId === null) this.explainTip.hide();
  };

  private readonly onHudInput = (e: Event): void => {
    const input = e.target;
    if (!(input instanceof HTMLInputElement)) return;
    if (input.dataset.chInput === 'foldMorph') {
      this.setFoldMorph(Number(input.value), false);
    } else if (input.dataset.chInput === 'glossaryFilter') {
      this.renderGlossaryList(input.value);
    } else {
      this.module.handleInput(input);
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
