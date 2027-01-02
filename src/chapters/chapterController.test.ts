// @vitest-environment happy-dom
import type * as THREE from 'three';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { fetchAllChapters } from './chapterCode';
import type { VisualizationSceneHandle } from '../scene';
import type { PhotoSet } from '../datasets/photoSet';
import { makeTestPhotoSet } from '../datasets/photoSetTestKit';
import { ChapterController, type ChapterSceneHost } from './chapterController';
import type { ConvChapterState } from './ch05AlexNet/alexNetChapter';
import { ConvStageView } from './ch05AlexNet/convStageView';
import { MachineView } from './ch06LanguageModels/machineView';
import type { ChapterModule } from './chapterModule';

function createStubSceneHost(): {
  host: ChapterSceneHost;
  views: string[];
  disposed: () => boolean;
  /** The stage view the shell last mounted. */
  mounted: () => VisualizationSceneHandle | null;
} {
  let mounted: VisualizationSceneHandle | null = null;
  let isDisposed = false;
  const views: string[] = [];

  const host: ChapterSceneHost = {
    mountScene(view) {
      if (mounted && mounted !== view) mounted.dispose();
      mounted = view;
    },
    setView(preset) {
      views.push(preset);
    },
    focusPoint() {},
    setOption(_key, _value) {},
    update(dt) {
      mounted?.update(dt);
    },
    render() {},
    getStats() {
      return { drawCalls: 4, triangles: 256, lines: 128, points: 0, geometries: 12, textures: 5 };
    },
    dispose() {
      isDisposed = true;
      mounted?.dispose();
      mounted = null;
    },
  };

  return { host, views, disposed: () => isDisposed, mounted: () => mounted };
}

function stubCanvas2d(): void {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    font: '',
    textAlign: 'left',
    textBaseline: 'middle',
    fillStyle: '#fff',
    clearRect: () => {},
    fillText: () => {},
    measureText: (t: string) => ({ width: t.length * 14 }),
  } as unknown as CanvasRenderingContext2D);
}

// With every chapter's code fetched, chapters open at once, as they do on a second visit.
beforeAll(fetchAllChapters);

describe('ChapterController reading card layout', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  it('keeps the lede, live hint and PREV/NEXT outside the folding detail body', () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: () => createStubSceneHost().host,
    });

    const card = root.querySelector<HTMLElement>('.chapter-card')!;
    const body = root.querySelector<HTMLElement>('[data-ch-field="cardBody"]')!;
    const toggle = root.querySelector<HTMLButtonElement>('[data-chapter-action="toggle-card"]')!;
    expect(body.hidden).toBe(false);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');

    // Detail text folds; the parts needed to follow and advance the chapter do not.
    for (const selector of ['[data-ch-field="equation"]', '[data-ch-field="prose"]', '[data-ch-field="prompt"]']) {
      expect(body.querySelector(selector), selector).not.toBeNull();
    }
    for (const selector of [
      '[data-ch-field="lede"]',
      '[data-ch-field="liveHint"]',
      '[data-chapter-action="prev-beat"]',
      '[data-chapter-action="next-beat"]',
    ]) {
      expect(card.querySelector(selector), selector).not.toBeNull();
      expect(body.querySelector(selector), selector).toBeNull();
    }

    toggle.click();
    expect(body.hidden).toBe(true);
    expect(card.classList.contains('is-collapsed')).toBe(true);
    expect(toggle.getAttribute('aria-expanded')).toBe('false');

    // NEXT still works while the detail is folded.
    root.querySelector<HTMLButtonElement>('[data-chapter-action="next-beat"]')!.click();
    expect(controller.createHandle().activeBeatId).toBe('02-xor');
    expect(body.hidden).toBe(true);

    controller.dispose();
  });

  it('starts with the detail folded on narrow screens so the stage stays visible', () => {
    stubCanvas2d();
    const queries: string[] = [];
    vi.spyOn(window, 'matchMedia').mockImplementation((query: string) => {
      queries.push(query);
      return { matches: true, media: query } as MediaQueryList;
    });
    const root = document.createElement('div');
    document.body.appendChild(root);
    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: () => createStubSceneHost().host,
    });

    expect(queries).toEqual(['(max-width: 820px)']);
    expect(root.querySelector<HTMLElement>('[data-ch-field="cardBody"]')!.hidden).toBe(true);
    expect(root.querySelector<HTMLElement>('[data-ch-field="lede"]')!.hidden).toBe(false);

    controller.dispose();
  });

  it('puts the keyboard legend inside the dock so nothing has to be positioned around it', () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: () => createStubSceneHost().host,
    });

    const legend = root.querySelector<HTMLElement>('.chapter-keys-banner')!;
    expect(legend.closest('.chapter-toybar')).not.toBeNull();
    expect(legend.hidden).toBe(true);
    root.querySelector<HTMLButtonElement>('[data-chapter-action="keys"]')!.click();
    expect(legend.hidden).toBe(false);

    controller.dispose();
  });

  it('keeps every panel a direct child of the HUD grid, which is what stops them overlapping', () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: () => createStubSceneHost().host,
    });

    const hud = root.querySelector<HTMLElement>('.chapter-hud')!;
    const panels = Array.from(root.querySelectorAll<HTMLElement>('.panel'));
    expect(panels.map((panel) => panel.className)).toEqual([
      'panel chapter-nav',
      'panel chapter-mode-switch',
      'panel chapter-card',
      'panel chapter-glossary',
      'panel chapter-digression',
      'panel chapter-toybar',
    ]);
    for (const panel of panels) {
      expect(panel.parentElement, panel.className).toBe(hud);
      // Placement belongs to the stylesheet grid; an inline offset would escape it.
      expect(panel.getAttribute('style'), panel.className).toBeNull();
    }
    expect(hud.getAttribute('style')).toBeNull();

    controller.dispose();
  });

  it('flags the HUD while a drawer is open, so a phone can show it in place of the card', () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: () => createStubSceneHost().host,
    });
    const hud = root.querySelector<HTMLElement>('.chapter-hud')!;
    const glossary = root.querySelector<HTMLElement>('.chapter-glossary')!;
    const digression = root.querySelector<HTMLElement>('.chapter-digression')!;
    const click = (action: string): void =>
      root.querySelector<HTMLButtonElement>(`[data-chapter-action="${action}"]`)!.click();

    expect(hud.classList.contains('has-drawer')).toBe(false);
    click('glossary');
    expect(hud.classList.contains('has-drawer')).toBe(true);
    click('close-glossary');
    expect(hud.classList.contains('has-drawer')).toBe(false);

    // Only one drawer is ever open, so they can share a grid cell.
    controller.createHandle().selectBeat('02-bowl');
    click('digression');
    expect(digression.hidden).toBe(false);
    expect(hud.classList.contains('has-drawer')).toBe(true);
    click('glossary');
    expect(glossary.hidden).toBe(false);
    expect(digression.hidden).toBe(true);
    expect(hud.classList.contains('has-drawer')).toBe(true);

    // Leaving for a beat with no digression must not leave the flag behind.
    click('close-glossary');
    click('digression');
    expect(hud.classList.contains('has-drawer')).toBe(true);
    controller.createHandle().selectBeat('01-linear');
    expect(digression.hidden).toBe(true);
    expect(hud.classList.contains('has-drawer')).toBe(false);

    controller.dispose();
  });
});

describe('ChapterController DOM & Choreography (Chapter 01)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  it('walks Beats 01 -> 04, updates contextual controls, scales 3 -> 9 -> 81 units, and triggers CAD Lab switch', () => {
    // Stub 2D canvas context in happy-dom for textSprite creation
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      font: '',
      textAlign: 'left',
      textBaseline: 'middle',
      fillStyle: '#fff',
      clearRect: () => {},
      fillText: () => {},
      measureText: (t: string) => ({ width: t.length * 14 }),
    } as unknown as CanvasRenderingContext2D);

    const root = document.createElement('div');
    document.body.appendChild(root);
    const stub = createStubSceneHost();
    let labOpened = 0;

    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: () => stub.host,
      loadPhotoSet: async () => null,
      onOpenLab: () => {
        labOpened++;
      },
    });
    const handle = controller.createHandle();

    // Beat 01: starts in TOP 2D view on OR gate
    expect(handle.activeBeatId).toBe('01-linear');
    expect(handle.dataset).toBe('or');
    expect(stub.views.at(-1)).toBe('top');
    expect(root.querySelector('[data-ch-field="title"]')?.textContent).toBe(
      'THE SINGLE STRAIGHT CUT',
    );

    const hint = (): string => root.querySelector('[data-ch-field="liveHint"]')?.textContent ?? '';
    // The opening cut has all four corners wrong, and the hint has nothing to report yet.
    expect(handle.errorCount).toBe(4);
    expect(hint()).toBe('');

    // Manual handle weight update solves OR gate -> NEXT button lights up ready
    handle.setLinearWeights(1, 1, 0.5);
    expect(handle.errorCount).toBe(0);
    expect(hint()).toBe('All 4 points are on the right side: one straight line is enough for this set.');
    expect(root.querySelector('[data-ch-field="accOut"]')?.textContent).toBe('100%');
    expect(
      root.querySelector('[data-chapter-action="next-beat"]')?.classList.contains('is-ready'),
    ).toBe(true);

    // Advance to Beat 02 via NEXT button
    root.querySelector<HTMLButtonElement>('[data-chapter-action="next-beat"]')?.click();
    expect(handle.activeBeatId).toBe('02-xor');
    expect(handle.dataset).toBe('xor-corners');
    // The opening line is already as good as a line gets on XOR, and the hint says so.
    expect(handle.errorCount).toBe(1);
    expect(hint()).toBe('1 of 4 wrong, and no straight line does better: fix this one and another goes wrong.');
    for (let i = 0; i < 6; i++) {
      root.querySelector<HTMLButtonElement>('[data-chapter-action="step"]')?.click();
    }
    expect(handle.accuracy).toBeLessThanOrEqual(0.75);
    // Two wrong is not a wall: the hint gives the count now and the best a line can do.
    expect(handle.errorCount).toBe(2);
    expect(hint()).toBe('2 of 4 wrong. A straight line can get down to 1 wrong and no lower.');

    // Click FOLD INTO 3D chip -> transitions camera to ISO and mounts 3-unit tanh fold
    root.querySelector<HTMLButtonElement>('button[data-beat-jump="03-fold"]')?.click();
    expect(handle.activeBeatId).toBe('03-fold');
    expect(stub.views.at(-1)).toBe('iso');
    expect(handle.hiddenUnits).toBe(3);
    expect(hint()).toBe('');
    handle.setRunning(false);
    for (let i = 0; i < 40 && handle.errorCount > 0; i++) handle.stepOnce();
    expect(handle.errorCount).toBe(0);
    expect(hint()).toBe(
      'Solved: all 36 points are on the right side. The cut is one flat sheet in the folded space and a curved boundary on the floor.',
    );

    // Scrub SPACE FOLD slider
    const slider = root.querySelector<HTMLInputElement>('input[data-ch-input="foldMorph"]')!;
    slider.value = '0.65';
    slider.dispatchEvent(new Event('input', { bubbles: true }));
    expect(handle.foldMorph).toBeCloseTo(0.65, 2);

    // Advance to Beat 04 (Origami & Rings toy)
    root.querySelector<HTMLButtonElement>('button[data-beat-tab="04-toy"]')?.click();
    expect(handle.activeBeatId).toBe('04-toy');
    expect(handle.activation).toBe('relu');
    expect(handle.dataset).toBe('xor-cloud');
    handle.setRunning(false);
    for (let i = 0; i < 40 && handle.errorCount > 0; i++) handle.stepOnce();
    expect(handle.errorCount).toBe(0);
    // A ReLU fold bends the floor along creases, so its boundary is not called curved.
    expect(hint()).toContain('a boundary of straight pieces on the floor');

    // Switch to Concentric Rings and step through 3 -> 9 -> 81 units
    root.querySelector<HTMLButtonElement>('button[data-ch-dataset="rings"]')?.click();
    expect(handle.dataset).toBe('rings');

    root.querySelector<HTMLButtonElement>('button[data-ch-units="9"]')?.click();
    expect(handle.hiddenUnits).toBe(9);

    root.querySelector<HTMLButtonElement>('button[data-ch-units="81"]')?.click();
    expect(handle.hiddenUnits).toBe(81);

    // Collapse & expand narrative card
    const collapseBtn = root.querySelector<HTMLButtonElement>('[data-chapter-action="toggle-card"]')!;
    const cardBody = root.querySelector<HTMLElement>('[data-ch-field="cardBody"]')!;
    collapseBtn.click();
    expect(cardBody.hidden).toBe(true);
    collapseBtn.click();
    expect(cardBody.hidden).toBe(false);

    // NEXT leads on to the chapter's last beat, the photographs, staged by a module of its own.
    const nextBtn = root.querySelector<HTMLButtonElement>('[data-chapter-action="next-beat"]')!;
    expect(nextBtn.textContent).not.toContain('CH.02');
    nextBtn.click();
    expect(handle.activeBeatId).toBe('05-photos');
    expect(stub.views.at(-1)).toBe('top');
    expect(root.querySelector('button[data-ch-dataset]')).toBeNull();
    expect(handle.photoSetStatus).toBe('loading');

    // Seamless cross-chapter flow: clicking NEXT at the end of Chapter 01 advances to Chapter 02!
    expect(nextBtn.textContent).toContain('CH.02');
    nextBtn.click();
    expect(handle.chapterId).toBe('02');
    expect(handle.activeBeatId).toBe('01-staircase');
    expect(handle.landscape).toBe('step-staircase');

    // Melt staircase into smooth bowl in Chapter 02 Beat 01
    root.querySelector<HTMLButtonElement>('button[data-ch-landscape="smooth-bowl"]')?.click();
    expect(handle.landscape).toBe('smooth-bowl');
    handle.stepOnce();
    expect(handle.step).toBe(1);

    // Jump to Beat 04 Optimizer Race and switch terrain to Saddle Ridge
    root.querySelector<HTMLButtonElement>('button[data-beat-tab="04-optimizers"]')?.click();
    expect(handle.activeBeatId).toBe('04-optimizers');
    root.querySelector<HTMLButtonElement>('button[data-ch-landscape="saddle"]')?.click();
    expect(handle.landscape).toBe('saddle');

    // Switch back to Chapter 01 via top-bar chapter tab
    root.querySelector<HTMLButtonElement>('button[data-chapter-tab="01"]')?.click();
    expect(handle.chapterId).toBe('01');

    // Trigger CAD LAB switch
    root.querySelector<HTMLButtonElement>('[data-chapter-action="open-lab"]')?.click();
    expect(labOpened).toBe(1);

    // Clean teardown
    controller.dispose();
    expect(stub.disposed()).toBe(true);
    expect(root.children.length).toBe(0);
  });

  it('walks Chapter 02 -> Chapter 03 (DWG-003 Backpropagation) through all 4 beats to XOR convergence', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      font: '',
      textAlign: 'left',
      textBaseline: 'middle',
      fillStyle: '#fff',
      clearRect: () => {},
      fillText: () => {},
      measureText: (t: string) => ({ width: t.length * 14 }),
    } as unknown as CanvasRenderingContext2D);

    const root = document.createElement('div');
    document.body.appendChild(root);
    const stub = createStubSceneHost();
    const controller = new ChapterController({
      root,
      initialChapterId: '02',
      initialBeatId: '04-optimizers',
      initialPaused: true,
      createSceneController: () => stub.host,
    });
    const handle = controller.createHandle();

    // Advance seamlessly from Ch 02 Beat 04 to Ch 03 Beat 01
    const nextBtn = root.querySelector<HTMLButtonElement>('[data-chapter-action="next-beat"]')!;
    expect(nextBtn.textContent).toContain('CH.03');
    nextBtn.click();
    expect(handle.chapterId).toBe('03');
    expect(handle.activeBeatId).toBe('01-credit');

    // Scrub w11 slider and confirm loss updates
    const lossBefore = handle.loss;
    const w11Slider = root.querySelector<HTMLInputElement>('input[data-ch-edge="w11"]')!;
    w11Slider.value = '-1.2';
    w11Slider.dispatchEvent(new Event('input', { bubbles: true }));
    expect(handle.loss).not.toBeCloseTo(lossBefore, 4);

    // Beat 02: Chain rule & rails toggle
    root.querySelector<HTMLButtonElement>('button[data-beat-tab="02-chain"]')?.click();
    expect(handle.activeBeatId).toBe('02-chain');
    expect(handle.passMode).toBe('backward');
    root.querySelector<HTMLButtonElement>('button[data-ch-pass="forward"]')?.click();
    expect(handle.passMode).toBe('forward');

    // Beat 03: Saturation & Dead ReLU
    root.querySelector<HTMLButtonElement>('button[data-beat-jump="03-vanish"]')?.click();
    expect(handle.activeBeatId).toBe('03-vanish');
    expect(handle.saturationDrive).toBeCloseTo(3.1, 2);
    root.querySelector<HTMLButtonElement>('button[data-ch-bp-act="relu"]')?.click();
    expect(handle.activation).toBe('relu');
    root.querySelector<HTMLButtonElement>('button[data-ch-drive="-1.4"]')?.click();
    expect(handle.saturationDrive).toBeCloseTo(-1.4, 2);

    // Beat 04: Full XOR batch training to 100% accuracy
    root.querySelector<HTMLButtonElement>('button[data-beat-tab="04-xor-backprop"]')?.click();
    expect(handle.activeBeatId).toBe('04-xor-backprop');
    for (let i = 0; i < 65 && handle.errorCount > 0; i++) {
      handle.stepOnce();
    }
    expect(handle.errorCount).toBe(0);
    expect(handle.accuracy).toBe(1);
    expect(root.querySelector('[data-ch-field="accOut"]')?.textContent).toBe('100%');
    expect(root.querySelector<HTMLElement>('[data-ch-field="liveHint"]')?.hidden).toBe(false);

    // Beat 05: Deep 6-layer vanishing & exploding chain + clipping
    root.querySelector<HTMLButtonElement>('button[data-beat-tab="05-deep"]')?.click();
    expect(handle.activeBeatId).toBe('05-deep');
    expect(handle.skipConnections).toBe(false);
    expect(root.querySelector<HTMLElement>('[data-ch-field="liveHint"]')?.textContent).toContain(
      'Vanishing gradient',
    );
    root.querySelector<HTMLButtonElement>('button[data-chapter-action="toggle-clip"]')?.click();
    expect(handle.clipGradients).toBe(true);

    // Beat 06: Residual +x skip highways rescue Layer 1 gradients
    root.querySelector<HTMLButtonElement>('button[data-beat-jump="06-skip"]')?.click();
    expect(handle.activeBeatId).toBe('06-skip');
    expect(handle.skipConnections).toBe(true);
    const hintText = (): string => root.querySelector<HTMLElement>('[data-ch-field="liveHint"]')?.textContent ?? '';
    expect(hintText()).toContain('Layer 1 gets 1.70× the gradient Layer 6 gets');
    expect(hintText()).toContain('Without the +x rails, on these same weights: 0.0005×');
    root.querySelector<HTMLButtonElement>('button[data-ch-skip="off"]')?.click();
    expect(handle.skipConnections).toBe(false);
    expect(hintText()).toContain('Vanishing gradient: Layer 1 gets 0.0005× the gradient Layer 6 gets');
    expect(hintText()).not.toContain('+x');

    // Beat 07: Pre-Norm + Skip modern block stabilizes WIDE 1.65x ReLU
    root.querySelector<HTMLButtonElement>('button[data-beat-jump="07-norm"]')?.click();
    expect(handle.activeBeatId).toBe('07-norm');
    expect(handle.layerNorm).toBe(true);
    expect(handle.skipConnections).toBe(true);
    expect(handle.clipGradients).toBe(true);
    expect(hintText()).toContain('The forward signal is 2.71 at Layer 1 and 12.7 at Layer 6');
    expect(hintText()).toContain('CLIP ∇ divides this step by 36.0');
    root.querySelector<HTMLButtonElement>('button[data-ch-norm="off"]')?.click();
    expect(handle.layerNorm).toBe(false);
    expect(hintText()).toContain('The forward signal is 2.31 at Layer 1 and 247 at Layer 6');
    expect(hintText()).toContain('CLIP ∇ divides this step by 10,192');

    // With clipping off the block runs away, the run stops, and the hint says so.
    root.querySelector<HTMLButtonElement>('button[data-ch-norm="on"]')?.click();
    root.querySelector<HTMLButtonElement>('button[data-chapter-action="toggle-clip"]')?.click();
    expect(handle.clipGradients).toBe(false);
    for (let i = 0; i < 12; i++) handle.stepOnce();
    expect(handle.step).toBe(5);
    expect(hintText()).toContain('The loss ran away: 16.544 at the start, 4.9 million at step 5');

    // Clean teardown
    controller.dispose();
    expect(stub.disposed()).toBe(true);
  });

  it('walks Chapter 03 -> Chapter 04 (DWG-004 Deep Learning): shapes, weight budget, LIFT and scoreboard', () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const stub = createStubSceneHost();
    const controller = new ChapterController({
      root,
      initialChapterId: '03',
      initialBeatId: '07-norm',
      initialPaused: true,
      createSceneController: () => stub.host,
    });
    const handle = controller.createHandle();
    const button = (selector: string): HTMLButtonElement =>
      root.querySelector<HTMLButtonElement>(`button${selector}`)!;
    const field = (name: string): HTMLElement =>
      root.querySelector<HTMLElement>(`[data-ch-field="${name}"]`)!;
    const playing = (): boolean => button('[data-chapter-action="play"]').textContent === 'HALT';
    const ready = (): boolean =>
      button('[data-chapter-action="next-beat"]').classList.contains('is-ready');

    // The last beat of Chapter 03 leads on to Chapter 04.
    expect(button('[data-chapter-action="next-beat"]').textContent).toContain('CH.04');
    button('[data-chapter-action="next-beat"]').click();
    expect(handle.chapterId).toBe('04');
    expect(handle.activeBeatId).toBe('01-border');
    expect(handle.hiddenLayers).toEqual([8]);
    expect(handle.step).toBe(0);
    expect(playing()).toBe(false);
    expect(field('parcelOut').textContent).toBe('PARCELS 0 / 23');

    // Beat 01: a run ends at its 200-step budget, and further steps change nothing.
    for (let i = 0; i < 205; i++) handle.stepOnce();
    expect(handle.step).toBe(200);
    expect(handle.accuracy).toBeGreaterThan(0.8);
    expect(handle.errorCount).toBe(23 - handle.parcelsFound!);
    expect(field('accOut').textContent).toBe(`${(handle.accuracy * 100).toFixed(1)}%`);
    expect(field('liveHint').textContent).toContain('Run complete');
    expect(button('[data-chapter-action="next-beat"]').classList.contains('is-ready')).toBe(true);

    // RUN on a finished run starts it over.
    handle.setRunning(true);
    expect(handle.step).toBe(0);
    handle.setRunning(false);

    // Beat 02: the finished run is on the scoreboard; a width chip swaps the network and runs it.
    button('[data-beat-tab="02-wide"]').click();
    expect(handle.activeBeatId).toBe('02-wide');
    expect(handle.hiddenLayers).toEqual([32]);
    expect(field('scoreboard').textContent).toContain('1 × 8');
    expect(button('[data-ch-shape="32"]').classList.contains('active')).toBe(true);
    button('[data-ch-shape="240"]').click();
    expect(handle.hiddenLayers).toEqual([240]);
    expect(playing()).toBe(true);
    expect(button('[data-ch-shape="240"]').classList.contains('active')).toBe(true);
    expect(button('[data-chapter-action="next-beat"]').classList.contains('is-ready')).toBe(false);
    handle.setRunning(false);

    // Beat 03: WIDE has not been scored yet, so the beat opens on it; LIFT raises the sheet.
    button('[data-beat-tab="03-depth"]').click();
    expect(handle.hiddenLayers).toEqual([240]);
    expect(playing()).toBe(false);
    const lift = root.querySelector<HTMLInputElement>('input[data-ch-input="foldMorph"]')!;
    lift.value = '0.6';
    lift.dispatchEvent(new Event('input', { bubbles: true }));
    expect(handle.foldMorph).toBeCloseTo(0.6, 5);
    expect(field('foldOut').textContent).toBe('60%');
    button('[data-ch-shape="16,16,16,16"]').click();
    expect(handle.hiddenLayers).toEqual([16, 16, 16, 16]);
    handle.setRunning(false);

    // POINTS and MISSES are switches, and they stay as set from beat to beat.
    expect(button('[data-ch-show="misses"]').getAttribute('aria-pressed')).toBe('false');
    button('[data-ch-show="misses"]').click();
    expect(button('[data-ch-show="misses"]').getAttribute('aria-pressed')).toBe('true');
    expect(button('[data-ch-show="points"]').getAttribute('aria-pressed')).toBe('false');
    button('[data-ch-show="points"]').click();
    expect(button('[data-ch-show="points"]').classList.contains('active')).toBe(true);
    button('[data-ch-show="misses"]').click();
    expect(button('[data-ch-show="misses"]').getAttribute('aria-pressed')).toBe('false');

    // Beat 04: the inspector keeps the deep network that was being trained and singles out one
    // neuron of its first layer, with the sheet fully raised.
    for (let i = 0; i < 3; i++) handle.stepOnce();
    button('[data-beat-tab="04-inside"]').click();
    expect(handle.activeBeatId).toBe('04-inside');
    expect(handle.hiddenLayers).toEqual([16, 16, 16, 16]);
    expect(handle.step).toBe(3);
    expect(handle.foldMorph).toBe(1);
    expect(handle.watchedNeuron?.layer).toBe(0);
    expect(field('neuronOut').textContent).toMatch(/^\d+ \/ 16 · ON OVER \d+%$/);
    expect(field('liveHint').textContent).toContain('Layer 1, neuron');
    const first = handle.watchedNeuron!.index;
    button('[data-ch-neuron="1"]').click();
    expect(handle.watchedNeuron).toEqual({ layer: 0, index: (first + 1) % 16 });
    button('[data-ch-neuron="-1"]').click();
    button('[data-ch-neuron="-1"]').click();
    expect(handle.watchedNeuron).toEqual({ layer: 0, index: (first + 15) % 16 });
    expect(field('neuronOut').textContent).toContain(`${((first + 15) % 16) + 1} / 16`);
    // The stepper wraps round at both ends of a layer.
    handle.watchNeuron!({ layer: 0, index: 15 });
    button('[data-ch-neuron="1"]').click();
    expect(handle.watchedNeuron).toEqual({ layer: 0, index: 0 });
    button('[data-ch-neuron="-1"]').click();
    expect(handle.watchedNeuron).toEqual({ layer: 0, index: 15 });
    button('[data-ch-layer="3"]').click();
    expect(handle.watchedNeuron?.layer).toBe(3);
    expect(button('[data-ch-layer="3"]').classList.contains('active')).toBe(true);
    expect(field('liveHint').textContent).toContain('Layer 4, neuron');
    button('[data-ch-layer="out"]').click();
    expect(handle.watchedNeuron).toBeNull();
    expect(field('neuronOut').textContent).toBe('WHOLE NETWORK');
    expect(button('[data-ch-neuron="1"]').disabled).toBe(true);
    expect(button('[data-ch-layer="out"]').classList.contains('active')).toBe(true);
    // NEXT waits until the run is finished and every layer has been looked at.
    for (let i = 0; i < 200; i++) handle.stepOnce();
    expect(handle.step).toBe(200);
    expect(ready()).toBe(false);
    button('[data-ch-layer="1"]').click();
    expect(ready()).toBe(false);
    handle.watchNeuron!({ layer: 2, index: 5 });
    expect(handle.watchedNeuron).toEqual({ layer: 2, index: 5 });
    expect(ready()).toBe(true);
    handle.watchNeuron!(null);
    expect(handle.watchedNeuron).toBeNull();
    // Opened afresh from another beat, the inspector starts on an untrained deep network.
    button('[data-beat-tab="01-border"]').click();
    button('[data-beat-tab="04-inside"]').click();
    expect(handle.step).toBe(0);
    expect(handle.watchedNeuron?.layer).toBe(0);
    expect(field('liveHint').textContent).toContain('untrained');
    // Looking at every layer of an untrained network does not make NEXT ready.
    for (const layer of [1, 2, 3]) button(`[data-ch-layer="${layer}"]`).click();
    expect(ready()).toBe(false);

    // Beat 05: both shapes get 1,000 steps, and NEW START reruns a shape from other weights.
    button('[data-beat-tab="05-longer"]').click();
    expect(handle.stepBudget).toBe(1000);
    expect(handle.hiddenLayers).toEqual([240]);
    expect(handle.watchedNeuron).toBeNull();
    expect(handle.randomStart).toBe(0);
    expect(playing()).toBe(false);
    expect(button('[data-ch-new-start]').textContent).toContain('NO. 1');
    button('[data-ch-new-start]').click();
    expect(handle.randomStart).toBe(1);
    expect(handle.hiddenLayers).toEqual([240]);
    expect(playing()).toBe(true);
    expect(button('[data-ch-new-start]').textContent).toContain('NO. 2');
    handle.setRunning(false);
    expect(field('scoreboard').textContent).toContain('RUNS');

    // Beat 06: depth and width are picked separately and shapes over 1,500 weights are refused.
    button('[data-beat-tab="06-build"]').click();
    expect(handle.hiddenLayers).toEqual([16, 16, 16]);
    expect(handle.stepBudget).toBe(200);
    expect(handle.randomStart).toBe(0);
    expect(handle.foldMorph).toBe(0);
    button('[data-ch-depth="6"]').click();
    expect(handle.hiddenLayers).toEqual([16, 16, 16, 16, 16, 16]);
    expect(playing()).toBe(false);
    expect(button('[data-ch-width="32"]').disabled).toBe(true);
    expect(button('[data-ch-width="240"]').disabled).toBe(true);
    expect(button('[data-ch-width="8"]').disabled).toBe(false);
    button('[data-ch-width="32"]').click();
    expect(handle.hiddenLayers).toEqual([16, 16, 16, 16, 16, 16]);
    button('[data-ch-width="4"]').click();
    expect(handle.hiddenLayers).toEqual([4, 4, 4, 4, 4, 4]);
    // Four of this network's 24 neurons are dead before training starts, and the chip says so.
    expect(field('parcelOut').textContent).toBe('PARCELS 0 / 23 · 4 DEAD');
    button('[data-ch-width="16"]').click();
    button('[data-ch-depth="1"]').click();
    expect(button('[data-ch-width="240"]').disabled).toBe(false);
    button('[data-ch-width="4"]').click();
    button('[data-ch-depth="2"]').click();
    expect(handle.hiddenLayers).toEqual([4, 4]);
    expect(field('scoreboard').textContent).not.toContain('2 × 4');
    for (let i = 0; i < 200; i++) handle.stepOnce();
    expect(field('scoreboard').textContent).toContain('2 × 4');
    expect(field('scoreboard').textContent).toContain('1 × 8');
    expect(field('parcelOut').textContent).toContain(`PARCELS ${handle.parcelsFound} / 23`);
    expect(field('stepOut').textContent).toBe('200');

    // A second run of the same shape from a new start joins its line on the scoreboard.
    const line = (): string[] =>
      [...field('scoreboard').querySelectorAll('.toy-score-row')]
        .map((row) => [...row.children].map((cell) => cell.textContent ?? ''))
        .find((cells) => cells[0] === '2 × 4')!;
    expect(line().slice(1, 3)).toEqual(['37', '200']);
    expect(line()[5]).toBe('1');
    button('[data-ch-new-start]').click();
    expect(handle.randomStart).toBe(1);
    expect(handle.step).toBe(0);
    handle.setRunning(false);
    for (let i = 0; i < 200; i++) handle.stepOnce();
    expect(line()[5]).toBe('2');
    // Running the same start again replaces its own result instead of counting twice.
    handle.setRunning(true);
    handle.setRunning(false);
    for (let i = 0; i < 200; i++) handle.stepOnce();
    expect(line()[5]).toBe('2');

    // The step budget is a choice here; changing it starts the network over without running it.
    button('[data-ch-steps="1000"]').click();
    expect(handle.stepBudget).toBe(1000);
    expect(handle.step).toBe(0);
    expect(playing()).toBe(false);
    expect(button('[data-ch-steps="1000"]').classList.contains('active')).toBe(true);
    for (let i = 0; i < 201; i++) handle.stepOnce();
    expect(handle.step).toBe(201);
    // The same shape at another step budget gets a line of its own.
    for (let i = 201; i < 1000; i++) handle.stepOnce();
    const lines = [...field('scoreboard').querySelectorAll('.toy-score-row')]
      .map((row) => [...row.children].map((cell) => cell.textContent ?? ''))
      .filter((cells) => cells[0] === '2 × 4');
    expect(lines.map((cells) => [cells[2], cells[5]])).toEqual([
      ['200', '2'],
      ['1,000', '1'],
    ]);
    handle.setStepBudget!(200);
    expect(handle.stepBudget).toBe(200);

    // The programmatic handle swaps shapes too, and starts the run.
    handle.setHiddenLayers!([8, 8]);
    expect(handle.hiddenLayers).toEqual([8, 8]);
    expect(handle.step).toBe(0);
    expect(playing()).toBe(true);

    // While another chapter is open, a handle call meant for Chapter 04 is ignored.
    button('[data-chapter-tab="01"]').click();
    expect(handle.chapterId).toBe('01');
    handle.setRunning(false);
    handle.setHiddenLayers!([4]);
    handle.setStepBudget!(1000);
    handle.newRandomStart!();
    handle.watchNeuron!({ layer: 0, index: 1 });
    expect(handle.hiddenLayers).toEqual([8, 8]);
    expect(handle.stepBudget).toBe(200);
    expect(handle.randomStart).toBe(1);
    expect(handle.watchedNeuron).toBeNull();
    expect(playing()).toBe(false);
    button('[data-chapter-tab="04"]').click();
    expect(handle.chapterId).toBe('04');
    expect(handle.hiddenLayers).toEqual([8]);

    controller.dispose();
    expect(stub.disposed()).toBe(true);
    // About 2,200 training steps: well past the default five seconds when the suite runs in parallel.
  }, 60_000);
});

describe('ChapterController DOM & Choreography (Chapter 05)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  it('walks Chapter 04 -> Chapter 05 (DWG-005 AlexNet): both networks, the hand sweep, neighbours and the layers', () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const stub = createStubSceneHost();
    const controller = new ChapterController({
      root,
      initialChapterId: '04',
      initialBeatId: '06-build',
      initialPaused: true,
      createSceneController: () => stub.host,
    });
    const handle = controller.createHandle();
    const button = (selector: string): HTMLButtonElement =>
      root.querySelector<HTMLButtonElement>(`button${selector}`)!;
    const field = (name: string): string =>
      root.querySelector<HTMLElement>(`[data-ch-field="${name}"]`)!.textContent ?? '';
    const playing = (): boolean => button('[data-chapter-action="play"]').textContent === 'HALT';
    const ready = (): boolean =>
      button('[data-chapter-action="next-beat"]').classList.contains('is-ready');
    const state = (): ConvChapterState => handle.convState!;
    const stage = (): ConvStageView => stub.mounted() as ConvStageView;
    const steps = (count: number): void => {
      for (let i = 0; i < count; i++) handle.stepOnce();
    };
    /** Which of the chapter's four drawings are switched on. */
    const drawn = (): string[] =>
      ['conv-wall', 'conv-window', 'conv-neighbours', 'conv-alexnet'].filter(
        (name) => stage().root.getObjectByName(name)?.visible,
      );
    /** Wall pictures tinted red, which is how a wrongly named picture is drawn. */
    const redTiles = (): number => {
      const mesh = stage().root.getObjectByName('conv-wall-tiles') as THREE.Mesh;
      const colors = mesh.geometry.getAttribute('color');
      let red = 0;
      for (let tile = 0; tile < colors.count / 4; tile++) {
        if (colors.getY(tile * 4) < 0.5 * colors.getX(tile * 4)) red++;
      }
      return red;
    };

    // The last beat of Chapter 04 leads on to Chapter 05.
    expect(button('[data-chapter-action="next-beat"]').textContent).toContain('CH.05');
    button('[data-chapter-action="next-beat"]').click();
    expect(handle.chapterId).toBe('05');
    expect(handle.activeBeatId).toBe('01-position');
    expect(stage()).toBeInstanceOf(ConvStageView);
    expect(stage().currentLayout).toBe('wall');
    expect(drawn()).toEqual(['conv-wall']);
    expect(state()).toMatchObject({ model: 'dense', trainRegion: 'left', step: 0, weightCount: 8356 });
    expect(field('convTrain')).toMatch(/^TRAINING \d+ \/ 240$/);
    expect(field('liveHint')).toContain('Untrained: 8,356 random weights.');
    expect(playing()).toBe(false);
    expect(ready()).toBe(false);

    // Beat 01: the dense network learns its pictures, half of the new ones, and guesses on the right.
    steps(160);
    expect(handle.step).toBe(160);
    expect(field('convTrain')).toBe('TRAINING 236 / 240');
    expect(field('convLeft')).toBe('NEW, LEFT 57 / 120');
    expect(field('convRight')).toBe('NEW, RIGHT 21 / 120');
    // Every wrongly named picture of the wall is red: 240 less the 57 and the 21.
    expect(redTiles()).toBe(240 - 57 - 21);
    expect(field('liveHint')).toContain(
      'only 57 of 120 new ones from the same half and 21 of 120 from the half it never saw. A guess gets 30.',
    );
    expect(ready()).toBe(true);
    // The run is over: a further step changes nothing.
    handle.stepOnce();
    expect(handle.step).toBe(160);
    expect(field('convLeft')).toBe('NEW, LEFT 57 / 120');

    // Pointing at a picture enlarges it; a gallery picture is not on this stage.
    handle.selectPicture!('right', 3);
    expect(state().selected).toEqual({ set: 'right', index: 3 });
    handle.selectPicture!('gallery', 5);
    expect(state().selected).toEqual({ set: 'right', index: 3 });

    // EVERYWHERE starts the run over on pictures spread across the whole field.
    button('[data-ch-conv-region="anywhere"]').click();
    expect(state()).toMatchObject({ model: 'dense', trainRegion: 'anywhere', step: 0 });
    expect(button('[data-ch-conv-region="anywhere"]').classList.contains('active')).toBe(true);
    expect(button('[data-ch-conv-region="left"]').classList.contains('active')).toBe(false);
    expect(playing()).toBe(false);
    // This beat has one network only.
    expect(root.querySelector('[data-ch-conv-model]')).toBeNull();
    handle.setConvModel!('conv');
    expect(state().model).toBe('dense');

    // Beat 02: the hand sweep.
    button('[data-beat-tab="02-window"]').click();
    expect(handle.activeBeatId).toBe('02-window');
    expect(stage().currentLayout).toBe('window');
    expect(drawn()).toEqual(['conv-window']);
    expect(field('convPosition')).toBe('POSITION 0 / 144');
    expect(ready()).toBe(false);
    handle.stepOnce();
    expect(field('convPosition')).toBe('POSITION 1 / 144');
    expect(field('convTotal')).toBe('TOTAL −1.00');
    steps(143);
    expect(handle.step).toBe(144);
    expect(field('convPeak')).toBe('LARGEST 5.00');
    expect(field('liveHint')).toContain('Sweep complete: the UPRIGHT kernel totals 5.00');
    expect(field('liveHint')).toContain('Choose another kernel and sweep again.');
    expect(ready()).toBe(true);
    button('[data-ch-conv-kernel="2"]').click();
    expect(state()).toMatchObject({ sweepKind: 2, sweepDone: 0, sweepPeak: 0 });
    expect(button('[data-ch-conv-kernel="2"]').classList.contains('active')).toBe(true);
    steps(144);
    expect(field('convPeak')).toBe('LARGEST 1.50');
    expect(field('liveHint')).toContain('never totals more than 1.50. This picture has no such stroke in it.');
    expect(field('liveHint')).not.toContain('Choose another kernel');
    // The training controls of the other beats do nothing here.
    handle.setTrainRegion!('anywhere');
    handle.setAlexNetLayer!(4);
    expect(state().layer).toBe(0);

    // Beat 03: the sliding kernels read both halves from left-half pictures alone.
    button('[data-beat-tab="03-kernels"]').click();
    expect(stage().currentLayout).toBe('wall');
    expect(state()).toMatchObject({ model: 'conv', trainRegion: 'left', step: 0, weightCount: 184 });
    expect(button('[data-ch-conv-model="conv"]').classList.contains('active')).toBe(true);
    expect(ready()).toBe(false);
    steps(160);
    expect(field('convLeft')).toBe('NEW, LEFT 120 / 120');
    expect(field('convRight')).toBe('NEW, RIGHT 120 / 120');
    expect(drawn()).toEqual(['conv-wall']);
    expect(redTiles()).toBe(0);
    expect(field('liveHint')).toContain('a half in which it never saw a stroke, with 184 weights.');
    expect(state().kernelFavourite).toHaveLength(6);
    expect([...new Set(state().kernelFavourite.filter((kind) => kind >= 0))].sort()).toEqual([0, 1, 2, 3]);
    expect(ready()).toBe(true);
    button('[data-ch-conv-model="dense"]').click();
    expect(state()).toMatchObject({ model: 'dense', trainRegion: 'left', step: 0, weightCount: 8356 });
    expect(button('[data-ch-conv-model="dense"]').classList.contains('active')).toBe(true);

    // Beat 04: nearest neighbours, by pixels and by the network's six numbers.
    button('[data-beat-tab="04-neighbours"]').click();
    expect(stage().currentLayout).toBe('neighbours');
    expect(drawn()).toEqual(['conv-neighbours']);
    expect(state()).toMatchObject({ model: 'conv', step: 0, query: 0, selected: { set: 'gallery', index: 0 } });
    expect(field('convByPixels')).toBe('BY PIXELS 19 / 60');
    const untrained = state().featureSameKind;
    expect(untrained).toBeGreaterThan(19);
    expect(untrained).toBeLessThan(60);
    button('[data-ch-conv-query="1"]').click();
    expect(state().query).toBe(1);
    button('[data-ch-conv-query="-1"]').click();
    button('[data-ch-conv-query="-1"]').click();
    expect(state().query).toBe(59);
    handle.selectPicture!('gallery', 7);
    expect(state().query).toBe(7);
    handle.selectPicture!('left', 2);
    expect(state().selected).toEqual({ set: 'gallery', index: 7 });
    expect(handle.step).toBe(0);
    steps(160);
    expect(field('convByPixels')).toBe('BY PIXELS 19 / 60');
    expect(field('convByFeatures')).toBe('BY THE SIX NUMBERS 60 / 60');
    expect(ready()).toBe(true);

    // Beat 05: AlexNet, one layer at a time.
    button('[data-beat-tab="05-alexnet"]').click();
    expect(stage().currentLayout).toBe('alexnet');
    expect(drawn()).toEqual(['conv-alexnet']);
    expect(field('convLayer')).toBe('154,587 NUMBERS · NO WEIGHTS');
    expect(ready()).toBe(false);
    handle.stepOnce();
    expect(state().layer).toBe(1);
    expect(stage().layer).toBe(1);
    expect(field('convLayer')).toBe('CONV 1 · 34,944 OF 60,965,224');
    // STEP moves the mark on the dock's layer buttons too.
    expect(button('[data-ch-conv-layer="1"]').classList.contains('active')).toBe(true);
    expect(button('[data-ch-conv-layer="0"]').classList.contains('active')).toBe(false);
    button('[data-ch-conv-layer="6"]').click();
    expect(state().layer).toBe(6);
    expect(button('[data-ch-conv-layer="6"]').classList.contains('active')).toBe(true);
    expect(field('convLayer')).toBe('DENSE 6 · 37,752,832 OF 60,965,224');
    steps(2);
    expect(state().layer).toBe(8);
    expect(field('liveHint')).toContain('hold 3.8% of the 60,965,224 weights');
    expect(ready()).toBe(true);
    handle.stepOnce();
    expect(state().layer).toBe(8);

    // While another chapter is open, a handle call meant for Chapter 05 is ignored.
    button('[data-chapter-tab="01"]').click();
    expect(handle.chapterId).toBe('01');
    handle.setAlexNetLayer!(2);
    handle.setHandKernel!(1);
    handle.setTrainRegion!('anywhere');
    handle.setConvModel!('dense');
    handle.selectPicture!('left', 9);
    expect(state()).toMatchObject({ layer: 8, sweepKind: 2, model: 'conv', trainRegion: 'left', step: 160 });
    expect(state().selected).toEqual({ set: 'gallery', index: 7 });
    expect(playing()).toBe(false);
    // Coming back, the chapter opens on its first beat, untrained.
    button('[data-chapter-tab="05"]').click();
    expect(handle.chapterId).toBe('05');
    expect(state()).toMatchObject({ layer: 8, sweepKind: 2, model: 'dense', trainRegion: 'left', step: 0 });
    expect(state().selected).toEqual({ set: 'left', index: 0 });

    controller.dispose();
    expect(stub.disposed()).toBe(true);
    // About 640 training steps and 290 sweep steps.
  }, 60_000);
});

describe('ChapterController photo beat (Chapter 01, REAL PHOTOS)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  function open(loadPhotoSet: (id: string) => Promise<PhotoSet | null>) {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const stub = createStubSceneHost();
    const controller = new ChapterController({
      root,
      initialPaused: true,
      initialBeatId: '05-photos',
      createSceneController: () => stub.host,
      loadPhotoSet,
    });
    const handle = controller.createHandle();
    const button = (selector: string): HTMLButtonElement => root.querySelector<HTMLButtonElement>(selector)!;
    const field = (name: string): HTMLElement => root.querySelector<HTMLElement>(`[data-ch-field="${name}"]`)!;
    const ready = (): boolean => button('[data-chapter-action="next-beat"]').classList.contains('is-ready');
    const arrived = (): Promise<void> => vi.waitFor(() => expect(handle.photoSetStatus).not.toBe('loading'));
    return { root, stub, controller, handle, button, field, ready, arrived };
  }

  it('fetches the photos, fails to sort them with one neuron, then sorts them with a hidden layer', async () => {
    const asked: string[] = [];
    const { root, stub, controller, handle, button, field, ready, arrived } = open(async (id) => {
      asked.push(id);
      return makeTestPhotoSet({ kind: 'xor' });
    });

    // The beat opens before the photos have arrived.
    expect(handle.chapterId).toBe('01');
    expect(handle.activeBeatId).toBe('05-photos');
    expect(stub.views.at(-1)).toBe('top');
    expect(root.querySelector('[data-ch-field="title"]')?.textContent).toBe('THE SAME CUT, 256 DIMENSIONS UP');
    expect(handle.photoSetStatus).toBe('loading');
    expect(field('photoStatus').textContent).toContain('FETCHING');
    expect(field('liveHint').textContent).toContain('Fetching');
    expect(ready()).toBe(false);
    handle.stepOnce();
    expect(handle.step).toBe(0);

    await arrived();
    expect(asked).toEqual(['cats-dogs-16']);
    expect(handle.photoSetStatus).toBe('ready');
    expect(handle.photoModel).toBe('perceptron');
    expect(button('[data-ch-photo-model="perceptron"]').classList.contains('active')).toBe(true);
    expect(button('[data-ch-photo-model="perceptron"]').textContent).toContain('17 WEIGHTS');
    expect(button('[data-ch-photo-model="hidden"]').textContent).toContain('577 WEIGHTS');
    // Untrained: zero weights say CAT for all 200, so the 100 dogs are wrong.
    expect(field('photoWrong').textContent).toBe('WRONG NOW 100 / 200');
    expect(field('photoHeldOut').textContent).toBe('NEW PHOTOS RIGHT 20 / 40');
    expect(field('accOut').textContent).toBe('100 / 200');
    expect(field('liveHint').textContent).toContain('calls every photo a CAT');
    expect(button('[data-chapter-action="play"]').textContent).toContain('RUN');

    // One neuron: the whole budget, and never fewer than a quarter wrong.
    for (let i = 0; i < 240; i++) {
      handle.stepOnce();
      expect(handle.errorCount).toBeGreaterThanOrEqual(50);
    }
    expect(handle.step).toBe(240);
    handle.stepOnce();
    expect(handle.step).toBe(240);
    expect(field('liveHint').textContent).toContain('Run complete: 6,000 photos shown');
    expect(field('liveHint').textContent).toContain(`${handle.errorCount} of 200 are still on the wrong side`);
    expect(field('photoBest').textContent).toMatch(/^FEWEST SO FAR \d+$/);
    const fewest = field('photoBest').textContent!.replace('FEWEST SO FAR ', '');
    expect(field('liveHint').textContent).toContain(`The fewest at any step was ${fewest}.`);
    // The hint reports the run. That no cut could do it is the text's claim, checked where the set is built.
    expect(field('liveHint').textContent).not.toContain('cannot sort');
    expect(handle.accuracy).toBeCloseTo(1 - handle.errorCount / 200, 6);
    // NEXT waits for both models to have had their run.
    expect(ready()).toBe(false);

    // The hidden layer starts training at once.
    button('[data-ch-photo-model="hidden"]').click();
    expect(handle.photoModel).toBe('hidden');
    expect(handle.step).toBe(0);
    expect(button('[data-ch-photo-model="hidden"]').classList.contains('active')).toBe(true);
    expect(button('[data-chapter-action="play"]').textContent).toContain('HALT');
    handle.setRunning(false);
    expect(field('liveHint').textContent).toContain('32 hidden neurons with random weights');
    let steps = 0;
    while (handle.errorCount > 0 && steps < 240) {
      handle.stepOnce();
      steps++;
    }
    expect(handle.errorCount).toBe(0);
    expect(steps).toBeLessThan(240);
    expect(field('photoWrong').textContent).toBe('WRONG NOW 0 / 200');
    expect(field('liveHint').textContent).toContain(`All 200 photos are on the right side after ${steps} steps`);
    // This made-up set has a rule to learn, and the held-out count shows that it was learned.
    expect(handle.photosHeldOutRight).toBe(40);
    expect(field('liveHint').textContent).toContain('so what it learned carries over');
    expect(ready()).toBe(true);

    // Pointing at a photo explains its score in terms of the model in use.
    const tip = document.querySelector<HTMLElement>('.explain-tip')!;
    const stage = stub.mounted()!;
    stage.onInspectableHover!('photo:1', 40, 40);
    expect(tip.hidden).toBe(false);
    expect(tip.textContent).toContain('PHOTO 2 OF 200 · A DOG');
    expect(tip.textContent).toContain('Each of the 32 hidden neurons adds up its 16 pixels');
    expect(tip.textContent).toContain('so the model says DOG. Right.');
    stage.onInspectableHover!(null, 0, 0);
    expect(tip.hidden).toBe(true);

    // RUN on a finished run starts it over.
    button('[data-chapter-action="play"]').click();
    expect(handle.step).toBeLessThan(steps);
    expect(button('[data-chapter-action="play"]').textContent).toContain('HALT');

    // RESET stops the run and returns to an untrained model of the same kind.
    button('[data-chapter-action="reset"]').click();
    expect(button('[data-chapter-action="play"]').textContent).toContain('RUN');
    expect(handle.step).toBe(0);
    expect(handle.photoModel).toBe('hidden');

    // Leaving and coming back starts again from the single neuron; the photos are not fetched twice.
    button('button[data-beat-tab="04-toy"]').click();
    expect(handle.activeBeatId).toBe('04-toy');
    expect(root.querySelector('[data-ch-photo-model]')).toBeNull();
    expect(root.querySelector('button[data-ch-dataset="rings"]')).not.toBeNull();
    // Away from the beat, the handle's model switch is ignored.
    handle.setPhotoModel!('perceptron');
    expect(handle.photoModel).toBe('hidden');
    button('button[data-beat-tab="05-photos"]').click();
    expect(handle.photoModel).toBe('perceptron');
    expect(handle.step).toBe(0);
    expect(field('photoWrong').textContent).toBe('WRONG NOW 100 / 200');
    expect(asked).toEqual(['cats-dogs-16']);
    stage.onInspectableHover!('photo:0', 40, 40);
    expect(tip.textContent).toContain('PHOTO 1 OF 200 · A CAT');
    expect(tip.textContent).toContain('Its 16 pixels, each multiplied by its weight and added up, come to 0.0');
    expect(tip.textContent).toContain('That is at zero, so the model says CAT. Right.');
    stage.onInspectableHover!(null, 0, 0);

    // A run left half-way does not carry over to the next visit either.
    for (let i = 0; i < 4; i++) handle.stepOnce();
    expect(handle.step).toBe(4);
    button('button[data-beat-tab="04-toy"]').click();
    button('button[data-beat-tab="05-photos"]').click();
    expect(handle.photoModel).toBe('perceptron');
    expect(handle.step).toBe(0);
    expect(field('photoWrong').textContent).toBe('WRONG NOW 100 / 200');

    controller.dispose();
    expect(stub.disposed()).toBe(true);
  }, 60_000);

  it('says the fit is memorised when it does not carry over to photos held back', async () => {
    const { handle, field, arrived, controller } = open(async () =>
      makeTestPhotoSet({ kind: 'noise', count: 100, heldOut: 40 }),
    );
    await arrived();

    handle.setPhotoModel!('hidden');
    handle.setRunning(false);
    for (let i = 0; i < 240 && handle.errorCount > 0; i++) handle.stepOnce();

    expect(handle.errorCount).toBe(0);
    expect(handle.photosHeldOutRight).toBeLessThan(30);
    expect(field('liveHint').textContent).toContain(`it gets ${handle.photosHeldOutRight} right: it has memorised this set`);
    controller.dispose();
  }, 60_000);

  it('says plainly when the photo set is not installed, and lets the reader move on', async () => {
    const { root, handle, button, field, ready, arrived, controller } = open(async () => null);
    await arrived();

    expect(handle.photoSetStatus).toBe('missing');
    expect(field('photoStatus').textContent).toContain('PHOTO SET NOT INSTALLED');
    expect(field('liveHint').textContent).toContain('not installed on this server');
    expect(root.querySelector('[data-ch-photo-model]')).toBeNull();
    expect(ready()).toBe(true);

    // RUN, STEP and RESET have nothing to act on and do no harm.
    button('[data-chapter-action="play"]').click();
    handle.stepOnce();
    button('[data-chapter-action="reset"]').click();
    handle.setPhotoModel!('hidden');
    expect(handle.step).toBe(0);
    expect(handle.photoModel).toBe('perceptron');

    button('[data-chapter-action="next-beat"]').click();
    expect(handle.chapterId).toBe('02');
    controller.dispose();
  });

  it('reports a photo set that failed to load', async () => {
    const { handle, field, ready, arrived, controller } = open(async () => {
      throw new Error('The photo set could not be loaded (HTTP 500)');
    });
    await arrived();

    expect(handle.photoSetStatus).toBe('failed');
    expect(field('photoStatus').textContent).toContain('FAILED TO LOAD');
    expect(field('liveHint').textContent).toContain('HTTP 500');
    expect(ready()).toBe(true);
    controller.dispose();
  });

  it('does not fetch the photos until the beat is opened', async () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    let asked = 0;
    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: () => createStubSceneHost().host,
      loadPhotoSet: async () => {
        asked++;
        return makeTestPhotoSet({ kind: 'xor' });
      },
    });
    const handle = controller.createHandle();

    expect(handle.activeBeatId).toBe('01-linear');
    expect(handle.photoSetStatus).toBe('idle');
    handle.selectBeat('04-toy');
    handle.selectChapter('02');
    expect(asked).toBe(0);

    handle.selectBeat('05-photos');
    expect(asked).toBe(1);
    await vi.waitFor(() => expect(handle.photoSetStatus).toBe('ready'));
    controller.dispose();
  });
});

describe('ChapterController DOM & Choreography (Chapter 06)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  it('walks Chapter 05 -> Chapter 06 (DWG-006 Language): counting, memory, the network, writing and the edge', () => {
    stubCanvas2d();
    const root = document.createElement('div');
    document.body.appendChild(root);
    const stub = createStubSceneHost();
    const controller = new ChapterController({
      root,
      initialChapterId: '05',
      initialBeatId: '05-alexnet',
      initialPaused: true,
      createSceneController: () => stub.host,
    });
    const handle = controller.createHandle();
    const button = (selector: string): HTMLButtonElement =>
      root.querySelector<HTMLButtonElement>(`button${selector}`)!;
    const field = (name: string): string =>
      root.querySelector<HTMLElement>(`[data-ch-field="${name}"]`)!.textContent ?? '';
    const ready = (): boolean =>
      button('[data-chapter-action="next-beat"]').classList.contains('is-ready');
    const state = () => handle.languageState!;
    const stage = (): MachineView => stub.mounted() as MachineView;
    /** Runs the beat to its end the way the frame loop does, without waiting for frames. */
    const runToEnd = (): void => {
      handle.setRunning(true);
      const module = (controller as unknown as { module: ChapterModule }).module;
      while (!module.shouldAutoHalt()) module.trainStep();
      (controller as unknown as { publishSnapshot(): void }).publishSnapshot();
      handle.setRunning(false);
    };

    button('[data-chapter-action="next-beat"]').click();
    expect(handle.chapterId).toBe('06');
    expect(handle.activeBeatId).toBe('01-pairs');
    expect(stage()).toBeInstanceOf(MachineView);
    expect(stage().shown.parts).toEqual(['lm-field']);

    // A step by hand reads one letter; a run reads them all.
    handle.stepOnce();
    handle.stepOnce();
    expect(state().read).toBe(2);
    expect(state().hands).toBe(1);
    expect(ready()).toBe(false);
    runToEnd();
    expect(state().read).toBe(59685);
    expect(field('accOut')).toBe('2.45');
    expect(ready()).toBe(true);
    // Controls of other beats do nothing here.
    handle.setMemory!(4);
    handle.setWriter!('count1');
    expect(state().memory).toBe(1);

    // Memory: what was read is kept, and more hands come down.
    button('[data-chapter-action="next-beat"]').click();
    expect(handle.activeBeatId).toBe('02-memory');
    expect(state()).toMatchObject({ memory: 2, read: 59685, hands: 2 });
    expect(ready()).toBe(false);
    button('[data-ch-lm-memory="5"]').click();
    expect(state()).toMatchObject({ memory: 5, hands: 5 });
    expect(button('[data-ch-lm-memory="5"]').classList.contains('active')).toBe(true);
    expect(field('lmNew')).toBe('NEW WORDS 2.50');
    expect(field('liveHint')).toContain('18,822 of 14,348,907 drawers');
    expect(stage().shown.parts).toEqual(['lm-field']);
    expect(ready()).toBe(true);
    const board = state().board;
    button('[data-ch-lm-ask]').click();
    expect(state().board).not.toBe(board);

    // The network: one step by hand, then its own controls.
    button('[data-chapter-action="next-beat"]').click();
    expect(stage().shown.parts).toEqual(['lm-letter-rods', 'lm-rail', 'lm-trunk']);
    expect(state()).toMatchObject({ networkStep: 0, hands: 5 });
    handle.stepOnce();
    expect(state().networkStep).toBe(1);
    button('[data-ch-lm-start]').click();
    expect(state().networkStep).toBe(0);
    expect(ready()).toBe(false);

    // Writing with the untrained network trains it first. A table can write at once.
    button('[data-chapter-action="next-beat"]').click();
    expect(field('liveHint')).toContain('RUN trains it first');
    button('[data-ch-lm-writer="count5"]').click();
    expect(stage().shown.parts).toEqual([]);
    handle.stepOnce();
    // The word is put down a letter at a time, and counted when its last letter is down.
    const total = (): number => Object.values(state().written).reduce((a, b) => a + b, 0);
    expect(total()).toBe(0);
    expect(field('liveHint')).toContain('Writing one word');
    const module = (controller as unknown as { module: ChapterModule }).module;
    for (let i = 0; i < 20; i++) module.tick!(0.7);
    expect(total()).toBe(1);
    runToEnd();
    expect(state().written).toEqual({ copied: 170, real: 13, invented: 17 });
    expect(ready()).toBe(true);

    // The edge: RUN trains, then tries all 26 letters. Nothing moves until a touched letter changes.
    button('[data-chapter-action="next-beat"]').click();
    expect(stage().shown.parts).toContain('lm-shares-before');
    runToEnd();
    expect(state()).toMatchObject({ networkStep: 400, place: 6, tried: 26, moved: 0, board: 'prisone' });
    expect(ready()).toBe(true);
    button('[data-ch-lm-place="5"]').click();
    expect(state().tried).toBe(0);
    handle.stepOnce();
    expect(state().board).toBe('prjsone');
    expect(state().moved).toBeGreaterThan(0);
    handle.reset();
    expect(state()).toMatchObject({ tried: 0, moved: 0, board: 'prisone' });

    controller.dispose();
  }, 30_000);
});
