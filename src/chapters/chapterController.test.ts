// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { VisualizationSceneHandle } from '../scene';
import { ChapterController, type ChapterSceneHost } from './chapterController';

function createStubSceneHost(): {
  host: ChapterSceneHost;
  views: string[];
  disposed: () => boolean;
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

  return { host, views, disposed: () => isDisposed };
}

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

    // Manual handle weight update solves OR gate -> NEXT button lights up ready
    handle.setLinearWeights(1, 1, 0.5);
    expect(handle.errorCount).toBe(0);
    expect(root.querySelector('[data-ch-field="accOut"]')?.textContent).toBe('100%');
    expect(
      root.querySelector('[data-chapter-action="next-beat"]')?.classList.contains('is-ready'),
    ).toBe(true);

    // Advance to Beat 02 via NEXT button
    root.querySelector<HTMLButtonElement>('[data-chapter-action="next-beat"]')?.click();
    expect(handle.activeBeatId).toBe('02-xor');
    expect(handle.dataset).toBe('xor-corners');
    for (let i = 0; i < 6; i++) {
      root.querySelector<HTMLButtonElement>('[data-chapter-action="step"]')?.click();
    }
    expect(handle.accuracy).toBeLessThanOrEqual(0.75);

    // Click FOLD INTO 3D chip -> transitions camera to ISO and mounts 3-unit tanh fold
    root.querySelector<HTMLButtonElement>('button[data-beat-jump="03-fold"]')?.click();
    expect(handle.activeBeatId).toBe('03-fold');
    expect(stub.views.at(-1)).toBe('iso');
    expect(handle.hiddenUnits).toBe(3);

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

    // Trigger CAD LAB switch
    root.querySelector<HTMLButtonElement>('[data-chapter-action="open-lab"]')?.click();
    expect(labOpened).toBe(1);

    // Clean teardown
    controller.dispose();
    expect(stub.disposed()).toBe(true);
    expect(root.children.length).toBe(0);
  });
});
