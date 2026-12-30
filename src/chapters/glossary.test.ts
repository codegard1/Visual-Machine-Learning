// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { CHAPTER_01_BEATS, CHAPTER_02_BEATS, ChapterController } from './chapterController';
import {
  collectGlossaryRefs,
  isGlossaryId,
  listGlossaryEntries,
  parseGlossaryMarkup,
  stripGlossaryMarkup,
} from './glossary';
import type { ChapterSceneHost } from './chapterController';

function stubSceneHost(): ChapterSceneHost {
  return {
    mountScene() {},
    setView() {},
    focusPoint() {},
    setOption() {},
    update() {},
    render() {},
    getStats() {
      return { drawCalls: 1, triangles: 10, lines: 4, points: 0, geometries: 2, textures: 1 };
    },
    dispose() {},
  };
}

describe('Monograph glossary & progressive-disclosure card (#45)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  it('resolves every glossary reference and equationParts string across all beats', () => {
    const allBeats = [...CHAPTER_01_BEATS, ...CHAPTER_02_BEATS];
    for (const beat of allBeats) {
      expect(beat.lede?.trim().length, `Missing lede on beat ${beat.id}`).toBeGreaterThan(0);
      expect(beat.equationParts?.length, `Missing equationParts on beat ${beat.id}`).toBeGreaterThan(0);
      const refs = collectGlossaryRefs(beat.narrative);
      for (const id of refs) {
        expect(isGlossaryId(id), `Missing glossary entry "${id}" in beat ${beat.id}`).toBe(true);
      }
      const joined = beat.equationParts!.map((p) => p.text).join('');
      expect(joined).toBe(beat.equation);
    }
  });

  it('parses and strips [[term]] and [[label|id]] markup cleanly', () => {
    const segs = parseGlossaryMarkup('A [[single-layer]] [[cut|decision-boundary]].');
    expect(segs).toEqual([
      { kind: 'text', text: 'A ' },
      { kind: 'term', text: 'single-layer', id: 'single-layer' },
      { kind: 'text', text: ' ' },
      { kind: 'term', text: 'cut', id: 'decision-boundary' },
      { kind: 'text', text: '.' },
    ]);
    expect(stripGlossaryMarkup('A [[single-layer]] [[cut|decision-boundary]].')).toBe(
      'A single-layer cut.',
    );
  });

  it('renders lede, interactive equation symbols, and glossary tooltips on Beat 02 (XOR)', () => {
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

    const controller = new ChapterController({
      root,
      initialBeatId: '02-xor',
      initialPaused: true,
      createSceneController: stubSceneHost,
    });

    const lede = root.querySelector<HTMLElement>('[data-ch-field="lede"]');
    expect(lede?.hidden).toBe(false);
    expect(lede?.textContent).toContain('XOR answers 1');

    const glossaryBtns = root.querySelectorAll<HTMLButtonElement>('button.glossary-term');
    expect(glossaryBtns.length).toBeGreaterThanOrEqual(3);

    const eqBtns = root.querySelectorAll<HTMLButtonElement>('button.eq-sym');
    expect(eqBtns.length).toBeGreaterThanOrEqual(4);

    // Click an equation symbol to pin ExplainTip open, then dismiss with Escape
    eqBtns[0].click();
    const tip = root.querySelector<HTMLElement>('.explain-tip');
    expect(tip?.hidden).toBe(false);
    expect(tip?.textContent).toContain(eqBtns[0].dataset.tipBody ?? '');

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    expect(tip?.hidden).toBe(true);

    // Click a glossary term to open its definition
    glossaryBtns[0].click();
    expect(tip?.hidden).toBe(false);
    expect(tip?.textContent).toContain(glossaryBtns[0].dataset.tipBody ?? '');

    controller.dispose();
  });

  it('opens an alphabetical Glossary pane, filters terms, and closes on Escape', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      font: '',
      textAlign: 'left',
      textBaseline: 'middle',
      fillStyle: '#fff',
      clearRect: () => {},
      fillText: () => {},
      measureText: (t: string) => ({ width: t.length * 14 }),
    } as unknown as CanvasRenderingContext2D);

    const entries = listGlossaryEntries();
    const terms = entries.map((e) => e.term);
    const sorted = [...terms].sort((a, b) => a.localeCompare(b, 'en', { sensitivity: 'base' }));
    expect(terms).toEqual(sorted);

    const root = document.createElement('div');
    document.body.appendChild(root);
    const controller = new ChapterController({
      root,
      initialPaused: true,
      createSceneController: stubSceneHost,
    });

    const pane = root.querySelector<HTMLElement>('.chapter-glossary')!;
    const toggleBtn = root.querySelector<HTMLButtonElement>('[data-chapter-action="glossary"]')!;
    const filter = root.querySelector<HTMLInputElement>('[data-ch-input="glossaryFilter"]')!;

    expect(pane.hidden).toBe(true);
    toggleBtn.click();
    expect(pane.hidden).toBe(false);
    expect(pane.querySelectorAll('.chapter-glossary-item').length).toBe(entries.length);

    filter.value = 'adam';
    filter.dispatchEvent(new Event('input', { bubbles: true }));
    const filteredItems = pane.querySelectorAll('.chapter-glossary-item dt');
    expect(filteredItems.length).toBe(1);
    expect(filteredItems[0].textContent).toBe('Adam');

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    expect(pane.hidden).toBe(true);

    controller.dispose();
  });

  it('opens the Least Squares digression drawer on Ch 02 Beats 01-02 and hides on beats without one', () => {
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
    const controller = new ChapterController({
      root,
      initialChapterId: '02',
      initialBeatId: '01-staircase',
      initialPaused: true,
      createSceneController: stubSceneHost,
    });

    const btn = root.querySelector<HTMLButtonElement>('[data-chapter-action="digression"]')!;
    const drawer = root.querySelector<HTMLElement>('.chapter-digression')!;
    expect(btn.hidden).toBe(false);
    expect(drawer.hidden).toBe(true);

    btn.click();
    expect(drawer.hidden).toBe(false);
    expect(drawer.textContent).toContain('LEAST SQUARES VS CHECKING EVERY WEIGHT');
    expect(drawer.textContent).toContain('(XᵀX)⁻¹');

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    expect(drawer.hidden).toBe(true);

    controller.selectBeat('03-ravine');
    expect(btn.hidden).toBe(true);

    controller.dispose();
  });
});
