import { expect, test, type Page } from '@playwright/test';
import type { ChapterBeatId, ChapterHandle } from '../src/chapters';

declare global {
  interface Window {
    __VML_CHAPTER__?: ChapterHandle;
  }
}

const BEATS: readonly ChapterBeatId[] = [
  '01-linear',
  '02-xor',
  '03-fold',
  '04-toy',
  '01-staircase',
  '02-bowl',
  '03-ravine',
  '04-optimizers',
  '01-credit',
  '02-chain',
  '03-vanish',
  '04-xor-backprop',
  '05-deep',
  '06-skip',
  '07-norm',
];

interface LayoutReport {
  /** Human-readable problems; empty when the HUD is laid out correctly. */
  readonly problems: string[];
}

/**
 * Hit-tests the chapter HUD for one beat. `elementFromPoint` is used rather than rectangle
 * maths so that anything covering a control counts, whatever panel it belongs to.
 */
async function inspectBeat(
  page: Page,
  beat: ChapterBeatId,
  opts: { readonly expectFreeCentre: boolean },
): Promise<LayoutReport> {
  return page.evaluate(
    async ({ beat, expectFreeCentre }) => {
      const chapter = window.__VML_CHAPTER__!;
      chapter.selectBeat(beat);
      chapter.setRunning(false);
      // A few steps surface the live hint, which makes the card as tall as it gets.
      for (let i = 0; i < 6; i += 1) chapter.stepOnce();
      const twoFrames = (): Promise<void> =>
        new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
      await twoFrames();

      const problems: string[] = [];
      const W = window.innerWidth;
      const H = window.innerHeight;
      const el = (selector: string): HTMLElement => {
        const found = document.querySelector<HTMLElement>(selector);
        if (!found) throw new Error(`missing ${selector}`);
        return found;
      };
      const reachable = (target: HTMLElement): number => {
        const r = target.getBoundingClientRect();
        if (r.width === 0 || r.height === 0) return 0;
        let hits = 0;
        for (let i = 0; i < 10; i += 1) {
          const at = document.elementFromPoint(r.left + (r.width * (i + 0.5)) / 10, r.top + r.height / 2);
          if (at && (at === target || target.contains(at))) hits += 1;
        }
        return hits / 10;
      };
      const overlaps = (a: DOMRect, b: DOMRect): boolean =>
        a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
      const checkPanels = (label: string, cardControls: boolean): void => {
        const card = el('.chapter-card').getBoundingClientRect();
        const dock = el('.chapter-toybar').getBoundingClientRect();
        const nav = el('.chapter-nav').getBoundingClientRect();
        const modeSwitch = el('.chapter-mode-switch').getBoundingClientRect();
        if (overlaps(card, dock)) problems.push(`${label}: card overlaps the dock`);
        if (overlaps(card, nav)) problems.push(`${label}: card overlaps the nav`);
        if (overlaps(modeSwitch, dock)) problems.push(`${label}: mode switch overlaps the dock`);
        if (overlaps(card, modeSwitch)) problems.push(`${label}: card overlaps the mode switch`);
        for (const [name, r] of [['card', card], ['dock', dock], ['nav', nav]] as const) {
          if (r.left < -0.5 || r.top < -0.5 || r.right > W + 0.5 || r.bottom > H + 0.5) {
            problems.push(`${label}: ${name} runs off screen`);
          }
        }
        const actions = ['play', 'glossary', 'open-lab'];
        if (cardControls) actions.push('prev-beat', 'next-beat');
        for (const action of actions) {
          const pct = reachable(el(`[data-chapter-action="${action}"]`));
          if (pct < 1) problems.push(`${label}: ${action} is only ${Math.round(pct * 100)}% reachable`);
        }
      };

      checkPanels('default', true);

      const digression = el('.chapter-digression-btn');
      if (digression.hidden && getComputedStyle(digression).display !== 'none') {
        problems.push('hidden digression button is still displayed');
      }
      const tabs = Array.from(document.querySelectorAll<HTMLElement>('.chapter-switcher button'));
      const navRight = el('.chapter-nav').getBoundingClientRect().right;
      if (tabs.some((tab) => tab.getBoundingClientRect().right > navRight + 0.5)) {
        problems.push('chapter tabs are cut off');
      }
      const term = document.querySelector<HTMLElement>('.chapter-card .glossary-term');
      if (term && parseFloat(getComputedStyle(term).borderTopWidth) > 0) {
        problems.push('glossary terms render as boxed buttons instead of inline text');
      }
      if (expectFreeCentre && document.elementFromPoint(W / 2, H / 2)?.tagName !== 'CANVAS') {
        problems.push('a panel covers the centre of the stage');
      }

      // The keyboard legend and the glossary drawer must not push anything into a collision.
      const legend = el('.chapter-keys-banner');
      const glossary = el('.chapter-glossary');
      legend.hidden = false;
      glossary.hidden = false;
      await twoFrames();
      // Where there is no room beside the card (phones) the drawer opens over it, like a sheet.
      const drawer = glossary.getBoundingClientRect();
      const drawerOverCard = overlaps(drawer, el('.chapter-card').getBoundingClientRect());
      checkPanels('legend + glossary open', !drawerOverCard);
      if (overlaps(drawer, el('.chapter-toybar').getBoundingClientRect())) {
        problems.push('glossary drawer overlaps the dock');
      }
      if (overlaps(drawer, el('.chapter-mode-switch').getBoundingClientRect())) {
        problems.push('glossary drawer overlaps the mode switch');
      }
      if (reachable(el('[data-chapter-action="close-glossary"]')) < 1) {
        problems.push('glossary close button is covered');
      }
      legend.hidden = true;
      glossary.hidden = true;
      await twoFrames();

      return { problems };
    },
    { beat, expectFreeCentre: opts.expectFreeCentre },
  );
}

const VIEWPORTS = [
  { name: 'default desktop', width: 1280, height: 720, narrow: false },
  { name: 'small laptop', width: 1024, height: 768, narrow: false },
  { name: 'tablet portrait', width: 768, height: 1024, narrow: true },
  { name: 'phone', width: 390, height: 844, narrow: true },
] as const;

test.describe('Monograph chapter HUD layout', () => {
  for (const viewport of VIEWPORTS) {
    test(`no panel covers another on any beat (${viewport.name}, ${viewport.width}x${viewport.height})`, async ({
      page,
    }) => {
      const pageErrors: string[] = [];
      page.on('pageerror', (err) => pageErrors.push(err.message));
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await page.goto('/?chapter=01&paused=1');
      await page.waitForFunction(() => window.__VML_CHAPTER__ !== undefined, null, { timeout: 10_000 });

      // Narrow screens start with the detail folded so the stage is visible.
      await expect(page.locator('[data-ch-field="cardBody"]')).toBeVisible({ visible: !viewport.narrow });

      const failures: string[] = [];
      for (const beat of BEATS) {
        const report = await inspectBeat(page, beat, { expectFreeCentre: true });
        failures.push(...report.problems.map((problem) => `${beat}: ${problem}`));
      }

      if (viewport.narrow) {
        // Expanded, the card may cover the stage but must still clear every other panel.
        await page.locator('[data-chapter-action="toggle-card"]').click();
        await expect(page.locator('[data-ch-field="cardBody"]')).toBeVisible();
        for (const beat of BEATS) {
          const report = await inspectBeat(page, beat, { expectFreeCentre: false });
          failures.push(...report.problems.map((problem) => `${beat} (expanded): ${problem}`));
        }
      }

      expect(failures).toEqual([]);
      expect(pageErrors).toEqual([]);
    });
  }
});
