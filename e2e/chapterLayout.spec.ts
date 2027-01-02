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
  '05-photos',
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
  '01-border',
  '02-wide',
  '03-depth',
  '04-inside',
  '05-longer',
  '06-build',
  '01-position',
  '02-window',
  '03-kernels',
  '04-neighbours',
  '05-alexnet',
  '01-pairs',
  '02-memory',
  '03-learned',
  '04-write',
  '05-edge',
];

interface LayoutReport {
  /** Human-readable problems; empty when the HUD is laid out correctly. */
  readonly problems: string[];
}

/**
 * Checks the chapter HUD for one beat in every state a reader can put it in: as loaded, with
 * the card unfolded, with the keyboard legend and glossary open, and with the digression open.
 * Panels are compared pairwise by rectangle; controls are hit-tested with `elementFromPoint`
 * so that anything covering them counts, whatever it belongs to.
 */
async function inspectBeat(
  page: Page,
  beat: ChapterBeatId,
  opts: { readonly phone: boolean; readonly expectFreeCentre: boolean },
): Promise<LayoutReport> {
  return page.evaluate(
    async ({ beat, phone, expectFreeCentre }) => {
      const chapter = window.__VML_CHAPTER__!;
      chapter.selectBeat(beat);
      // The first beat of a chapter waits for the chapter's code.
      for (const giveUp = performance.now() + 15_000; !chapter.chapterReady; ) {
        if (performance.now() > giveUp) throw new Error(`the chapter of ${beat} did not load`);
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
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
      const control = (action: string): HTMLElement => el(`[data-chapter-action="${action}"]`);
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
      const card = el('.chapter-card');
      const cardShown = (): boolean => card.getBoundingClientRect().height > 0;

      /** No two panels may intersect, none may leave the screen, and `actions` must be clickable. */
      const audit = (label: string, actions: readonly string[]): void => {
        const panels = Array.from(document.querySelectorAll<HTMLElement>('.chapter-hud > .panel'))
          .map((panel) => ({
            name: panel.className.replace('panel chapter-', '').split(' ')[0],
            rect: panel.getBoundingClientRect(),
          }))
          .filter((panel) => panel.rect.width > 0 && panel.rect.height > 0);
        for (let i = 0; i < panels.length; i += 1) {
          for (let j = i + 1; j < panels.length; j += 1) {
            const a = panels[i].rect;
            const b = panels[j].rect;
            if (a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5) {
              problems.push(`${label}: ${panels[i].name} overlaps ${panels[j].name}`);
            }
          }
        }
        for (const { name, rect } of panels) {
          if (rect.left < -0.5 || rect.top < -0.5 || rect.right > W + 0.5 || rect.bottom > H + 0.5) {
            problems.push(`${label}: ${name} runs off screen`);
          }
        }
        for (const action of actions) {
          const pct = reachable(control(action));
          if (pct < 1) problems.push(`${label}: ${action} is only ${Math.round(pct * 100)}% reachable`);
        }
      };
      const always = ['play', 'glossary', 'open-lab'];
      const cardControls = ['prev-beat', 'next-beat', 'toggle-card'];

      audit('as loaded', [...always, ...cardControls]);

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

      // Unfolded, the card is as tall as it gets.
      const startedFolded = card.classList.contains('is-collapsed');
      if (startedFolded) {
        control('toggle-card').click();
        await twoFrames();
        audit('card unfolded', [...always, ...cardControls]);
      }

      // The keyboard legend makes the dock taller; a drawer takes the remaining free cell.
      control('keys').click();
      control('glossary').click();
      await twoFrames();
      // A phone has no room beside the card, so the drawer takes the card's place.
      if (cardShown() === phone) {
        problems.push(phone ? 'card stays visible under the glossary' : 'glossary hides the card');
      }
      audit('legend + glossary open', [...always, 'close-glossary', ...(phone ? [] : cardControls)]);
      control('close-glossary').click();
      control('keys').click();
      await twoFrames();
      if (!cardShown()) problems.push('card does not come back after the glossary closes');

      if (!digression.hidden) {
        digression.click();
        await twoFrames();
        audit('digression open', [...always, 'close-digression', ...(phone ? [] : cardControls)]);
        control('close-digression').click();
        await twoFrames();
      }

      if (startedFolded) control('toggle-card').click();
      await twoFrames();
      audit('after closing everything', [...always, ...cardControls]);

      return { problems };
    },
    { beat, phone: opts.phone, expectFreeCentre: opts.expectFreeCentre },
  );
}

/**
 * `narrow` (<= 820px) is where the panels stack and the card starts folded; `phone`
 * (<= 743px) is where an open drawer replaces the card. Both mirror `style.css`.
 * The last two sizes are there to prove panels still cannot collide when the screen is too
 * small for everything: they shrink and scroll instead, so the stage may be covered.
 */
const VIEWPORTS = [
  { name: 'default desktop', width: 1280, height: 720, narrow: false, phone: false, freeCentre: true },
  { name: 'small laptop', width: 1024, height: 768, narrow: false, phone: false, freeCentre: true },
  { name: 'tablet portrait', width: 768, height: 1024, narrow: true, phone: false, freeCentre: true },
  { name: 'phone', width: 390, height: 844, narrow: true, phone: true, freeCentre: true },
  { name: 'small phone', width: 320, height: 568, narrow: true, phone: true, freeCentre: false },
  { name: 'phone on its side', width: 844, height: 390, narrow: false, phone: false, freeCentre: false },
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
        const report = await inspectBeat(page, beat, {
          phone: viewport.phone,
          expectFreeCentre: viewport.freeCentre,
        });
        failures.push(...report.problems.map((problem) => `${beat}: ${problem}`));
      }

      expect(failures).toEqual([]);
      expect(pageErrors).toEqual([]);
    });
  }
});
