import { expect, test, type Page } from '@playwright/test';
import type { ChapterHandle } from '../src/chapters/types';

declare global {
  interface Window {
    __VML_CHAPTER__?: ChapterHandle;
  }
}

/** Opens Chapter 06 on a beat and waits for its code. */
async function openBeat(page: Page, beat: string): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(String(error)));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });
  await page.goto(`/?chapter=6&beat=${beat}`);
  await page.waitForFunction(
    () => window.__VML_CHAPTER__?.chapterId === '06' && window.__VML_CHAPTER__.chapterReady,
  );
  return errors;
}

const state = (page: Page) => page.evaluate(() => window.__VML_CHAPTER__!.languageState!);
const playButton = (page: Page) => page.locator('button[data-chapter-action="play"]');
const hint = (page: Page) => page.locator('[data-ch-field="liveHint"]');

test.describe('Chapter 06: language models on letters', () => {
  test('RUN reads every word and halts, and longer memories then open emptier drawers', async ({ page }) => {
    test.setTimeout(90_000);
    const errors = await openBeat(page, '01-pairs');
    await page.click('button[data-chapter-action="step"]');
    expect(await state(page)).toMatchObject({ read: 1, hands: 1 });

    await playButton(page).click();
    await expect(hint(page)).toContainText('All 59,685 letters read', { timeout: 60_000 });
    await expect(playButton(page)).toHaveText('RUN');
    await expect(page.locator('[data-ch-field="accOut"]')).toHaveText('2.45');

    await page.click('button[data-chapter-action="next-beat"]');
    await page.click('button[data-ch-lm-memory="3"]');
    await expect(hint(page)).toContainText('the lowest of the five tables');
    await page.click('button[data-ch-lm-memory="5"]');
    await expect(page.locator('[data-ch-field="lmEmpty"]')).toHaveText('EMPTY 19.5%');
    expect(await state(page)).toMatchObject({ memory: 5, hands: 5 });
    expect(errors).toEqual([]);
  });

  test('the network trains to its budget, and the writing and edge beats use what it learned', async ({ page }) => {
    test.setTimeout(150_000);
    const errors = await openBeat(page, '03-learned');
    await playButton(page).click();
    await page.waitForFunction(() => window.__VML_CHAPTER__!.languageState!.networkStep === 400, null, {
      timeout: 90_000,
    });
    await expect(playButton(page)).toHaveText('RUN');
    await expect(page.locator('[data-ch-field="lmSample"]')).toHaveText('ALL LETTERS');
    expect((await state(page)).networkSurprise).toBeCloseTo(2.14, 1);

    await page.click('button[data-chapter-action="next-beat"]');
    await page.click('button[data-chapter-action="step"]');
    await expect(hint(page)).toContainText('Writing one word');
    // The word goes down a letter at a time and is counted at the end.
    await expect(page.locator('[data-ch-field="accOut"]')).toHaveText('1 / 200', { timeout: 20_000 });
    await playButton(page).click();
    await expect(hint(page)).toContainText('200 words:', { timeout: 60_000 });

    await page.click('button[data-chapter-action="next-beat"]');
    await playButton(page).click();
    await expect(hint(page)).toContainText('26 of 26 tried: no bar has moved at all', { timeout: 30_000 });
    await page.click('button[data-ch-lm-place="1"]');
    await page.click('button[data-chapter-action="step"]');
    expect((await state(page)).moved).toBeGreaterThan(0);
    expect(errors).toEqual([]);
  });

  test('the stage gives back what it took when the reader leaves and returns', async ({ page }) => {
    const errors = await openBeat(page, '01-pairs');
    const visit = (chapter: '05' | '06') =>
      page.evaluate(async (id) => {
        const handle = window.__VML_CHAPTER__!;
        handle.selectChapter(id);
        while (!handle.chapterReady) await new Promise((resolve) => setTimeout(resolve, 20));
        for (let i = 0; i < 3; i++) await new Promise((resolve) => requestAnimationFrame(resolve));
        return handle.getStats();
      }, chapter);
    await visit('05');
    const before = await visit('06');
    for (let i = 0; i < 3; i++) {
      await visit('05');
      await visit('06');
    }
    const after = await visit('06');
    expect(after.geometries).toBeLessThanOrEqual(before.geometries);
    expect(after.textures).toBeLessThanOrEqual(before.textures);
    expect(after.drawCalls).toBeLessThanOrEqual(120);
    expect(errors).toEqual([]);
  });
});
