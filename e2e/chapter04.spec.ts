import { expect, test, type Page } from '@playwright/test';
import type { ChapterHandle } from '../src/chapters/types';

declare global {
  interface Window {
    __VML_CHAPTER__?: ChapterHandle;
  }
}

/** Opens Chapter 04 on a beat and waits for its programmatic handle. */
async function openBeat(page: Page, beat: string): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(String(error)));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });
  await page.goto(`/?chapter=4&beat=${beat}`);
  await page.waitForFunction(
    () => window.__VML_CHAPTER__?.chapterId === '04' && window.__VML_CHAPTER__.chapterReady,
  );
  return errors;
}

test.describe('Chapter 04: Deep Learning on the Baarle map', () => {
  test('RUN trains to the step budget, halts by itself and fills the scoreboard', async ({ page }) => {
    test.setTimeout(120_000);
    const errors = await openBeat(page, '02-wide');
    await expect(page.locator('[data-ch-field="parcelOut"]')).toHaveText(/PARCELS 0 \/ 23/);

    await page.click('button[data-chapter-action="play"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.step === 200, null, { timeout: 90_000 });
    await expect(page.locator('button[data-chapter-action="play"]')).toHaveText('RUN');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('Run complete');
    await expect(page.locator('[data-ch-field="scoreboard"]')).toContainText('1 × 32');

    const state = await page.evaluate(() => {
      const handle = window.__VML_CHAPTER__!;
      return { accuracy: handle.accuracy, layers: handle.hiddenLayers, budget: handle.stepBudget };
    });
    expect(state.layers).toEqual([32]);
    expect(state.budget).toBe(200);
    expect(state.accuracy).toBeGreaterThan(0.8);
    expect(errors).toEqual([]);
  });

  test('the inspector steps through layers and neurons, and the overlays switch on and off', async ({ page }) => {
    const errors = await openBeat(page, '04-inside');
    const watched = (): Promise<{ layer: number; index: number } | null | undefined> =>
      page.evaluate(() => window.__VML_CHAPTER__!.watchedNeuron);

    expect((await watched())?.layer).toBe(0);
    await expect(page.locator('[data-ch-field="neuronOut"]')).toHaveText(/^\d+ \/ 16 · ON OVER \d+%$/);
    await page.click('button[data-ch-layer="2"]');
    expect((await watched())?.layer).toBe(2);
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('Layer 3, neuron');
    const before = (await watched())!.index;
    await page.click('button[data-ch-neuron="1"]');
    expect((await watched())!.index).toBe((before + 1) % 16);
    await page.click('button[data-ch-layer="out"]');
    expect(await watched()).toBeNull();
    await expect(page.locator('button[data-ch-neuron="1"]')).toBeDisabled();

    await page.click('button[data-beat-tab="03-depth"]');
    for (const key of ['points', 'misses']) {
      const toggle = page.locator(`button[data-ch-show="${key}"]`);
      await expect(toggle).toHaveAttribute('aria-pressed', 'false');
      await toggle.click();
      await expect(toggle).toHaveAttribute('aria-pressed', 'true');
    }
    await page.waitForTimeout(300);
    expect(errors).toEqual([]);
  });

  test('pointing at a parcel on the map explains how the network is doing there', async ({ page }) => {
    const errors = await openBeat(page, '01-border');
    await page.evaluate(() => {
      const handle = window.__VML_CHAPTER__!;
      for (let i = 0; i < 20; i++) handle.stepOnce();
    });
    // The settled top view puts the large parcel H1 a little below and left of the map's middle.
    await page.waitForTimeout(1500);
    const canvas = page.locator('canvas').first();
    const box = (await canvas.boundingBox())!;
    await page.mouse.move(box.x + box.width * 0.47, box.y + box.height * 0.555);
    const tip = page.locator('.explain-tip');
    await expect(tip).toBeVisible();
    await expect(tip).toContainText('H1 · BELGIAN PARCEL');
    await expect(tip).toContainText('2,243 of the 6,000 survey points');
    await page.mouse.move(box.x + box.width * 0.9, box.y + box.height * 0.2);
    await expect(tip).toBeHidden();
    expect(errors).toEqual([]);
  });

  test('a new random start reruns the same shape and joins its line on the scoreboard', async ({ page }) => {
    test.setTimeout(120_000);
    const errors = await openBeat(page, '06-build');
    const result = await page.evaluate(() => {
      const handle = window.__VML_CHAPTER__!;
      handle.setHiddenLayers!([4, 4]);
      handle.setRunning(false);
      for (let i = 0; i < 200; i++) handle.stepOnce();
      handle.newRandomStart!();
      handle.setRunning(false);
      for (let i = 0; i < 200; i++) handle.stepOnce();
      return { start: handle.randomStart, step: handle.step };
    });
    expect(result).toEqual({ start: 1, step: 200 });
    const row = page.locator('[data-ch-field="scoreboard"] .toy-score-row', { hasText: '2 × 4' });
    await expect(row.locator('span').nth(5)).toHaveText('2');
    await expect(page.locator('button[data-ch-new-start]')).toContainText('NO. 2');
    expect(errors).toEqual([]);
  });
});
