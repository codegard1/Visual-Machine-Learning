import { expect, test, type Page } from '@playwright/test';
import type { ChapterHandle } from '../src/chapters/types';

declare global {
  interface Window {
    __VML_CHAPTER__?: ChapterHandle;
  }
}

/** Opens Chapter 05 on a beat and waits for its programmatic handle. */
async function openBeat(page: Page, beat: string): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(String(error)));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });
  await page.goto(`/?chapter=5&beat=${beat}`);
  await page.waitForFunction(
    () => window.__VML_CHAPTER__?.chapterId === '05' && window.__VML_CHAPTER__.chapterReady,
  );
  return errors;
}

const state = (page: Page) => page.evaluate(() => window.__VML_CHAPTER__!.convState!);

test.describe('Chapter 05: AlexNet and the sliding window', () => {
  test('the sliding kernels read both halves from left-half pictures, and the dense network does not', async ({ page }) => {
    test.setTimeout(120_000);
    const errors = await openBeat(page, '03-kernels');
    await expect(page.locator('button[data-ch-conv-model="conv"]')).toHaveClass(/active/);
    expect(await state(page)).toMatchObject({ model: 'conv', trainRegion: 'left', step: 0, weightCount: 184 });

    await page.click('button[data-chapter-action="play"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.step === 160, null, { timeout: 60_000 });
    await expect(page.locator('button[data-chapter-action="play"]')).toHaveText('RUN');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('a half in which it never saw a stroke');
    const kernels = await state(page);
    // 108 of 120 is the 90% the beat text says both scores pass.
    expect(kernels.leftRight).toBeGreaterThanOrEqual(108);
    expect(kernels.rightRight).toBeGreaterThanOrEqual(108);
    await expect(page.locator('button[data-chapter-action="next-beat"]')).toHaveClass(/is-ready/);

    // The same pictures and the same number of steps for the dense network.
    await page.click('button[data-ch-conv-model="dense"]');
    expect(await state(page)).toMatchObject({ model: 'dense', step: 0, weightCount: 8356 });
    await page.click('button[data-chapter-action="play"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.step === 160, null, { timeout: 60_000 });
    const dense = await state(page);
    expect(dense.trainRight).toBeGreaterThanOrEqual(228);
    expect(dense.leftRight).toBeLessThan(78);
    // A guess gets 30 of 120.
    expect(dense.rightRight).toBeLessThan(36);
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('from the half it never saw');
    expect(errors).toEqual([]);
  });

  test('pointing at a picture on the wall shows the network’s answer for it', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 720 });
    const errors = await openBeat(page, '01-position');
    const box = (await page.locator('canvas').first().boundingBox())!;
    const tip = page.locator('.explain-tip');

    // Sweep the pointer across the stage until it is over a picture: any picture will do.
    let found = false;
    for (let row = 0.25; row <= 0.5 && !found; row += 0.05) {
      for (let col = 0.35; col <= 0.7 && !found; col += 0.02) {
        await page.mouse.move(box.x + box.width * col, box.y + box.height * row);
        found = await tip.isVisible();
      }
    }
    expect(found).toBe(true);
    await expect(tip).toContainText(/A (upright|level|rising|falling) stroke in the (left|right) half/);
    await expect(tip).toContainText(/The network says (upright|level|rising|falling), with \d+% of its four answers\. (Correct|Wrong)\./);

    // Off the wall the tooltip goes away.
    await page.mouse.move(box.x + box.width * 0.97, box.y + box.height * 0.5);
    await expect(tip).toBeHidden();
    expect(errors).toEqual([]);
  });

  test('the hand sweep fills the map, and another kernel starts it over', async ({ page }) => {
    test.setTimeout(60_000);
    const errors = await openBeat(page, '02-window');
    await expect(page.locator('[data-ch-field="convPosition"]')).toHaveText('POSITION 0 / 144');
    await page.click('button[data-chapter-action="step"]');
    await expect(page.locator('[data-ch-field="convPosition"]')).toHaveText('POSITION 1 / 144');
    await expect(page.locator('[data-ch-field="convTotal"]')).toHaveText('TOTAL −1.00');

    await page.click('button[data-chapter-action="play"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.step === 144, null, { timeout: 30_000 });
    await expect(page.locator('button[data-chapter-action="play"]')).toHaveText('RUN');
    await expect(page.locator('[data-ch-field="convPeak"]')).toHaveText('LARGEST 5.00');

    await page.click('button[data-ch-conv-kernel="2"]');
    expect(await state(page)).toMatchObject({ sweepKind: 2, sweepDone: 0 });
    await page.evaluate(() => {
      for (let i = 0; i < 144; i++) window.__VML_CHAPTER__!.stepOnce();
    });
    await expect(page.locator('[data-ch-field="convPeak"]')).toHaveText('LARGEST 1.50');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('This picture has no such stroke in it.');
    expect(errors).toEqual([]);
  });

  test('neighbours: the PICTURE buttons change the question, and training settles every match', async ({ page }) => {
    test.setTimeout(90_000);
    const errors = await openBeat(page, '04-neighbours');
    await expect(page.locator('[data-ch-field="convByPixels"]')).toHaveText('BY PIXELS 19 / 60');
    await page.click('button[data-ch-conv-query="1"]');
    await page.click('button[data-ch-conv-query="1"]');
    expect((await state(page)).query).toBe(2);
    await page.click('button[data-ch-conv-query="-1"]');
    expect((await state(page)).query).toBe(1);

    await page.click('button[data-chapter-action="play"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.step === 160, null, { timeout: 60_000 });
    const trained = await state(page);
    expect(trained.pixelSameKind).toBe(19);
    expect(trained.featureSameKind).toBeGreaterThanOrEqual(57);
    expect(errors).toEqual([]);
  });

  test('AlexNet: STEP walks the layers, ISO shows them in depth, and the stage gives back what it took', async ({ page }) => {
    const errors = await openBeat(page, '05-alexnet');
    await expect(page.locator('[data-ch-field="convLayer"]')).toHaveText('154,587 NUMBERS · NO WEIGHTS');
    for (let layer = 1; layer <= 8; layer++) await page.click('button[data-chapter-action="step"]');
    expect((await state(page)).layer).toBe(8);
    await expect(page.locator('button[data-ch-conv-layer="8"]')).toHaveClass(/active/);
    await expect(page.locator('button[data-ch-conv-layer="0"]')).not.toHaveClass(/active/);
    await expect(page.locator('[data-ch-field="convLayer"]')).toHaveText('OUTPUT · 4,097,000 OF 60,965,224');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('hold 3.8% of the 60,965,224 weights');
    await page.click('button[data-ch-conv-layer="1"]');
    await expect(page.locator('[data-ch-field="convLayer"]')).toHaveText('CONV 1 · 34,944 OF 60,965,224');

    await page.evaluate(() => window.__VML_CHAPTER__!.setView('iso'));
    await page.waitForTimeout(600);

    // Resource counts are compared between two visits to the same beat in the same view, after
    // every other drawing of the chapter has been on the stage once.
    const visit = async (beat: string): Promise<void> => {
      await page.click(`button[data-beat-tab="${beat}"]`);
      await page.waitForTimeout(400);
    };
    for (const beat of ['01-position', '02-window', '03-kernels', '04-neighbours', '05-alexnet']) await visit(beat);
    const before = await page.evaluate(() => window.__VML_CHAPTER__!.getStats());
    for (const beat of ['01-position', '02-window', '03-kernels', '04-neighbours', '05-alexnet']) await visit(beat);
    const after = await page.evaluate(() => window.__VML_CHAPTER__!.getStats());
    expect(after.geometries).toBe(before.geometries);
    expect(after.textures).toBe(before.textures);
    expect(errors).toEqual([]);
  });
});
