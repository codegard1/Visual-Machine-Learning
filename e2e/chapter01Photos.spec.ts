import { expect, test, type Page } from '@playwright/test';
import type { ChapterHandle } from '../src/chapters/types';
import { encodePhotoSet } from '../src/datasets/photoSet';
import { makeTestPhotoSet } from '../src/datasets/photoSetTestKit';

declare global {
  interface Window {
    __VML_CHAPTER__?: ChapterHandle;
  }
}

const DATASET_URL = '**/api/datasets/cats-dogs-16';

/**
 * The real photographs are not in the repository, so the browser is handed a made-up set of
 * 200 training photos whose class is an XOR of two pixels: one neuron cannot sort it, a
 * hidden layer can.
 */
function madeUpPhotoSet(): string {
  const set = makeTestPhotoSet({ kind: 'xor' });
  return JSON.stringify({ dataset: { ...encodePhotoSet(set), id: 'cats-dogs-16' } });
}

/** Opens the photo beat and waits until the photo set has arrived or been found missing. */
async function openPhotoBeat(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(String(error)));
  await page.goto('/?chapter=1&beat=05-photos');
  await page.waitForFunction(() => {
    const status = window.__VML_CHAPTER__?.photoSetStatus;
    return status !== undefined && status !== 'idle' && status !== 'loading';
  });
  return errors;
}

test.describe('Chapter 01: the perceptron on photographs', () => {
  test('one neuron runs out its budget with photos still wrong, then a hidden layer sorts them', async ({ page }) => {
    test.setTimeout(120_000);
    await page.route(DATASET_URL, (route) =>
      route.fulfill({ status: 200, contentType: 'application/json', body: madeUpPhotoSet() }),
    );
    const errors = await openPhotoBeat(page);

    expect(await page.evaluate(() => window.__VML_CHAPTER__!.photoSetStatus)).toBe('ready');
    await expect(page.locator('button[data-beat-tab="05-photos"]')).toHaveClass(/active/);
    await expect(page.locator('[data-ch-field="photoWrong"]')).toHaveText('WRONG NOW 100 / 200');
    await expect(page.locator('button[data-ch-photo-model="perceptron"]')).toHaveClass(/active/);

    await page.click('button[data-chapter-action="play"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.step === 240, null, { timeout: 60_000 });
    await expect(page.locator('button[data-chapter-action="play"]')).toHaveText('RUN');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('6,000 photos shown');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('of 200 are still on the wrong side');
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.errorCount)).toBeGreaterThanOrEqual(50);
    await expect(page.locator('button[data-chapter-action="next-beat"]')).not.toHaveClass(/is-ready/);

    // Choosing the hidden layer starts it training by itself.
    await page.click('button[data-ch-photo-model="hidden"]');
    await page.waitForFunction(
      () => {
        const handle = window.__VML_CHAPTER__!;
        return handle.photoModel === 'hidden' && handle.step > 0 && handle.errorCount === 0;
      },
      null,
      { timeout: 60_000 },
    );
    await expect(page.locator('[data-ch-field="photoWrong"]')).toHaveText('WRONG NOW 0 / 200');
    await expect(page.locator('button[data-chapter-action="play"]')).toHaveText('RUN');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('All 200 photos are on the right side');
    await expect(page.locator('button[data-chapter-action="next-beat"]')).toHaveClass(/is-ready/);
    expect(errors).toEqual([]);
  });

  test('pointing at a photo on the wall explains its score', async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.route(DATASET_URL, (route) =>
      route.fulfill({ status: 200, contentType: 'application/json', body: madeUpPhotoSet() }),
    );
    const errors = await openPhotoBeat(page);
    const box = (await page.locator('canvas').first().boundingBox())!;
    const tip = page.locator('.explain-tip');

    // Sweep the pointer across the stage until it is over a photo: the wall's place on screen
    // depends on the viewport, and any photo will do.
    let found = false;
    for (let row = 0.15; row <= 0.6 && !found; row += 0.05) {
      for (let col = 0.3; col <= 0.8 && !found; col += 0.02) {
        await page.mouse.move(box.x + box.width * col, box.y + box.height * row);
        found = await tip.isVisible();
      }
    }
    expect(found).toBe(true);
    await expect(tip).toContainText(/PHOTO \d+ OF 200 · A (CAT|DOG)/);
    await expect(tip).toContainText('so the model says CAT');

    // Off the wall the tooltip goes away.
    await page.mouse.move(box.x + box.width * 0.97, box.y + box.height * 0.5);
    await expect(tip).toBeHidden();
    expect(errors).toEqual([]);
  });

  test('says so when the photo set is not installed and leaves the rest of the book usable', async ({ page }) => {
    await page.route(DATASET_URL, (route) =>
      route.fulfill({ status: 404, contentType: 'application/json', body: '{"error":"not installed"}' }),
    );
    const errors = await openPhotoBeat(page);

    expect(await page.evaluate(() => window.__VML_CHAPTER__!.photoSetStatus)).toBe('missing');
    await expect(page.locator('[data-ch-field="photoStatus"]')).toContainText('PHOTO SET NOT INSTALLED');
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('not installed on this server');
    await expect(page.locator('button[data-ch-photo-model="hidden"]')).toHaveCount(0);

    // RUN has nothing to train and stops at once.
    await page.click('button[data-chapter-action="play"]');
    await expect(page.locator('button[data-chapter-action="play"]')).toHaveText('RUN');

    await expect(page.locator('button[data-chapter-action="next-beat"]')).toHaveClass(/is-ready/);
    await page.click('button[data-chapter-action="next-beat"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '02');
    await page.click('button[data-chapter-tab="01"]');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.activeBeatId === '01-linear');
    expect(errors).toEqual([]);
  });
});
