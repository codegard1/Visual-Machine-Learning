import { expect, test, type Page } from '@playwright/test';
import type { ChapterHandle } from '../src/chapters/types';
import type { WorkstationHandle } from '../src/workstation';

declare global {
  interface Window {
    __VML_CHAPTER__?: ChapterHandle;
    __VML_WORKSTATION__?: WorkstationHandle;
  }
}

/** The CAD Lab's code: a source module under the dev server, a hashed chunk in a production build. */
const LAB_CODE = /\/(src\/workstation\.ts|assets\/workstation-[\w-]+\.js)(\?|$)/;
/** Scene views that only the CAD Lab and the workbench draw. */
const LAB_ONLY_VIEWS = /\/src\/scene\/(pointCloudView|lossSurfaceView|gridWorldView|matrixHeatmapView)\.ts/;

function recordRequests(page: Page): string[] {
  const urls: string[] = [];
  page.on('request', (request) => urls.push(request.url()));
  return urls;
}

test.describe('The CAD Lab is fetched only when it is opened', () => {
  test('the Monograph loads without the Lab, pointing at CAD LAB fetches it, clicking opens it', async ({ page }) => {
    const urls = recordRequests(page);
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(String(error)));

    await page.goto('/');
    await page.waitForFunction(() => window.__VML_CHAPTER__ !== undefined);
    await page.waitForLoadState('networkidle');
    expect(urls.filter((url) => LAB_CODE.test(url))).toEqual([]);
    expect(urls.filter((url) => LAB_ONLY_VIEWS.test(url))).toEqual([]);

    // Pointing at the button starts the fetch but does not leave the book.
    const labRequest = page.waitForRequest((request) => LAB_CODE.test(request.url()));
    await page.locator('button[data-chapter-action="open-lab"]').hover();
    await labRequest;
    expect(await page.evaluate(() => window.__VML_WORKSTATION__)).toBeUndefined();
    expect(await page.evaluate(() => window.__VML_CHAPTER__?.chapterId)).toBe('01');
    await expect(page.locator('.mode-notice')).toHaveCount(0);

    await page.locator('button[data-chapter-action="open-lab"]').click();
    await page.waitForFunction(() => window.__VML_WORKSTATION__ !== undefined, null, { timeout: 15_000 });
    expect(await page.evaluate(() => window.__VML_CHAPTER__)).toBeUndefined();
    expect(page.url()).toContain('lab=1');
    await expect(page.locator('.mode-notice')).toHaveCount(0);

    // And back: the book is part of the page's own code, so it returns at once.
    await page.locator('button[data-action="open-monograph"]').click();
    expect(await page.evaluate(() => window.__VML_CHAPTER__?.chapterId)).toBe('01');
    expect(await page.evaluate(() => window.__VML_WORKSTATION__)).toBeUndefined();
    expect(errors).toEqual([]);
  });

  test('a slow connection sees a loading notice until the Lab arrives', async ({ page }) => {
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route(LAB_CODE, async (route) => {
      await held;
      await route.continue();
    });
    await page.goto('/?lab=1');

    const notice = page.locator('.mode-notice');
    await expect(notice.locator('h2')).toHaveText('LOADING THE CAD LAB…');
    expect(await page.evaluate(() => window.__VML_WORKSTATION__)).toBeUndefined();

    release();
    await page.waitForFunction(() => window.__VML_WORKSTATION__ !== undefined, null, { timeout: 15_000 });
    await expect(notice).toHaveCount(0);
  });

  test('the reader can go back to the book instead of waiting, and the Lab then stays closed', async ({ page }) => {
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route(LAB_CODE, async (route) => {
      await held;
      await route.continue();
    });
    await page.goto('/?chapter=3');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '03');

    await page.locator('button[data-chapter-action="open-lab"]').click();
    const notice = page.locator('.mode-notice');
    await expect(notice.locator('h2')).toHaveText('LOADING THE CAD LAB…');
    await notice.locator('button[data-mode-notice="back"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '03');
    await expect(notice).toHaveCount(0);

    // The code arriving late must not pull the reader out of the book.
    const arrived = page.waitForResponse((response) => LAB_CODE.test(response.url()));
    release();
    await arrived;
    await page.waitForTimeout(500);
    expect(await page.evaluate(() => window.__VML_WORKSTATION__)).toBeUndefined();
    expect(await page.evaluate(() => window.__VML_CHAPTER__?.chapterId)).toBe('03');
  });

  test('says so when the Lab cannot be fetched, and leads back to the book', async ({ page }) => {
    await page.route(LAB_CODE, (route) => route.abort());
    await page.goto('/?chapter=2');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '02');

    await page.locator('button[data-chapter-action="open-lab"]').click();
    const notice = page.locator('.mode-notice');
    await expect(notice.locator('h2')).toHaveText('THE CAD LAB COULD NOT BE LOADED');
    expect(await page.evaluate(() => window.__VML_WORKSTATION__)).toBeUndefined();

    await notice.locator('button[data-mode-notice="back"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '02');
    await expect(notice).toHaveCount(0);
    expect(page.url()).toContain('chapter=02');
  });
});

/** The code of Chapters 02 onwards: source modules under the dev server, chunks in a build. */
const CHAPTER_CODE = /\/(src\/chapters\/ch0[2-9]\w+\/\w+(Chapter|Engine|View)\.ts|assets\/\w+Chapter-[\w-]+\.js)(\?|$)/;

test.describe('Chapters 02 onwards are fetched only when they are opened', () => {
  test('the book opens on Chapter 01 alone, and a tab brings in its own chapter', async ({ page }) => {
    const urls = recordRequests(page);
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(String(error)));
    await page.goto('/');
    await page.waitForFunction(() => window.__VML_CHAPTER__ !== undefined);
    await page.waitForLoadState('networkidle');
    expect(urls.filter((url) => CHAPTER_CODE.test(url))).toEqual([]);

    await page.locator('button[data-chapter-tab="03"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '03' && window.__VML_CHAPTER__.chapterReady);
    const fetched = urls.filter((url) => CHAPTER_CODE.test(url));
    expect(fetched.length).toBeGreaterThan(0);
    expect(fetched.filter((url) => !/ch03|backprop/i.test(url))).toEqual([]);
    expect(errors).toEqual([]);
  });

  test('the text is there while the stage loads, and a failure says so without trapping the reader', async ({ page }) => {
    await page.route(CHAPTER_CODE, (route) => route.abort());
    await page.goto('/?chapter=2');
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '02');
    await expect(page.locator('[data-ch-field="title"]')).not.toBeEmpty();
    await expect(page.locator('[data-ch-field="liveHint"]')).toContainText('did not arrive');
    await expect(page.locator('button[data-ch-pending="reload"]')).toBeVisible();

    await page.locator('button[data-chapter-action="prev-beat"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '01' && window.__VML_CHAPTER__.chapterReady);

    await page.unroute(CHAPTER_CODE);
    await page.reload();
    await page.locator('button[data-chapter-tab="02"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__?.chapterId === '02' && window.__VML_CHAPTER__.chapterReady);
  });
});
