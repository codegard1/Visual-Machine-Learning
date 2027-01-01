import { expect, type Browser, type Page } from '@playwright/test';
import type { WorkbenchHandle } from '../../src/bench/workbench';
import type { ViewPreset } from '../../src/scene/cameraRig';
import type { RendererStats } from '../../src/scene/types';

export interface OpenWorkbenchOptions {
  readonly bench: string;
  readonly fixture?: string;
  readonly step?: number;
  readonly view?: ViewPreset;
}

export interface WorkbenchSession {
  getStats(): Promise<RendererStats>;
  setStep(step: number): Promise<void>;
  setFixture(fixtureId: string): Promise<void>;
  setView(preset: ViewPreset): Promise<void>;
  assertNoErrors(): void;
}

/** Browsers in which the driver's start-up notices have already been drawn off. */
const warmedBrowsers = new WeakSet<Browser>();
const WARMUP_FRAMES = 8;

/**
 * Draws a few WebGL frames on a blank page before the first page under test in each browser.
 *
 * Some Chromium builds, run with the software GL driver this suite uses, log a driver performance
 * notice ("GPU stall due to ReadPixels") while presenting WebGL frames. The driver prints it four
 * times per browser process and then stays silent, so the notices land on whichever page draws
 * first: a blank page with an empty canvas gets exactly the same four. They say nothing about the
 * workbench, yet `assertNoErrors` would count them against the first test in every fresh browser,
 * and Playwright starts a fresh browser after each failed test.
 *
 * Nothing is filtered: once the driver has gone quiet, any WebGL warning on a page under test is
 * still an error. What is lost is this one notice, in such a build, even if the app caused it.
 */
async function drawOffDriverStartupNotices(page: Page): Promise<void> {
  const browser = page.context().browser();
  if (!browser || warmedBrowsers.has(browser)) return;
  warmedBrowsers.add(browser);
  const warmup = await browser.newPage();
  try {
    await warmup.evaluate(async (frames) => {
      const canvas = document.createElement('canvas');
      document.body.append(canvas);
      const gl = canvas.getContext('webgl2') ?? canvas.getContext('webgl');
      if (!gl) return;
      for (let i = 0; i < frames; i++) {
        gl.clearColor(i / frames, 0, 0, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      }
    }, WARMUP_FRAMES);
  } finally {
    await warmup.close();
  }
}

/**
 * Opens an isolated `?bench=<id>` Workbench route in headless Chromium, tracks
 * console/page errors, and waits until the scene has rendered at least 2 frames.
 */
export async function openWorkbench(
  page: Page,
  options: OpenWorkbenchOptions,
): Promise<WorkbenchSession> {
  await drawOffDriverStartupNotices(page);
  const errors: string[] = [];

  page.on('pageerror', (err) => {
    errors.push(`pageerror: ${err.message}`);
  });
  page.on('console', (msg) => {
    const type = msg.type();
    const text = msg.text();
    if (type === 'error') {
      errors.push(`console.error: ${text}`);
    } else if (type === 'warning' && /webgl|three\.webgl|context lost|shader/i.test(text)) {
      errors.push(`console.warn(webgl): ${text}`);
    }
  });

  const params = new URLSearchParams({ bench: options.bench });
  if (options.fixture !== undefined) params.set('fixture', options.fixture);
  if (options.step !== undefined) params.set('step', String(options.step));
  if (options.view !== undefined) params.set('view', options.view);

  await page.goto(`/?${params.toString()}`);
  await page.waitForSelector('#app[data-bench-ready="true"]', { timeout: 15_000 });
  await page.evaluate(
    () =>
      new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
      }),
  );

  const getHandle = () =>
    page.evaluate(() => {
      const h = (window as unknown as { __VML_BENCH__?: WorkbenchHandle }).__VML_BENCH__;
      if (!h) throw new Error('window.__VML_BENCH__ not initialized');
      return h.getStats();
    });

  return {
    getStats: getHandle,
    async setStep(step: number) {
      await page.evaluate((s) => {
        const h = (window as unknown as { __VML_BENCH__?: WorkbenchHandle }).__VML_BENCH__;
        if (!h) throw new Error('window.__VML_BENCH__ not initialized');
        h.setStep(s);
      }, step);
      await page.evaluate(
        () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())),
      );
    },
    async setFixture(fixtureId: string) {
      await page.evaluate((id) => {
        const h = (window as unknown as { __VML_BENCH__?: WorkbenchHandle }).__VML_BENCH__;
        if (!h) throw new Error('window.__VML_BENCH__ not initialized');
        h.setFixture(id);
      }, fixtureId);
      await page.evaluate(
        () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())),
      );
    },
    async setView(preset: ViewPreset) {
      await page.evaluate((p) => {
        const h = (window as unknown as { __VML_BENCH__?: WorkbenchHandle }).__VML_BENCH__;
        if (!h) throw new Error('window.__VML_BENCH__ not initialized');
        h.setView(p);
      }, preset);
      await page.evaluate(
        () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve())),
      );
    },
    assertNoErrors() {
      expect(errors, `Unexpected browser errors:\n${errors.join('\n')}`).toEqual([]);
    },
  };
}
