import type { Browser, Page } from '@playwright/test';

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
 * app, yet a spec that treats WebGL warnings as errors would count them against the first test in
 * every fresh browser, and Playwright starts a fresh browser after each failed test.
 *
 * Nothing is filtered: once the driver has gone quiet, any WebGL warning on a page under test is
 * still an error. What is lost is this one notice, in such a build, even if the app caused it.
 */
export async function drawOffDriverStartupNotices(page: Page): Promise<void> {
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
