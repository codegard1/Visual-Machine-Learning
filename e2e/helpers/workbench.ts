import { expect, type Page } from '@playwright/test';
import type { WorkbenchHandle } from '../../src/bench/workbench';
import { drawOffDriverStartupNotices } from './driverNotices';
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
