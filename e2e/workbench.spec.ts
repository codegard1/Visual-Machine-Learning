import { expect, test } from '@playwright/test';
import { openWorkbench } from './helpers/workbench';

test.describe('Isolated Visualization Workbench (?bench=)', () => {
  test('cad-stage renders cleanly with WebGL, switches presets cleanly, and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, { bench: 'cad-stage', view: 'iso' });
    const stats = await wb.getStats();
    expect(stats.drawCalls).toBeGreaterThan(0);
    expect(stats.geometries).toBeGreaterThan(0);

    for (const preset of ['top', 'front', 'side', 'iso'] as const) {
      await wb.setView(preset);
      const next = await wb.getStats();
      expect(next.geometries).toBe(stats.geometries);
      expect(next.textures).toBe(stats.textures);
    }

    await expect(page).toHaveScreenshot('cad-stage-iso.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('network-view renders deterministically, cleans up GPU memory on fixture switch, and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'network-view',
      fixture: 'tiny',
      step: 5,
      view: 'iso',
    });

    const baseline = await wb.getStats();
    expect(baseline.drawCalls).toBeGreaterThan(0);

    // Switch to wide and back to tiny; geometry & texture counts must return to baseline.
    await wb.setFixture('wide');
    const wideStats = await wb.getStats();
    expect(wideStats.geometries).toBeGreaterThanOrEqual(baseline.geometries);

    await wb.setFixture('tiny');
    await wb.setStep(5);
    const afterStats = await wb.getStats();
    expect(afterStats.geometries).toBe(baseline.geometries);
    expect(afterStats.textures).toBe(baseline.textures);

    await expect(page).toHaveScreenshot('network-view-tiny-step5.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('hud-sparkline renders isolated 2D canvas widget and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'hud-sparkline',
      fixture: 'smooth-decay',
      step: 10,
      view: 'iso',
    });

    await expect(page).toHaveScreenshot('hud-sparkline-step10.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('loss-surface renders Wave 1 surface + trails, cleans GPU memory on switch, and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'loss-surface',
      fixture: 'quadratic',
      step: 25,
      view: 'iso',
    });

    const baseline = await wb.getStats();
    expect(baseline.drawCalls).toBeGreaterThan(0);

    await wb.setFixture('rosenbrock');
    await wb.setStep(25);
    await wb.setFixture('quadratic');
    await wb.setStep(25);
    const afterStats = await wb.getStats();
    expect(afterStats.geometries).toBe(baseline.geometries);
    expect(afterStats.textures).toBe(baseline.textures);

    await expect(page).toHaveScreenshot('loss-surface-quadratic-step25.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('point-cloud renders Wave 1 clusters + ellipsoids, cleans GPU memory on switch, and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'point-cloud',
      fixture: 'gmm-clusters',
      step: 12,
      view: 'iso',
    });

    const baseline = await wb.getStats();
    expect(baseline.drawCalls).toBeGreaterThan(0);

    await wb.setFixture('blobs');
    await wb.setStep(12);
    await wb.setFixture('pca-3d');
    await wb.setStep(12);
    await wb.setFixture('gmm-clusters');
    await wb.setStep(12);
    const afterStats = await wb.getStats();
    expect(afterStats.geometries).toBe(baseline.geometries);
    expect(afterStats.textures).toBe(baseline.textures);

    await expect(page).toHaveScreenshot('point-cloud-gmm-step12.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('attention-arc renders causal token arcs + pulses and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'attention-arc',
      step: 4,
      view: 'iso',
    });

    const stats = await wb.getStats();
    expect(stats.drawCalls).toBeGreaterThan(0);

    await expect(page).toHaveScreenshot('attention-arc-step4.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('matrix-heatmap renders 3D tiles, cleans GPU memory on switch, and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'matrix-heatmap',
      fixture: 'confusion',
      step: 10,
      view: 'iso',
    });

    const baseline = await wb.getStats();
    expect(baseline.drawCalls).toBeGreaterThan(0);

    await wb.setFixture('attention');
    await wb.setStep(4);
    await wb.setFixture('confusion');
    await wb.setStep(10);
    const afterStats = await wb.getStats();
    expect(afterStats.geometries).toBe(baseline.geometries);
    expect(afterStats.textures).toBe(baseline.textures);

    await expect(page).toHaveScreenshot('matrix-heatmap-confusion-step10.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('gridworld renders value bars, policy arrows, and agent path, and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'gridworld',
      step: 14,
      view: 'iso',
    });

    const stats = await wb.getStats();
    expect(stats.drawCalls).toBeGreaterThan(0);

    await expect(page).toHaveScreenshot('gridworld-step14.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });

  test('hud-widgets renders modular CAD widgets, handles interactions, and matches golden screenshot', async ({
    page,
  }) => {
    const wb = await openWorkbench(page, {
      bench: 'hud-widgets',
      step: 10,
      view: 'iso',
    });

    await expect(page.locator('button[data-algo-id="gd-optimizers"]')).toHaveClass(/active/);
    await page.click('button[data-algo-id="char-mlp"]');
    await expect(page.locator('button[data-algo-id="char-mlp"]')).toHaveClass(/active/);
    await page.click('button[data-algo-id="gd-optimizers"]');
    await expect(page.locator('button[data-algo-id="gd-optimizers"]')).toHaveClass(/active/);

    await expect(page).toHaveScreenshot('hud-widgets-step10.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });
});
