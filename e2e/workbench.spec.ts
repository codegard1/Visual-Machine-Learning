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

    // A texture counts from the first frame it is drawn in, and the X axis label is off screen in
    // the ISO view the stage opens in. One pass over the presets draws every label once; a leak on
    // a preset change would keep growing on the second pass.
    const presets = ['top', 'front', 'side', 'iso'] as const;
    for (const preset of presets) await wb.setView(preset);
    const settled = await wb.getStats();
    expect(settled.geometries).toBe(stats.geometries);
    // The stage has three axis labels, so first draws can add at most that many.
    expect(settled.textures - stats.textures).toBeGreaterThanOrEqual(0);
    expect(settled.textures - stats.textures).toBeLessThanOrEqual(3);

    for (const preset of presets) {
      await wb.setView(preset);
      const next = await wb.getStats();
      expect(next.geometries).toBe(settled.geometries);
      expect(next.textures).toBe(settled.textures);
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

    const picker = page.locator('.algo-picker');
    const pipelineTab = picker.locator('button[data-picker-mode="pipeline"]');
    const sandboxTab = picker.locator('button[data-picker-mode="sandbox"]');
    const charMlp = picker.locator('button[data-algo-id="char-mlp"]');
    const gdOptimizers = picker.locator('button[data-algo-id="gd-optimizers"]');
    const description = picker.locator('.algo-desc');

    // The fixture opens on a sandbox model, so the picker opens on its SANDBOX tab and the
    // pipeline models sit behind the other tab.
    await expect(gdOptimizers).toHaveClass(/active/);
    await expect(sandboxTab).toHaveClass(/active/);
    await expect(pipelineTab).not.toHaveClass(/active/);
    await expect(charMlp).toBeHidden();
    await expect(description).toContainText('Compare SGD');

    // Browsing to the other tab shows its models without changing the selection.
    await pipelineTab.click();
    await expect(pipelineTab).toHaveClass(/active/);
    await expect(sandboxTab).not.toHaveClass(/active/);
    await expect(charMlp).toBeVisible();
    await expect(gdOptimizers).toBeHidden();
    await expect(description).toContainText('Compare SGD');

    // Selecting a pipeline model keeps the picker on that tab and swaps the parameter form.
    await charMlp.click();
    await expect(charMlp).toHaveClass(/active/);
    await expect(pipelineTab).toHaveClass(/active/);
    await expect(description).toContainText('3-char context');
    await expect(page.locator('[data-param-key="hidden"]')).toBeVisible();
    await expect(page.locator('[data-param-key="surface"]')).toHaveCount(0);

    // And back, so the screenshot below is of the state the fixture opens in.
    await sandboxTab.click();
    await expect(charMlp).toBeHidden();
    await gdOptimizers.click();
    await expect(gdOptimizers).toHaveClass(/active/);
    await expect(sandboxTab).toHaveClass(/active/);
    await expect(page.locator('[data-param-key="surface"]')).toBeVisible();
    await expect(page.locator('[data-param-key="hidden"]')).toHaveCount(0);

    await expect(page).toHaveScreenshot('hud-widgets-step10.png', {
      maxDiffPixelRatio: 0.01,
      mask: [page.locator('[data-stat="fps"]')],
    });
    wb.assertNoErrors();
  });
});
