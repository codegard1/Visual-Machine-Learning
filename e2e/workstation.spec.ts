import * as fs from 'node:fs/promises';
import { expect, test, type Page } from '@playwright/test';
import type { WorkstationHandle } from '../src/workstation';
import { drawOffDriverStartupNotices } from './helpers/driverNotices';

declare global {
  interface Window {
    __VML_WORKSTATION__?: WorkstationHandle;
  }
}

interface ConsoleIssues {
  pageErrors: string[];
  consoleErrors: string[];
  webglWarnings: string[];
}

function attachIssueListeners(page: Page): ConsoleIssues {
  const issues: ConsoleIssues = {
    pageErrors: [],
    consoleErrors: [],
    webglWarnings: [],
  };

  page.on('pageerror', (err) => {
    issues.pageErrors.push(err.message);
  });

  page.on('console', (msg) => {
    const text = msg.text();
    if (msg.type() === 'error') {
      issues.consoleErrors.push(text);
    } else if (
      msg.type() === 'warning' &&
      (/webgl|three\.js|shader|framebuffer/i.test(text))
    ) {
      issues.webglWarnings.push(text);
    }
  });

  return issues;
}

async function waitForWorkstationReady(
  page: Page,
  issues?: ConsoleIssues,
): Promise<void> {
  try {
    await page.waitForFunction(
      () => window.__VML_WORKSTATION__ !== undefined,
      null,
      { timeout: 10_000 },
    );
  } catch (err) {
    throw new Error(
      `Workstation did not initialize (${err instanceof Error ? err.message : String(err)}). ` +
        `pageErrors=${JSON.stringify(issues?.pageErrors ?? [])}, ` +
        `consoleErrors=${JSON.stringify(issues?.consoleErrors ?? [])}`,
    );
  }
  await page.evaluate(async () => {
    await document.fonts.ready;
    await new Promise<void>((resolve) => {
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
    });
  });
}

async function waitTwoFrames(page: Page): Promise<void> {
  await page.evaluate(
    () =>
      new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
      }),
  );
}

test.describe('Multi-Algorithm Workstation Visual Regression & E2E', () => {
  test.beforeEach(async ({ page }) => {
    await drawOffDriverStartupNotices(page);
  });

  test('renders deterministic golden frames for Wave 0 and Wave 1 algorithms', async ({
    page,
  }) => {
    const cases = [
      {
        url: '/?algo=char-mlp&paused=1&step=5',
        expectedAlgo: 'char-mlp',
        expectedStep: '000005',
        snapshot: 'workstation-char-mlp-step5.png',
        expectedCompareCards: 0,
      },
      {
        url: '/?algo=gradient-optimizers&paused=1&step=15',
        expectedAlgo: 'gradient-optimizers',
        expectedStep: '000015',
        snapshot: 'workstation-optimizers-step15.png',
        expectedCompareCards: 4,
      },
      {
        url: '/?algo=logistic-softmax&paused=1&step=15',
        expectedAlgo: 'logistic-softmax',
        expectedStep: '000015',
        snapshot: 'workstation-logistic-step15.png',
        expectedCompareCards: 0,
      },
      {
        url: '/?algo=kmeans-gmm&paused=1&step=8',
        expectedAlgo: 'kmeans-gmm',
        expectedStep: '000008',
        snapshot: 'workstation-kmeans-step8.png',
        expectedCompareCards: 0,
      },
      {
        url: '/?algo=pca-svd&paused=1&step=6',
        expectedAlgo: 'pca-svd',
        expectedStep: '000006',
        snapshot: 'workstation-pca-step6.png',
        expectedCompareCards: 0,
      },
    ];

    const issues = attachIssueListeners(page);

    for (const c of cases) {
      await page.goto(c.url);
      await waitForWorkstationReady(page, issues);

      const handleAlgo = await page.evaluate(
        () => window.__VML_WORKSTATION__?.activeAlgorithmId,
      );
      expect(handleAlgo).toBe(c.expectedAlgo);
      await expect(page.locator('[data-field="step"]')).toHaveText(c.expectedStep);

      if (c.expectedCompareCards > 0) {
        await expect(page.locator('.compare-card')).toHaveCount(c.expectedCompareCards);
      }

      await expect(page).toHaveScreenshot(c.snapshot, {
        maxDiffPixelRatio: 0.02,
        mask: [
          page.locator('.run-scrubber'),
          page.locator('[data-field="sps"]'),
        ],
      });
    }

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.webglWarnings).toEqual([]);
  });

  test('switches algorithms across Waves 0-4 and toggles bloom without GPU resource leaks', async ({
    page,
  }) => {
    const issues = attachIssueListeners(page);
    await page.goto('/?algo=char-mlp&paused=1&step=3');
    await waitForWorkstationReady(page, issues);

    const getStats = () => page.evaluate(() => window.__VML_WORKSTATION__!.getStats());
    const bloomBtn = page.locator('button[data-toggle="bloom"]');
    const compareBtn = page.locator('button[data-action="compare"]');

    /** Visits Waves 1, 3 and 4, toggles bloom and compare, and returns to the opening model. */
    const tour = async (): Promise<void> => {
      for (const algoId of ['gradient-optimizers', 'tiny-transformer', 'gridworld-rl']) {
        await page.evaluate((id) => {
          window.__VML_WORKSTATION__!.selectAlgorithm(id);
          window.__VML_WORKSTATION__!.stepOnce();
        }, algoId);
        await waitTwoFrames(page);
        const currentAlgo = await page.evaluate(
          () => window.__VML_WORKSTATION__!.activeAlgorithmId,
        );
        expect(currentAlgo).toBe(algoId);
      }

      // Toggle BLOOM on -> render -> toggle off (disposes EffectComposer targets)
      await bloomBtn.click();
      await expect(bloomBtn).toHaveClass(/\bactive\b/);
      await waitTwoFrames(page);

      await bloomBtn.click();
      await expect(bloomBtn).not.toHaveClass(/\bactive\b/);
      await waitTwoFrames(page);

      // Toggle Compare Mode on -> off
      await compareBtn.click();
      await expect(compareBtn).toHaveClass(/\bactive\b/);
      await expect(page.locator('.compare-panel')).toBeVisible();
      await compareBtn.click();
      await expect(page.locator('.compare-panel')).toBeHidden();

      // Return to the opening algorithm and bring its step count back to 3
      await page.evaluate(() => {
        const ws = window.__VML_WORKSTATION__!;
        ws.selectAlgorithm('char-mlp');
        for (let i = 0; i < 3; i += 1) ws.stepOnce();
      });
      await waitTwoFrames(page);
    };

    const fresh = await getStats();
    expect(fresh.geometries).toBeGreaterThan(0);

    // A texture counts from the first frame it is drawn in. A freshly loaded page has never drawn
    // the X axis label, which the camera passes on its way between models, so the first tour may
    // add first draws of labels that already exist: at most the three axis labels.
    await tour();
    const baseline = await getStats();
    expect(baseline.geometries).toBeLessThanOrEqual(fresh.geometries);
    expect(baseline.textures).toBeLessThanOrEqual(fresh.textures + 3);

    // From then on nothing may grow: a leak on any switch or toggle shows on the second tour.
    await tour();
    const afterReturn = await getStats();
    expect(afterReturn.geometries).toBeLessThanOrEqual(baseline.geometries);
    expect(afterReturn.textures).toBeLessThanOrEqual(baseline.textures);

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.webglWarnings).toEqual([]);
  });

  test('fits every parameter label beside its control, for every model and every option', async ({
    page,
  }) => {
    const issues = attachIssueListeners(page);
    await page.goto('/?algo=char-mlp&paused=1&step=1');
    await waitForWorkstationReady(page);

    /**
     * Every fault in the parameter panel as it stands: a label whose text leaves its own box or
     * shares pixels with a control in its row, and a control squeezed too narrow or out of the panel.
     */
    const auditPanel = (): Promise<{ labels: string[]; problems: string[] }> =>
      page.evaluate(() => {
        const MIN_CONTROL_PX = 60;
        const form = document.querySelector('.hyperparam-fields');
        if (!form) return { labels: [], problems: ['the parameter panel is missing'] };
        const panel = form.getBoundingClientRect();
        const labels: string[] = [];
        const problems: string[] = [];
        for (const row of form.children) {
          const label = row.querySelector(':scope > span');
          if (!label) continue;
          const name = label.textContent ?? '';
          labels.push(name);
          const range = document.createRange();
          range.selectNodeContents(label);
          const text = range.getBoundingClientRect();
          const box = label.getBoundingClientRect();
          if (text.width === 0) problems.push(`"${name}" is not drawn`);
          if (text.right > box.right + 0.5 || text.left < box.left - 0.5) {
            problems.push(`"${name}" runs ${Math.round(text.right - box.right)}px past its column`);
          }
          for (const control of row.querySelectorAll('input, select, button, output')) {
            const c = control.getBoundingClientRect();
            const tag = control.tagName.toLowerCase();
            const shares =
              text.right > c.left + 0.5 &&
              text.left < c.right - 0.5 &&
              text.bottom > c.top + 0.5 &&
              text.top < c.bottom - 0.5;
            if (shares) problems.push(`"${name}" runs under its ${tag}`);
            if (c.left < panel.left - 0.5 || c.right > panel.right + 0.5) {
              problems.push(`the ${tag} of "${name}" leaves the panel`);
            }
            if (tag !== 'output' && c.width < MIN_CONTROL_PX) {
              problems.push(`the ${tag} of "${name}" is only ${Math.round(c.width)}px wide`);
            }
          }
        }
        return { labels, problems };
      });

    const ids = await page.evaluate(() => window.__VML_WORKSTATION__!.algorithmIds);
    expect(ids.length).toBeGreaterThanOrEqual(14);

    const seen = new Set<string>();
    const problems: string[] = [];
    const record = async (where: string): Promise<void> => {
      await waitTwoFrames(page);
      const result = await auditPanel();
      for (const name of result.labels) seen.add(name);
      for (const problem of result.problems) problems.push(`${where}: ${problem}`);
    };

    for (const id of ids) {
      await page.evaluate((algoId) => window.__VML_WORKSTATION__!.selectAlgorithm(algoId), id);
      await record(id);

      // A select can change which parameters the model has, so try each of its options.
      const selects = await page.evaluate(() =>
        Array.from(
          document.querySelectorAll<HTMLSelectElement>('.hyperparam-fields select:not(:disabled)'),
          (s) => ({ key: s.dataset.paramKey ?? '', values: Array.from(s.options, (o) => o.value) }),
        ),
      );
      for (const { key, values } of selects) {
        for (const value of values) {
          const select = page.locator(`.hyperparam-fields select[data-param-key="${key}"]`);
          if ((await select.count()) === 0 || (await select.isDisabled())) continue;
          await select.selectOption(value);
          await record(`${id}, ${key} = ${value}`);
        }
      }
    }

    expect(problems).toEqual([]);
    // The audit has to have looked at something: the Lab's models name about thirty parameters.
    expect(seen.size).toBeGreaterThanOrEqual(25);
    for (const name of ['Initialization', 'Covariance regularization', 'Regularization C']) {
      expect(seen).toContain(name);
    }

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.webglWarnings).toEqual([]);
  });

  test('persists checkpoints to SQLite, scrubs, exports JSON, reloads, imports, and restores algorithm', async ({
    page,
  }, testInfo) => {
    const issues = attachIssueListeners(page);
    const createdRunIds = new Set<string>();

    try {
      await page.goto('/?algo=gradient-optimizers&paused=1&step=5');
      await waitForWorkstationReady(page, issues);

      const statusEl = page.locator('[data-scrubber-status="true"]');
      await expect(statusEl).toContainText('[SQLITE]');

      // Save checkpoint 1 at step 5
      await page.locator('[data-scrubber-action="save"]').click();
      await expect(statusEl).toContainText('SAVED STEP 5');
      const run1 = await page.evaluate(() => {
        const s = window.__VML_WORKSTATION__!.getPersistenceSummary();
        return s.activeRunId;
      });
      expect(run1).toBeTruthy();
      if (run1) createdRunIds.add(run1);

      // Step forward to step 12 and save checkpoint 2
      await page.evaluate(() => {
        const ws = window.__VML_WORKSTATION__!;
        for (let i = 0; i < 7; i += 1) ws.stepOnce();
      });
      await waitTwoFrames(page);
      await expect(page.locator('[data-field="step"]')).toHaveText('000012');

      await page.locator('[data-scrubber-action="save"]').click();
      await expect(statusEl).toContainText('SAVED STEP 12');
      await expect(page.locator('.run-scrubber .scrubber-readout')).toContainText(
        'CKPT 2/2 · STEP 0012',
      );

      // Scrub backward to step 5
      await page.locator('[data-scrubber-action="prev"]').click();
      await waitTwoFrames(page);
      await expect(page.locator('[data-field="step"]')).toHaveText('000005');
      await expect(page.locator('.run-scrubber .widget-badge')).toHaveText('REPLAY');
      await expect(page.locator('.run-scrubber .scrubber-readout')).toContainText(
        'CKPT 1/2 · STEP 0005',
      );

      // Export bundle JSON and validate payload
      const [download] = await Promise.all([
        page.waitForEvent('download'),
        page.locator('[data-scrubber-action="export"]').click(),
      ]);
      const exportPath = testInfo.outputPath('exported-optimizers-run.json');
      await download.saveAs(exportPath);
      const bundle = JSON.parse(await fs.readFile(exportPath, 'utf-8')) as {
        schemaVersion: number;
        run: { config: { algorithmId?: string } };
        checkpoints: Array<{ step: number }>;
      };
      expect(bundle.schemaVersion).toBe(1);
      expect(bundle.run.config.algorithmId).toBe('gradient-optimizers');
      expect(bundle.checkpoints.map((c) => c.step)).toEqual([5, 12]);

      // Reload into default algorithm (char-mlp) and import exported JSON
      await page.goto('/?paused=1');
      await waitForWorkstationReady(page, issues);
      await expect(statusEl).toContainText('[SQLITE]');
      expect(
        await page.evaluate(() => window.__VML_WORKSTATION__!.activeAlgorithmId),
      ).toBe('char-mlp');

      await page
        .locator('[data-scrubber-import-input="true"]')
        .setInputFiles(exportPath);

      await page.waitForFunction(
        () => window.__VML_WORKSTATION__?.activeAlgorithmId === 'gradient-optimizers',
        null,
        { timeout: 10_000 },
      );
      await expect(statusEl).toContainText('IMPORTED');
      await waitTwoFrames(page);

      const importedSummary = await page.evaluate(() =>
        window.__VML_WORKSTATION__!.getPersistenceSummary(),
      );
      if (importedSummary.activeRunId) {
        createdRunIds.add(importedSummary.activeRunId);
      }
      expect(importedSummary.checkpointCount).toBe(2);
      await expect(page.locator('[data-field="step"]')).toHaveText('000012');

      // Scrub backward inside the imported run to prove weights/state restored
      await page.locator('[data-scrubber-action="prev"]').click();
      await waitTwoFrames(page);
      await expect(page.locator('[data-field="step"]')).toHaveText('000005');

      expect(issues.pageErrors).toEqual([]);
      expect(issues.consoleErrors).toEqual([]);
      expect(issues.webglWarnings).toEqual([]);
    } finally {
      for (const id of createdRunIds) {
        await page.request.delete(`/api/runs/${encodeURIComponent(id)}`);
      }
    }
  });
});
