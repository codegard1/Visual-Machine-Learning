import { expect, test, type Page } from '@playwright/test';
import type { ChapterHandle } from '../src/chapters';
import type { WorkstationHandle } from '../src/workstation';
import { drawOffDriverStartupNotices } from './helpers/driverNotices';

declare global {
  interface Window {
    __VML_CHAPTER__?: ChapterHandle;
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
      /webgl|three\.js|shader|framebuffer/i.test(text)
    ) {
      issues.webglWarnings.push(text);
    }
  });

  return issues;
}

async function waitTwoFrames(page: Page): Promise<void> {
  await page.evaluate(
    () =>
      new Promise<void>((resolve) => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
      }),
  );
}

test.describe('Chapter 01 Monograph Mode (Perceptron -> XOR -> 3D Space Fold)', () => {
  test('boots Chapter 01 at /, walks its first four beats (3 -> 9 -> 81 units), and switches cleanly to CAD Lab and back', async ({
    page,
  }) => {
    await drawOffDriverStartupNotices(page);
    const issues = attachIssueListeners(page);

    await page.goto('/');
    await page.waitForFunction(() => window.__VML_CHAPTER__ !== undefined, null, {
      timeout: 10_000,
    });
    await waitTwoFrames(page);

    // Beat 01: Linear Cut (OR Gate)
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('THE SINGLE STRAIGHT CUT');
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.activeBeatId)).toBe('01-linear');
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.errorCount)).toBeGreaterThan(0);

    // Solve OR via manual weight handle update, verifying 100% separation
    await page.evaluate(() => {
      window.__VML_CHAPTER__!.setLinearWeights(1.0, 1.0, 0.5);
    });
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.errorCount)).toBe(0);
    await expect(page.locator('[data-ch-field="accOut"]')).toHaveText('100%');

    // Beat 02: The XOR Wall
    await page.locator('button[data-beat-tab="02-xor"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('THE LINEAR CONTRADICTION');
    for (let i = 0; i < 8; i++) {
      await page.evaluate(() => window.__VML_CHAPTER__!.stepOnce());
    }
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.accuracy)).toBeLessThanOrEqual(0.75);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.errorCount)).toBeGreaterThanOrEqual(1);

    // Beat 03: Folding Space into 3D (XOR 2 -> 3 -> 1)
    await page.locator('button[data-beat-jump="03-fold"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('FOLDING SPACE INTO 3D');
    await page.evaluate(() => {
      const ch = window.__VML_CHAPTER__!;
      ch.setRunning(false);
      ch.setFoldMorph(1.0);
      for (let i = 0; i < 90 && ch.errorCount > 0; i++) {
        ch.stepOnce();
      }
    });
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.errorCount)).toBe(0);
    await expect(page.locator('[data-ch-field="accOut"]')).toHaveText('100%');

    // Beat 04: Origami Creases & Concentric Rings across 3 -> 9 -> 81 units (no GPU leaks)
    await page.locator('button[data-beat-tab="04-toy"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('ORIGAMI CREASES & DOMES');

    // How many shapes are on stage depends on how far the model has trained, and the beat trains
    // by itself from the moment it opens. Resource counts are therefore compared only between two
    // moments in the same state: three units, halted, at step 0.
    const statsAtStepZero = async () => {
      await page.evaluate(() => {
        const ch = window.__VML_CHAPTER__!;
        ch.setRunning(false);
        ch.reset();
        ch.setRunning(false);
      });
      await waitTwoFrames(page);
      expect(await page.evaluate(() => window.__VML_CHAPTER__!.hiddenUnits)).toBe(3);
      expect(await page.evaluate(() => window.__VML_CHAPTER__!.step)).toBe(0);
      return page.evaluate(() => window.__VML_CHAPTER__!.getStats());
    };

    const baselineStats = await statsAtStepZero();
    expect(baselineStats.geometries).toBeGreaterThan(0);

    await page.locator('button[data-ch-units="9"]').click();
    await page.evaluate(() => {
      window.__VML_CHAPTER__!.setRunning(false);
      window.__VML_CHAPTER__!.stepOnce();
    });
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.hiddenUnits)).toBe(9);

    await page.locator('button[data-ch-units="81"]').click();
    await page.evaluate(() => {
      window.__VML_CHAPTER__!.setRunning(false);
      for (let i = 0; i < 80 && window.__VML_CHAPTER__!.errorCount > 0; i++) {
        window.__VML_CHAPTER__!.stepOnce();
      }
    });
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.hiddenUnits)).toBe(81);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.errorCount)).toBe(0);

    // Return to 3 units: in the same state as before, nothing more may be allocated (no leaks)
    await page.locator('button[data-ch-units="3"]').click();
    const afterStats = await statsAtStepZero();
    expect(afterStats.geometries).toBeLessThanOrEqual(baselineStats.geometries);
    expect(afterStats.textures).toBeLessThanOrEqual(baselineStats.textures);

    // Advance into Chapter 02 via top-bar switcher and verify staircase -> smooth bowl
    await page.locator('button[data-chapter-tab="02"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__!.chapterReady);
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.chapterId)).toBe('02');
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.activeBeatId)).toBe('01-staircase');
    await page.locator('button[data-ch-landscape="smooth-bowl"]').click();
    await page.evaluate(() => {
      const ch = window.__VML_CHAPTER__!;
      ch.setRunning(false);
      for (let i = 0; i < 30; i++) ch.stepOnce();
    });
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.loss)).toBeLessThan(0.05);

    // Advance into Chapter 03 (Backpropagation & Chain Rule) and verify all 4 beats converge
    await page.locator('button[data-chapter-tab="03"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__!.chapterReady);
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.chapterId)).toBe('03');
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.activeBeatId)).toBe('01-credit');
    await page.locator('button[data-beat-tab="02-chain"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('MULTIPLYING LOCAL SLOPES');
    await page.locator('button[data-beat-tab="03-vanish"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('SATURATION & DEAD ZONES');
    await page.locator('button[data-beat-tab="04-xor-backprop"]').click();
    await page.evaluate(() => {
      const ch = window.__VML_CHAPTER__!;
      ch.setRunning(false);
      for (let i = 0; i < 65 && ch.errorCount > 0; i++) ch.stepOnce();
    });
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.errorCount)).toBe(0);
    await expect(page.locator('[data-ch-field="accOut"]')).toHaveText('100%');

    // Beat 05: Deep 6-layer vanishing/exploding chain
    await page.locator('button[data-beat-tab="05-deep"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('DEEP CHAINS: VANISHING & EXPLODING');
    await waitTwoFrames(page);

    // Beat 06: Residual +x skip highways
    await page.locator('button[data-beat-jump="06-skip"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('RESIDUAL SKIP HIGHWAYS');
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.skipConnections)).toBe(true);

    // Beat 07: Pre-Norm + Skip modern block
    await page.locator('button[data-beat-jump="07-norm"]').click();
    await expect(page.locator('[data-ch-field="title"]')).toHaveText('PRE-NORM + SKIP: THE MODERN BLOCK');
    await waitTwoFrames(page);
    expect(await page.evaluate(() => window.__VML_CHAPTER__!.layerNorm)).toBe(true);

    // Switch live into CAD Lab and back to Monograph Mode
    await page.locator('button[data-chapter-action="open-lab"]').click();
    await page.waitForFunction(() => window.__VML_WORKSTATION__ !== undefined, null, {
      timeout: 10_000,
    });
    expect(await page.evaluate(() => window.__VML_CHAPTER__)).toBeUndefined();
    expect(page.url()).toContain('lab=1');

    await page.locator('button[data-action="open-monograph"]').click();
    await page.waitForFunction(() => window.__VML_CHAPTER__ !== undefined, null, {
      timeout: 10_000,
    });
    expect(await page.evaluate(() => window.__VML_WORKSTATION__)).toBeUndefined();

    expect(issues.pageErrors).toEqual([]);
    expect(issues.consoleErrors).toEqual([]);
    expect(issues.webglWarnings).toEqual([]);
  });
});
