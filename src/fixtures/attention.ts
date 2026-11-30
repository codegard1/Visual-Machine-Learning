import { Rng } from '../model/rng';
import type { AttentionArcPayload, MatrixHeatmapPayload } from '../telemetry/types';
import type { FixtureSequence } from './types';

export type MatrixHeatmapPreset = 'attention' | 'confusion' | 'conv-kernel';

const TOKENS = ['t', 'h', 'e', '␣', 'g', 'r', 'i', 'd'] as const;
const STEP_COUNT = 16;

/** Creates a deterministic sequence of multi-head causal attention weights. */
export function createAttentionFixture(seed = 303): FixtureSequence<AttentionArcPayload> {
  const headCount = 2;
  const n = TOKENS.length;

  return {
    id: 'attention-default',
    label: '2-Head Causal Self-Attention (8 tokens)',
    kind: 'attention-arc',
    stepCount: STEP_COUNT,
    getStep(stepIndex: number): AttentionArcPayload {
      const step = Math.max(0, Math.min(STEP_COUNT - 1, Math.trunc(stepIndex)));
      const rng = new Rng((seed + step * 97) >>> 0);
      const weights = new Float32Array(headCount * n * n);

      for (let h = 0; h < headCount; h++) {
        for (let row = 0; row < n; row++) {
          let maxVal = -Infinity;
          const rowStart = (h * n + row) * n;
          for (let col = 0; col <= row; col++) {
            const focusBoost = col === Math.max(0, row - h - 1) ? 1.8 : 0;
            const logit = rng.gaussian() * 0.5 + focusBoost;
            weights[rowStart + col] = logit;
            if (logit > maxVal) maxVal = logit;
          }
          let sum = 0;
          for (let col = 0; col <= row; col++) {
            const e = Math.exp(weights[rowStart + col] - maxVal);
            weights[rowStart + col] = e;
            sum += e;
          }
          for (let col = 0; col <= row; col++) {
            weights[rowStart + col] /= sum;
          }
        }
      }

      return {
        kind: 'attention-arc',
        step,
        tokens: [...TOKENS],
        headCount,
        activeHead: step % headCount,
        weights,
      };
    },
  };
}

const HEATMAP_META: Record<MatrixHeatmapPreset, { label: string; rows: number; cols: number; rowLabels?: readonly string[]; colLabels?: readonly string[] }> = {
  attention: { label: 'Attention Map (8x8)', rows: 8, cols: 8, rowLabels: TOKENS, colLabels: TOKENS },
  confusion: { label: 'Confusion Matrix (4x4)', rows: 4, cols: 4, rowLabels: ['C0', 'C1', 'C2', 'C3'], colLabels: ['C0', 'C1', 'C2', 'C3'] },
  'conv-kernel': { label: 'Conv2D Filter Bank (3x3)', rows: 3, cols: 3 },
};

/** Creates a deterministic sequence of 2D matrix heatmaps for isolated `MatrixHeatmapView` testing. */
export function createMatrixHeatmapFixture(
  preset: MatrixHeatmapPreset = 'attention',
  seed = 404,
): FixtureSequence<MatrixHeatmapPayload> {
  const meta = HEATMAP_META[preset];

  return {
    id: `heatmap-${preset}`,
    label: meta.label,
    kind: 'matrix-heatmap',
    stepCount: STEP_COUNT,
    getStep(stepIndex: number): MatrixHeatmapPayload {
      const step = Math.max(0, Math.min(STEP_COUNT - 1, Math.trunc(stepIndex)));
      const rng = new Rng((seed + step * 53) >>> 0);
      const values = new Float32Array(meta.rows * meta.cols);
      const t = step / Math.max(1, STEP_COUNT - 1);

      for (let r = 0; r < meta.rows; r++) {
        for (let c = 0; c < meta.cols; c++) {
          const idx = r * meta.cols + c;
          if (preset === 'confusion') {
            values[idx] = r === c ? 0.55 + 0.4 * t : Math.max(0, (0.15 - 0.1 * t) + rng.next() * 0.05);
          } else if (preset === 'attention') {
            values[idx] = c > r ? 0 : Math.exp(-Math.abs(r - c) * (0.4 + 0.5 * t)) + rng.next() * 0.08;
          } else {
            values[idx] = rng.gaussian() * (0.6 + 0.4 * t);
          }
        }
      }

      return {
        kind: 'matrix-heatmap',
        step,
        label: meta.label,
        rows: meta.rows,
        cols: meta.cols,
        values,
        rowLabels: meta.rowLabels,
        colLabels: meta.colLabels,
      };
    },
  };
}
