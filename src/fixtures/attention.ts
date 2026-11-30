/**
 * Deterministic synthetic fixtures for attention-arc and 2D matrix-heatmap
 * visualization primitives.
 *
 * All sequences are stateless per step index and seeded via {@link Rng} so
 * repeated evaluations produce bit-identical `Float32Array` payloads.
 */
import { Rng } from '../model/rng';
import type { AttentionArcPayload, MatrixHeatmapPayload } from '../telemetry/types';
import type { FixtureSequence } from './types';

/** Supported synthetic presets for {@link createMatrixHeatmapFixture}. */
export type MatrixHeatmapPreset = 'attention' | 'confusion' | 'conv-kernel';

/** Fixed 8-token prompt sequence used by the attention and attention-map fixtures. */
const TOKENS = ['t', 'h', 'e', '␣', 'g', 'r', 'i', 'd'] as const;

/** Number of deterministic steps exposed by each sequence (`0..15`). */
const STEP_COUNT = 16;

/** Metadata describing the dimensions and optional axis labels for a heatmap preset. */
interface HeatmapPresetMeta {
  readonly label: string;
  readonly rows: number;
  readonly cols: number;
  readonly rowLabels?: readonly string[];
  readonly colLabels?: readonly string[];
}

/**
 * Creates a deterministic sequence of multi-head causal self-attention weights
 * for isolated testing of `AttentionArcView`.
 *
 * Weights are packed row-major as `headCount x N x N` (`N = 8` tokens), where
 * each query row `row` has causal support over keys `0..row` summing to `1.0`
 * (upper-triangular future positions `col > row` remain `0`). Each head biases
 * a distinct relative lag (`row - h - 1`) so heads exhibit distinguishable arc
 * patterns, and `activeHead` alternates with the step index.
 *
 * @param seed - Base PRNG seed combined deterministically with each step index.
 * @returns A stateless {@link FixtureSequence} of {@link AttentionArcPayload} frames.
 */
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
      // Re-seed per step so out-of-order scrubbing yields identical weights.
      const rng = new Rng((seed + step * 97) >>> 0);
      const weights = new Float32Array(headCount * n * n);

      for (let h = 0; h < headCount; h++) {
        for (let row = 0; row < n; row++) {
          let maxVal = -Infinity;
          const rowStart = (h * n + row) * n;

          // Causal mask: only attend to current and preceding positions (col <= row).
          for (let col = 0; col <= row; col++) {
            // Bias head `h` toward looking `h + 1` tokens back for distinct arc structure.
            const focusBoost = col === Math.max(0, row - h - 1) ? 1.8 : 0;
            const logit = rng.gaussian() * 0.5 + focusBoost;
            weights[rowStart + col] = logit;
            if (logit > maxVal) maxVal = logit;
          }

          // Numerically stable row-wise softmax over the unmasked prefix.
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

/** Static shape and axis-label configuration keyed by {@link MatrixHeatmapPreset}. */
const HEATMAP_META: Record<MatrixHeatmapPreset, HeatmapPresetMeta> = {
  attention: { label: 'Attention Map (8x8)', rows: 8, cols: 8, rowLabels: TOKENS, colLabels: TOKENS },
  confusion: {
    label: 'Confusion Matrix (4x4)',
    rows: 4,
    cols: 4,
    rowLabels: ['C0', 'C1', 'C2', 'C3'],
    colLabels: ['C0', 'C1', 'C2', 'C3'],
  },
  'conv-kernel': { label: 'Conv2D Filter Bank (3x3)', rows: 3, cols: 3 },
};

/**
 * Creates a deterministic sequence of 2D row-major matrix heatmaps for isolated
 * testing of `MatrixHeatmapView`.
 *
 * Preset progression across normalized training progress `t in [0, 1]`:
 * - `'confusion'`: `4x4` classification matrix whose diagonal sharpens from `0.55` to `0.95` while off-diagonals decay.
 * - `'attention'`: `8x8` causal lower-triangular weights with exponentially decaying recency bias as `t` increases.
 * - `'conv-kernel'`: `3x3` zero-mean signed filter weights whose magnitude grows over training.
 *
 * @param preset - Matrix layout and value distribution preset to synthesize.
 * @param seed - Base PRNG seed combined deterministically with each step index.
 * @returns A stateless {@link FixtureSequence} of {@link MatrixHeatmapPayload} frames.
 */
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
            // Diagonal confidence rises with `t`; off-diagonal errors taper toward zero.
            values[idx] = r === c ? 0.55 + 0.4 * t : Math.max(0, (0.15 - 0.1 * t) + rng.next() * 0.05);
          } else if (preset === 'attention') {
            // Causal mask above diagonal; exponential decay away from diagonal.
            values[idx] = c > r ? 0 : Math.exp(-Math.abs(r - c) * (0.4 + 0.5 * t)) + rng.next() * 0.08;
          } else {
            // Signed spatial filter weights centered around zero.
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
