import { Rng } from '../model/rng';
import type { LossSurfacePayload, OptimizerTrajectory, PaletteColorKey } from '../telemetry/types';
import type { FixtureSequence } from './types';

export type LossSurfacePreset = 'quadratic' | 'saddle' | 'rosenbrock';

const GRID_SIZE = 25;
const STEP_COUNT = 40;

interface SurfaceSpec {
  readonly label: string;
  readonly xRange: readonly [number, number];
  readonly zRange: readonly [number, number];
  readonly start: readonly [number, number];
  readonly evalFn: (x: number, z: number) => { readonly loss: number; readonly gx: number; readonly gz: number };
}

const SURFACES: Record<LossSurfacePreset, SurfaceSpec> = {
  quadratic: {
    label: 'Anisotropic Quadratic Bowl',
    xRange: [-4, 4],
    zRange: [-4, 4],
    start: [-3.4, 3.1],
    evalFn(x, z) {
      const loss = 0.15 * x * x + 0.65 * z * z;
      return { loss, gx: 0.3 * x, gz: 1.3 * z };
    },
  },
  saddle: {
    label: 'Hyperbolic Saddle',
    xRange: [-3, 3],
    zRange: [-3, 3],
    start: [-2.4, 0.25],
    evalFn(x, z) {
      const loss = 0.35 * x * x - 0.3 * z * z + 2.8;
      return { loss, gx: 0.7 * x, gz: -0.6 * z };
    },
  },
  rosenbrock: {
    label: 'Rosenbrock Valley (Scaled)',
    xRange: [-2, 2],
    zRange: [-1.5, 2.5],
    start: [-1.6, 2.1],
    evalFn(x, z) {
      const a = 1 - x;
      const b = z - x * x;
      const rawLoss = a * a + 5 * b * b;
      const gx = -2 * a - 20 * x * b;
      const gz = 10 * b;
      const scale = 0.12;
      return { loss: Math.min(8, rawLoss * scale), gx: gx * scale, gz: gz * scale };
    },
  },
};

interface OptimizerSpec {
  readonly id: string;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
  readonly lr: number;
}

const OPTIMIZERS: readonly OptimizerSpec[] = [
  { id: 'sgd', label: 'SGD', colorKey: 'amber', lr: 0.14 },
  { id: 'momentum', label: 'Momentum', colorKey: 'cyan', lr: 0.11 },
  { id: 'adam', label: 'Adam', colorKey: 'phosphor', lr: 0.22 },
];

/** Creates a deterministic sequence of 3D loss surface + multi-optimizer descent trajectories. */
export function createLossSurfaceFixture(
  preset: LossSurfacePreset = 'quadratic',
  seed = 101,
): FixtureSequence<LossSurfacePayload> {
  const spec = SURFACES[preset];
  const rng = new Rng(seed);
  const heights = new Float32Array(GRID_SIZE * GRID_SIZE);
  const [xMin, xMax] = spec.xRange;
  const [zMin, zMax] = spec.zRange;

  for (let row = 0; row < GRID_SIZE; row++) {
    const tz = row / (GRID_SIZE - 1);
    const z = zMin + tz * (zMax - zMin);
    for (let col = 0; col < GRID_SIZE; col++) {
      const tx = col / (GRID_SIZE - 1);
      const x = xMin + tx * (xMax - xMin);
      heights[row * GRID_SIZE + col] = spec.evalFn(x, z).loss;
    }
  }

  // Precompute all optimizer paths deterministically.
  const fullTrajectories = OPTIMIZERS.map((opt) => {
    let x = spec.start[0] + rng.gaussian() * 0.02;
    let z = spec.start[1] + rng.gaussian() * 0.02;
    let vx = 0;
    let vz = 0;
    let mx = 0;
    let mz = 0;
    let sx = 0;
    let sz = 0;

    const points = new Float32Array(STEP_COUNT * 3);
    const losses = new Float32Array(STEP_COUNT);
    const gradNorms = new Float32Array(STEP_COUNT);

    for (let t = 0; t < STEP_COUNT; t++) {
      const { loss, gx, gz } = spec.evalFn(x, z);
      points[t * 3] = x;
      points[t * 3 + 1] = loss;
      points[t * 3 + 2] = z;
      losses[t] = loss;
      gradNorms[t] = Math.hypot(gx, gz);

      if (opt.id === 'sgd') {
        x -= opt.lr * gx;
        z -= opt.lr * gz;
      } else if (opt.id === 'momentum') {
        vx = 0.85 * vx - opt.lr * gx;
        vz = 0.85 * vz - opt.lr * gz;
        x += vx;
        z += vz;
      } else {
        const b1 = 0.9;
        const b2 = 0.999;
        const eps = 1e-8;
        mx = b1 * mx + (1 - b1) * gx;
        mz = b1 * mz + (1 - b1) * gz;
        sx = b2 * sx + (1 - b2) * gx * gx;
        sz = b2 * sz + (1 - b2) * gz * gz;
        const stepNum = t + 1;
        const mxh = mx / (1 - b1 ** stepNum);
        const mzh = mz / (1 - b1 ** stepNum);
        const sxh = sx / (1 - b2 ** stepNum);
        const szh = sz / (1 - b2 ** stepNum);
        x -= (opt.lr * mxh) / (Math.sqrt(sxh) + eps);
        z -= (opt.lr * mzh) / (Math.sqrt(szh) + eps);
      }
      x = Math.max(xMin, Math.min(xMax, x));
      z = Math.max(zMin, Math.min(zMax, z));
    }

    return { spec: opt, points, losses, gradNorms };
  });

  return {
    id: `surface-${preset}`,
    label: spec.label,
    kind: 'loss-surface',
    stepCount: STEP_COUNT,
    getStep(stepIndex: number): LossSurfacePayload {
      const step = Math.max(0, Math.min(STEP_COUNT - 1, Math.trunc(stepIndex)));
      const count = step + 1;
      const trajectories: OptimizerTrajectory[] = fullTrajectories.map((traj) => ({
        id: traj.spec.id,
        label: traj.spec.label,
        colorKey: traj.spec.colorKey,
        points: traj.points.slice(0, count * 3),
        currentLoss: traj.losses[step],
        gradNorm: traj.gradNorms[step],
      }));

      return {
        kind: 'loss-surface',
        step,
        gridWidth: GRID_SIZE,
        gridDepth: GRID_SIZE,
        xRange: spec.xRange,
        zRange: spec.zRange,
        heights: heights.slice(),
        trajectories,
      };
    },
  };
}
