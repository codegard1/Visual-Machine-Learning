import type { LossSurfacePayload, PaletteColorKey } from '../../telemetry/types';
import type { LandscapeKind, OptimizerRacerId } from '../types';

/** Weight-space domain `(w1, w2) in [-W_LIM, W_LIM]^2` mapped onto CAD `[-3.5, 3.5]^2`. */
export const WEIGHT_DOMAIN_LIM = 2.0;
export const SURFACE_WORLD_HALF = 3.4;
export const SURFACE_MAX_WORLD_Y = 3.9;
export const SURFACE_BASE_Y = 0.06;
export const TERRAIN_GRID_RES = 41;

/** A racer is at a minimum once it is within this many weight units of one... */
export const ARRIVAL_RADIUS = 0.08;
/** ...and has stayed within it for this many recorded positions in a row. */
export const SETTLE_STEPS = 5;
/** Every run stops after this many steps, whether or not anything arrived. */
export const STEP_BUDGET = 120;
/** Below this gradient length the surface counts as flat under a racer. */
const FLAT_GRADIENT = 1e-4;

/** A point where the surface's slope is zero and every direction leads up. */
export interface LandscapeMinimum {
  readonly w1: number;
  readonly w2: number;
  readonly loss: number;
  /** True for the lowest minimum, and for every minimum that ties with it. */
  readonly lowest: boolean;
}

export function weightToWorldXZ(w1: number, w2: number): readonly [number, number] {
  const s = SURFACE_WORLD_HALF / WEIGHT_DOMAIN_LIM;
  return [w1 * s, -w2 * s];
}

export function worldXZToWeight(wx: number, wz: number): readonly [number, number] {
  const s = WEIGHT_DOMAIN_LIM / SURFACE_WORLD_HALF;
  return [
    Math.max(-WEIGHT_DOMAIN_LIM, Math.min(WEIGHT_DOMAIN_LIM, wx * s)),
    Math.max(-WEIGHT_DOMAIN_LIM, Math.min(WEIGHT_DOMAIN_LIM, -wz * s)),
  ];
}

export interface CoupledDataSample {
  readonly x: number;
  readonly targetY: number;
  readonly predictedY: number;
}

export interface RacerStateSnapshot {
  readonly id: OptimizerRacerId;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
  readonly w1: number;
  readonly w2: number;
  readonly loss: number;
  readonly gradW1: number;
  readonly gradW2: number;
  readonly gradNorm: number;
  /** Zero slope under the racer, and it is not at a minimum: a terrace, a saddle point. */
  readonly stalled: boolean;
  readonly diverged: boolean;
  /** The step at which it left the map, or null. */
  readonly divergedStep: number | null;
  /** Index into the payload's `minima` of the nearest one, or -1 when the surface has none. */
  readonly minimumIndex: number;
  /** Distance in weight units to that minimum (Infinity when there is none). */
  readonly distance: number;
  /** The step since which it has stayed within ARRIVAL_RADIUS of that minimum, or null. */
  readonly insideSince: number | null;
  /** Inside the radius for SETTLE_STEPS positions in a row. */
  readonly settled: boolean;
  /** World-space 3D trail `[x0, y0, z0, x1, y1, z1, ...]` at full 3D relief. */
  readonly trail3D: Float32Array;
  /** World-space 2D floor trail `[x0, y0, z0, ...]` at flat 2D relief. */
  readonly trail2D: Float32Array;
}

export interface LossLandscapePayload extends LossSurfacePayload {
  readonly kind: 'loss-surface';
  readonly step: number;
  readonly landscape: LandscapeKind;
  readonly learningRate: number;
  readonly startW1: number;
  readonly startW2: number;
  /** The lowest minimum (on the staircase, a point on the terrace with no mistakes). */
  readonly minW1: number;
  readonly minW2: number;
  readonly minLoss: number;
  /** Every minimum of the surface, lowest first. Empty on the staircase, which has terraces, not points. */
  readonly minima: readonly LandscapeMinimum[];
  readonly stepBudget: number;
  /** Normalized world elevation `[0..SURFACE_MAX_WORLD_Y]` for each `TERRAIN_GRID_RES^2` vertex. */
  readonly worldHeights: Float32Array;
  readonly racers: readonly RacerStateSnapshot[];
  readonly activeRacerIds: readonly OptimizerRacerId[];
  /** Coupled 1D regression/classification samples evaluated at the primary racer's live `(w1, w2)`. */
  readonly coupledSamples: readonly CoupledDataSample[];
  readonly primaryW1: number;
  readonly primaryW2: number;
  readonly primaryLoss: number;
  readonly primaryGradNorm: number;
  /** At least one racer has settled at a minimum. */
  readonly converged: boolean;
  /** The racer with the lowest loss has zero slope under it and is not at a minimum. */
  readonly stalledOnPlateau: boolean;
  /** Nothing more will happen: every racer settled, left the map or went flat, or the steps ran out. */
  readonly finished: boolean;
}

interface InternalRacer {
  readonly id: OptimizerRacerId;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
  w1: number;
  w2: number;
  vx: number;
  vy: number;
  sx: number;
  sy: number;
  t: number;
  diverged: boolean;
  divergedStep: number | null;
  insideSince: number | null;
  history: [number, number][];
}

const RACER_SPECS: readonly {
  readonly id: OptimizerRacerId;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
}[] = [
  { id: 'sgd', label: 'SGD', colorKey: 'amber' },
  { id: 'momentum', label: 'MOMENTUM', colorKey: 'cyan' },
  { id: 'rmsprop', label: 'RMSPROP', colorKey: 'phosphor' },
  { id: 'adam', label: 'ADAM', colorKey: 'magenta' },
];

/**
 * Canonical 6-point 1D dataset `y ≈ w1 * x + w2` (target slope `w1* = 0.85`, intercept `w2* = -0.35`)
 * that couples weight space `(w1, w2)` directly to a visible data-space line fit!
 */
const COUPLED_DATA_X = [-1.4, -0.85, -0.25, 0.35, 0.9, 1.45] as const;
const TRUE_SLOPE = 0.85;
const TRUE_BIAS = -0.35;
const COUPLED_DATA_Y: readonly number[] = COUPLED_DATA_X.map(
  (x, i) => TRUE_SLOPE * x + TRUE_BIAS + (i % 2 === 0 ? 0.06 : -0.06),
);

/**
 * Five linear classification thresholds used by `step-staircase` so its 0-1 mistake count
 * creates 6 flat horizontal terraces around `(TRUE_SLOPE, TRUE_BIAS)` with exact zero gradient!
 */
const STAIRCASE_CONSTRAINTS: readonly {
  readonly a: number;
  readonly b: number;
  readonly c: number;
}[] = [
  { a: 1.0, b: 0.3, c: -(1.0 * TRUE_SLOPE + 0.3 * TRUE_BIAS) + 0.35 },
  { a: -0.9, b: 0.45, c: -(-0.9 * TRUE_SLOPE + 0.45 * TRUE_BIAS) + 0.35 },
  { a: 0.25, b: -1.0, c: -(0.25 * TRUE_SLOPE - 1.0 * TRUE_BIAS) + 0.35 },
  { a: 0.7, b: 0.8, c: -(0.7 * TRUE_SLOPE + 0.8 * TRUE_BIAS) + 0.75 },
  { a: -0.65, b: -0.75, c: -(-0.65 * TRUE_SLOPE - 0.75 * TRUE_BIAS) + 0.75 },
];

export interface LossLandscapeConfig {
  readonly landscape?: LandscapeKind;
  readonly learningRate?: number;
  readonly activeRacers?: readonly OptimizerRacerId[];
  readonly startW1?: number;
  readonly startW2?: number;
}

/**
 * Pure TypeScript simulation engine for Chapter 02 (`DWG-002 // LOSS LANDSCAPES & GRADIENT DESCENT`):
 * - Evaluates 6 pedagogical weight-space landscapes (`step-staircase`, `smooth-bowl`, `ravine`,
 *   `saddle`, `banana`, `dual-minima`)
 * - Couples live `(w1, w2)` coordinates to a concrete Data-Space model (`ŷ = w₁·x + w₂`)
 * - Steps 1 to 4 simultaneous optimizer racers (`SGD`, `Momentum`, `RMSProp`, `Adam`) from any
 *   user-dragged starting coordinate on the 3D terrain.
 */
export class LossLandscapeEngine {
  #landscape: LandscapeKind;
  #learningRate: number;
  #activeRacers: OptimizerRacerId[];
  #startW1: number;
  #startW2: number;
  #racers: InternalRacer[] = [];
  #step = 0;

  constructor(config: LossLandscapeConfig = {}) {
    this.#landscape = config.landscape ?? 'step-staircase';
    this.#learningRate = config.learningRate ?? defaultLrForLandscape(this.#landscape);
    this.#activeRacers = config.activeRacers ? [...config.activeRacers] : ['sgd'];
    const defStart = defaultStartForLandscape(this.#landscape);
    this.#startW1 = config.startW1 ?? defStart[0];
    this.#startW2 = config.startW2 ?? defStart[1];
    this.rebuildRacers();
  }

  get step(): number {
    return this.#step;
  }

  get landscape(): LandscapeKind {
    return this.#landscape;
  }

  get learningRate(): number {
    return this.#learningRate;
  }

  get activeRacers(): readonly OptimizerRacerId[] {
    return this.#activeRacers;
  }

  get startWeights(): readonly [number, number] {
    return [this.#startW1, this.#startW2];
  }

  configure(next: {
    readonly landscape?: LandscapeKind;
    readonly learningRate?: number;
    readonly activeRacers?: readonly OptimizerRacerId[];
    readonly startW1?: number;
    readonly startW2?: number;
    readonly preserveStart?: boolean;
  }): void {
    const landscapeChanged =
      next.landscape !== undefined && next.landscape !== this.#landscape;
    if (next.landscape !== undefined) {
      this.#landscape = next.landscape;
    }
    if (next.learningRate !== undefined && Number.isFinite(next.learningRate) && next.learningRate > 0) {
      this.#learningRate = next.learningRate;
    } else if (landscapeChanged) {
      this.#learningRate = defaultLrForLandscape(this.#landscape);
    }

    if (next.activeRacers !== undefined && next.activeRacers.length > 0) {
      this.#activeRacers = [...next.activeRacers];
    }

    if (next.startW1 !== undefined && next.startW2 !== undefined) {
      this.#startW1 = clampWeight(next.startW1);
      this.#startW2 = clampWeight(next.startW2);
    } else if (landscapeChanged && !next.preserveStart) {
      const def = defaultStartForLandscape(this.#landscape);
      this.#startW1 = def[0];
      this.#startW2 = def[1];
    }

    this.rebuildRacers();
  }

  /** Updates the starting `(w1, w2)` coordinate during live 3D ray-dragging and resets trails to step 0. */
  setStartWeights(w1: number, w2: number): void {
    if (!Number.isFinite(w1) || !Number.isFinite(w2)) return;
    this.#startW1 = clampWeight(w1);
    this.#startW2 = clampWeight(w2);
    this.rebuildRacers();
  }

  setLearningRate(lr: number): void {
    if (!Number.isFinite(lr) || lr <= 0) return;
    this.#learningRate = Math.max(0.005, Math.min(1.35, lr));
  }

  setActiveRacers(ids: readonly OptimizerRacerId[]): void {
    if (ids.length === 0) return;
    this.#activeRacers = [...ids];
    this.rebuildRacers();
  }

  reset(): void {
    this.rebuildRacers();
  }

  trainStep(): void {
    if (this.#step >= STEP_BUDGET) return;
    this.#step++;
    const lr = this.#learningRate;
    const minima = minimaForLandscape(this.#landscape);

    for (const r of this.#racers) {
      if (r.diverged) continue;
      const [gw1, gw2] = evaluateGradient(this.#landscape, r.w1, r.w2);
      r.t++;

      let dw1 = 0;
      let dw2 = 0;

      if (r.id === 'sgd') {
        dw1 = -lr * gw1;
        dw2 = -lr * gw2;
      } else if (r.id === 'momentum') {
        const beta = 0.66;
        r.vx = beta * r.vx - lr * 0.68 * gw1;
        r.vy = beta * r.vy - lr * 0.68 * gw2;
        dw1 = r.vx;
        dw2 = r.vy;
      } else if (r.id === 'rmsprop') {
        const decay = 0.92;
        r.sx = decay * r.sx + (1 - decay) * gw1 * gw1;
        r.sy = decay * r.sy + (1 - decay) * gw2 * gw2;
        const effLr = Math.min(0.28, lr * 0.95);
        dw1 = -(effLr * gw1) / (Math.sqrt(r.sx) + 1e-6);
        dw2 = -(effLr * gw2) / (Math.sqrt(r.sy) + 1e-6);
      } else {
        // Adam
        const b1 = 0.78;
        const b2 = 0.94;
        r.vx = b1 * r.vx + (1 - b1) * gw1;
        r.vy = b1 * r.vy + (1 - b1) * gw2;
        r.sx = b2 * r.sx + (1 - b2) * gw1 * gw1;
        r.sy = b2 * r.sy + (1 - b2) * gw2 * gw2;
        const mHatX = r.vx / (1 - Math.pow(b1, r.t));
        const mHatY = r.vy / (1 - b1 ** r.t);
        const vHatX = r.sx / (1 - Math.pow(b2, r.t));
        const vHatY = r.sy / (1 - Math.pow(b2, r.t));
        const effLr = Math.min(0.24, lr * 0.85);
        dw1 = -(effLr * mHatX) / (Math.sqrt(vHatX) + 1e-6);
        dw2 = -(effLr * mHatY) / (Math.sqrt(vHatY) + 1e-6);
      }

      const nextW1 = r.w1 + dw1;
      const nextW2 = r.w2 + dw2;
      if (
        !Number.isFinite(nextW1) ||
        !Number.isFinite(nextW2) ||
        Math.abs(nextW1) > WEIGHT_DOMAIN_LIM * 1.45 ||
        Math.abs(nextW2) > WEIGHT_DOMAIN_LIM * 1.45
      ) {
        r.w1 = Math.max(-WEIGHT_DOMAIN_LIM, Math.min(WEIGHT_DOMAIN_LIM, nextW1));
        r.w2 = Math.max(-WEIGHT_DOMAIN_LIM, Math.min(WEIGHT_DOMAIN_LIM, nextW2));
        r.diverged = true;
        r.divergedStep = this.#step;
        r.insideSince = null;
      } else {
        r.w1 = nextW1;
        r.w2 = nextW2;
        const inside = nearestMinimum(minima, r.w1, r.w2).distance < ARRIVAL_RADIUS;
        if (!inside) r.insideSince = null;
        else if (r.insideSince === null) r.insideSince = this.#step;
      }

      r.history.push([r.w1, r.w2]);
      if (r.history.length > 160) {
        r.history.shift();
      }
    }
  }

  /** Evaluates world-space terrain height `[SURFACE_BASE_Y .. SURFACE_MAX_WORLD_Y]` at `(w1, w2)`. */
  worldHeightAt(w1: number, w2: number): number {
    const raw = evaluateLoss(this.#landscape, w1, w2);
    return lossToWorldY(this.#landscape, raw);
  }

  snapshot(): LossLandscapePayload {
    const res = TERRAIN_GRID_RES;
    const heights = new Float32Array(res * res);
    const worldHeights = new Float32Array(res * res);
    for (let rz = 0; rz < res; rz++) {
      // rz = 0 -> wz = -SURFACE_WORLD_HALF -> w2 = +WEIGHT_DOMAIN_LIM
      const wz = -SURFACE_WORLD_HALF + (2 * SURFACE_WORLD_HALF * rz) / (res - 1);
      for (let cx = 0; cx < res; cx++) {
        const wx = -SURFACE_WORLD_HALF + (2 * SURFACE_WORLD_HALF * cx) / (res - 1);
        const [w1, w2] = worldXZToWeight(wx, wz);
        const loss = evaluateLoss(this.#landscape, w1, w2);
        const idx = rz * res + cx;
        heights[idx] = loss;
        worldHeights[idx] = lossToWorldY(this.#landscape, loss);
      }
    }

    const minima = minimaForLandscape(this.#landscape);
    const [optW1, optW2] = optimumForLandscape(this.#landscape);
    const optLoss = evaluateLoss(this.#landscape, optW1, optW2);
    const isStaircase = this.#landscape === 'step-staircase';

    const racerSnaps: RacerStateSnapshot[] = this.#racers.map((r) => {
      const loss = evaluateLoss(this.#landscape, r.w1, r.w2);
      const [gw1, gw2] = evaluateGradient(this.#landscape, r.w1, r.w2);
      const gradNorm = Math.hypot(gw1, gw2);
      const nearest = nearestMinimum(minima, r.w1, r.w2);
      const settled =
        !r.diverged && r.insideSince !== null && this.#step - r.insideSince + 1 >= SETTLE_STEPS;
      // On the staircase the slope is zero everywhere; "stalled" there means mistakes remain.
      const stalled = isStaircase
        ? loss > optLoss
        : !r.diverged && gradNorm < FLAT_GRADIENT && nearest.distance >= ARRIVAL_RADIUS;

      const len = r.history.length;
      const trail3D = new Float32Array(len * 3);
      const trail2D = new Float32Array(len * 3);
      for (let i = 0; i < len; i++) {
        const [hw1, hw2] = r.history[i];
        const [wx, wz] = weightToWorldXZ(hw1, hw2);
        const wy = lossToWorldY(this.#landscape, evaluateLoss(this.#landscape, hw1, hw2));
        trail3D[i * 3] = wx;
        trail3D[i * 3 + 1] = wy + 0.05;
        trail3D[i * 3 + 2] = wz;

        trail2D[i * 3] = wx;
        trail2D[i * 3 + 1] = SURFACE_BASE_Y + 0.03;
        trail2D[i * 3 + 2] = wz;
      }

      return {
        id: r.id,
        label: r.label,
        colorKey: r.colorKey,
        w1: r.w1,
        w2: r.w2,
        loss,
        gradW1: gw1,
        gradW2: gw2,
        gradNorm,
        stalled,
        diverged: r.diverged,
        divergedStep: r.divergedStep,
        minimumIndex: nearest.index,
        distance: nearest.distance,
        insideSince: r.diverged ? null : r.insideSince,
        settled,
        trail3D,
        trail2D,
      };
    });

    // Choose best / primary racer to drive the coupled Data-Space fit plate
    const primary =
      racerSnaps.length === 1
        ? racerSnaps[0]
        : racerSnaps.reduce((best, cur) => (cur.loss < best.loss ? cur : best), racerSnaps[0]);

    const coupledSamples: CoupledDataSample[] = COUPLED_DATA_X.map((x, idx) => ({
      x,
      targetY: COUPLED_DATA_Y[idx],
      predictedY:
        this.#landscape === 'step-staircase'
          ? Math.round((primary.w1 * x + primary.w2) * 2) / 2
          : primary.w1 * x + primary.w2,
    }));

    const converged = racerSnaps.some((r) => r.settled);
    const finished =
      this.#step >= STEP_BUDGET ||
      (racerSnaps.length > 0 && racerSnaps.every((r) => r.settled || r.diverged || r.stalled));

    return {
      kind: 'loss-surface',
      step: this.#step,
      landscape: this.#landscape,
      learningRate: this.#learningRate,
      startW1: this.#startW1,
      startW2: this.#startW2,
      minW1: optW1,
      minW2: optW2,
      minLoss: optLoss,
      minima,
      stepBudget: STEP_BUDGET,
      gridWidth: res,
      gridDepth: res,
      xRange: [-SURFACE_WORLD_HALF, SURFACE_WORLD_HALF],
      zRange: [-SURFACE_WORLD_HALF, SURFACE_WORLD_HALF],
      heights,
      worldHeights,
      heightScale: 'linear',
      trajectories: racerSnaps.map((r) => ({
        id: r.id,
        label: r.label,
        colorKey: r.colorKey,
        points: r.trail3D,
        currentLoss: r.loss,
        gradNorm: r.gradNorm,
      })),
      racers: racerSnaps,
      activeRacerIds: [...this.#activeRacers],
      coupledSamples,
      primaryW1: primary.w1,
      primaryW2: primary.w2,
      primaryLoss: primary.loss,
      primaryGradNorm: primary.gradNorm,
      converged,
      stalledOnPlateau: primary.stalled,
      finished,
    };
  }

  private rebuildRacers(): void {
    this.#step = 0;
    this.#racers = [];
    const startsInside =
      nearestMinimum(minimaForLandscape(this.#landscape), this.#startW1, this.#startW2).distance <
      ARRIVAL_RADIUS;
    for (const id of this.#activeRacers) {
      const spec = RACER_SPECS.find((s) => s.id === id);
      if (!spec) continue;
      this.#racers.push({
        id: spec.id,
        label: spec.label,
        colorKey: spec.colorKey,
        w1: this.#startW1,
        w2: this.#startW2,
        vx: 0,
        vy: 0,
        sx: 0,
        sy: 0,
        t: 0,
        diverged: false,
        divergedStep: null,
        insideSince: startsInside ? 0 : null,
        history: [[this.#startW1, this.#startW2]],
      });
    }
  }
}

function clampWeight(v: number): number {
  return Math.max(-WEIGHT_DOMAIN_LIM * 0.96, Math.min(WEIGHT_DOMAIN_LIM * 0.96, v));
}

export function defaultLrForLandscape(kind: LandscapeKind): number {
  switch (kind) {
    case 'step-staircase':
      return 0.35;
    case 'smooth-bowl':
      return 0.32;
    case 'ravine':
      return 0.148;
    case 'saddle':
      return 0.24;
    case 'banana':
      return 0.08;
    case 'dual-minima':
      return 0.22;
  }
}

export function defaultStartForLandscape(kind: LandscapeKind): readonly [number, number] {
  switch (kind) {
    case 'step-staircase':
    case 'smooth-bowl':
      return [-1.35, 1.25];
    case 'ravine':
      return [-1.55, 1.15];
    case 'saddle':
      return [0.0004, 1.42]; // Whisper off the exact ridge: SGD lingers on the saddle while RMSProp/Adam turn 90° & escape!
    case 'banana':
      return [-1.35, 1.1];
    case 'dual-minima':
      return [-0.32, 1.38];
  }
}

/**
 * Where each smooth surface's minima are looked for. The search below moves each seed to the
 * exact spot, so these only need to be in the right basin.
 */
const MINIMUM_SEEDS: Record<Exclude<LandscapeKind, 'step-staircase'>, readonly (readonly [number, number])[]> = {
  'smooth-bowl': [[TRUE_SLOPE, TRUE_BIAS]],
  ravine: [[TRUE_SLOPE, TRUE_BIAS]],
  saddle: [
    [1.35, 0],
    [-1.35, 0],
  ],
  banana: [[0.85, 0.7225]],
  'dual-minima': [
    [1.05, -0.55],
    [-1.05, 0.55],
  ],
};

const MINIMA_CACHE = new Map<LandscapeKind, readonly LandscapeMinimum[]>();

/** The surface's second derivatives at a point, from central differences of the gradient. */
function hessianAt(kind: LandscapeKind, w1: number, w2: number): readonly [number, number, number] {
  const h = 1e-5;
  const gx1 = evaluateGradient(kind, w1 + h, w2);
  const gx0 = evaluateGradient(kind, w1 - h, w2);
  const gy1 = evaluateGradient(kind, w1, w2 + h);
  const gy0 = evaluateGradient(kind, w1, w2 - h);
  const a = (gx1[0] - gx0[0]) / (2 * h);
  const d = (gy1[1] - gy0[1]) / (2 * h);
  const b = ((gy1[0] - gy0[0]) / (2 * h) + (gx1[1] - gx0[1]) / (2 * h)) / 2;
  return [a, b, d];
}

/**
 * The smallest and largest curvature of the surface at a point (the eigenvalues of its Hessian).
 * Plain gradient descent diverges along a direction once the step size passes 2 / curvature.
 */
export function curvatureAt(kind: LandscapeKind, w1: number, w2: number): readonly [number, number] {
  const [a, b, d] = hessianAt(kind, w1, w2);
  const mean = (a + d) / 2;
  const spread = Math.hypot((a - d) / 2, b);
  return [mean - spread, mean + spread];
}

/** Newton's method from a seed: the point near it where the slope is zero. */
function refineMinimum(kind: LandscapeKind, seed: readonly [number, number]): readonly [number, number] {
  let [w1, w2] = seed;
  for (let i = 0; i < 40; i++) {
    const [g1, g2] = evaluateGradient(kind, w1, w2);
    if (Math.hypot(g1, g2) < 1e-13) break;
    const [a, b, d] = hessianAt(kind, w1, w2);
    const det = a * d - b * b;
    w1 -= (d * g1 - b * g2) / det;
    w2 -= (a * g2 - b * g1) / det;
  }
  const [g1, g2] = evaluateGradient(kind, w1, w2);
  const [low] = curvatureAt(kind, w1, w2);
  if (!(Math.hypot(g1, g2) < 1e-8) || !(low > 0)) {
    throw new Error(`No minimum of ${kind} near (${seed[0]}, ${seed[1]})`);
  }
  return [w1, w2];
}

/**
 * Every minimum of a surface, lowest first, found by search and not typed in. The staircase
 * has none: its lowest level is a whole terrace.
 */
export function minimaForLandscape(kind: LandscapeKind): readonly LandscapeMinimum[] {
  const cached = MINIMA_CACHE.get(kind);
  if (cached) return cached;
  let minima: LandscapeMinimum[] = [];
  if (kind !== 'step-staircase') {
    const found = MINIMUM_SEEDS[kind]
      .map((seed) => refineMinimum(kind, seed))
      .map(([w1, w2]) => ({ w1, w2, loss: evaluateLoss(kind, w1, w2) }))
      .sort((p, q) => p.loss - q.loss);
    const lowestLoss = found[0].loss;
    minima = found.map((m) => ({ ...m, lowest: m.loss - lowestLoss < 1e-9 }));
  }
  MINIMA_CACHE.set(kind, minima);
  return minima;
}

function nearestMinimum(
  minima: readonly LandscapeMinimum[],
  w1: number,
  w2: number,
): { readonly index: number; readonly distance: number } {
  let index = -1;
  let distance = Infinity;
  for (let i = 0; i < minima.length; i++) {
    const d = Math.hypot(w1 - minima[i].w1, w2 - minima[i].w2);
    if (d < distance) {
      distance = d;
      index = i;
    }
  }
  return { index, distance };
}

/** The lowest minimum; on the staircase, a point on the terrace with no mistakes. */
export function optimumForLandscape(kind: LandscapeKind): readonly [number, number] {
  const lowest = minimaForLandscape(kind)[0];
  return lowest ? [lowest.w1, lowest.w2] : [TRUE_SLOPE, TRUE_BIAS];
}

/** Evaluates scalar loss `L(w1, w2)` for the selected landscape. */
export function evaluateLoss(kind: LandscapeKind, w1: number, w2: number): number {
  const dw1 = w1 - TRUE_SLOPE;
  const dw2 = w2 - TRUE_BIAS;

  switch (kind) {
    case 'step-staircase': {
      // Discrete 0-1 threshold mistake count across 5 half-planes: flat terraces, zero slope!
      let mistakes = 0;
      for (const c of STAIRCASE_CONSTRAINTS) {
        if (c.a * w1 + c.b * w2 + c.c < 0) mistakes += 1;
      }
      return mistakes;
    }

    case 'smooth-bowl': {
      // Mean squared error over the six plotted points: the mean of (prediction − target)².
      let sum = 0;
      for (let i = 0; i < COUPLED_DATA_X.length; i++) {
        const err = w1 * COUPLED_DATA_X[i] + w2 - COUPLED_DATA_Y[i];
        sum += err * err;
      }
      return sum / COUPLED_DATA_X.length;
    }

    case 'ravine':
      // A canyon along w1: curvature 0.12 along the floor, 12.8 across it.
      return 0.06 * dw1 * dw1 + 6.4 * dw2 * dw2;

    case 'saddle': {
      // Saddle point at (0, 0): curves UP along w2 (+1.35 w2^2) and DOWN along w1 (-0.95 w1^2 + 0.26 w1^4)
      return 1.35 * w2 * w2 - 0.95 * w1 * w1 + 0.26 * w1 * w1 * w1 * w1 + 0.9;
    }

    case 'banana': {
      // Rosenbrock curved valley with minimum at (0.85, 0.85^2 = 0.7225)
      const a = 0.85 - w1;
      const b = w2 - w1 * w1;
      return 0.35 * a * a + 2.4 * b * b;
    }

    case 'dual-minima': {
      // Two basins either side of a ridge. The wells are centred at (±1.05, ∓0.55); the outer bowl
      // pulls the actual minima inward (see `minimaForLandscape`).
      const dGlobalSq = (w1 - 1.05) ** 2 + (w2 + 0.55) ** 2;
      const dLocalSq = (w1 + 1.05) ** 2 + (w2 - 0.55) ** 2;
      const base = 0.32 * (w1 * w1 + w2 * w2) + 1.35;
      return base - 1.42 * Math.exp(-1.35 * dGlobalSq) - 1.05 * Math.exp(-1.45 * dLocalSq);
    }
  }
}

/** Evaluates analytic gradient `[∂L/∂w1, ∂L/∂w2]` for the selected landscape. */
export function evaluateGradient(
  kind: LandscapeKind,
  w1: number,
  w2: number,
): readonly [number, number] {
  const dw1 = w1 - TRUE_SLOPE;
  const dw2 = w2 - TRUE_BIAS;

  switch (kind) {
    case 'step-staircase':
      // Flat discrete terraces have zero derivative everywhere almost surely!
      return [0, 0];

    case 'smooth-bowl': {
      let gw1 = 0;
      let gw2 = 0;
      const invN = 1 / COUPLED_DATA_X.length;
      for (let i = 0; i < COUPLED_DATA_X.length; i++) {
        const x = COUPLED_DATA_X[i];
        const err = w1 * x + w2 - COUPLED_DATA_Y[i];
        gw1 += 2 * err * x * invN;
        gw2 += 2 * err * invN;
      }
      return [gw1, gw2];
    }

    case 'ravine':
      return [0.12 * dw1, 12.8 * dw2];

    case 'saddle': {
      const gw1 = -1.9 * w1 + 1.04 * w1 * w1 * w1;
      const gw2 = 2.7 * w2;
      return [gw1, gw2];
    }

    case 'banana': {
      const gw1 = -0.7 * (0.85 - w1) - 9.6 * w1 * (w2 - w1 * w1);
      const gw2 = 4.8 * (w2 - w1 * w1);
      return [gw1, gw2];
    }

    case 'dual-minima': {
      const dGlobalSq = (w1 - 1.05) ** 2 + (w2 + 0.55) ** 2;
      const dLocalSq = (w1 + 1.05) ** 2 + (w2 - 0.55) ** 2;
      const eG = Math.exp(-1.35 * dGlobalSq);
      const eL = Math.exp(-1.45 * dLocalSq);
      const gw1 =
        0.64 * w1 +
        1.42 * 2.7 * (w1 - 1.05) * eG +
        1.05 * 2.9 * (w1 + 1.05) * eL;
      const gw2 =
        0.64 * w2 +
        1.42 * 2.7 * (w2 + 0.55) * eG +
        1.05 * 2.9 * (w2 - 0.55) * eL;
      return [gw1, gw2];
    }
  }
}

/** Smoothly compresses raw loss into bounded CAD drafting elevation `[SURFACE_BASE_Y .. SURFACE_MAX_WORLD_Y]`. */
export function lossToWorldY(kind: LandscapeKind, loss: number): number {
  const span = SURFACE_MAX_WORLD_Y - SURFACE_BASE_Y;
  if (kind === 'step-staircase') {
    return SURFACE_BASE_Y + Math.min(1, Math.max(0, loss / 5)) * (span * 0.88);
  }
  const scale =
    kind === 'ravine'
      ? 9.5
      : kind === 'banana'
        ? 8.0
        : kind === 'saddle'
          ? 3.8
          : kind === 'dual-minima'
            ? 2.6
            : 6.8;
  // Soft saturating compression keeps steep ravine/Rosenbrock rims inside the 3D CAD envelope
  const norm = Math.max(0, loss) / scale;
  const compressed = norm / (1 + 0.42 * norm);
  return SURFACE_BASE_Y + Math.min(1, compressed) * span;
}
