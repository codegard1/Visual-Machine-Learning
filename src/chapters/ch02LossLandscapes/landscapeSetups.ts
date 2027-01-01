import type { Chapter02BeatId, LandscapeKind, OptimizerRacerId } from '../types';

export const ALL_RACERS: readonly OptimizerRacerId[] = ['sgd', 'momentum', 'rmsprop', 'adam'];

/** What a beat opens on. The chapter applies these, and the tests measure from these. */
export interface LandscapeSetup {
  readonly landscape: LandscapeKind;
  /** Omitted on the staircase, where no step moves anything. */
  readonly learningRate?: number;
  readonly activeRacers: readonly OptimizerRacerId[];
  readonly startW1: number;
  readonly startW2: number;
}

export const BEAT_SETUPS: Record<Chapter02BeatId, LandscapeSetup> = {
  '01-staircase': { landscape: 'step-staircase', activeRacers: ['sgd'], startW1: -1.35, startW2: 1.25 },
  // Part-way up the bowl, so an overshoot has room to be watched growing before it leaves the map.
  '02-bowl': { landscape: 'smooth-bowl', learningRate: 0.32, activeRacers: ['sgd'], startW1: -0.4, startW2: 0.5 },
  '03-ravine': { landscape: 'ravine', learningRate: 0.148, activeRacers: ['sgd'], startW1: -1.55, startW2: 1.15 },
  '04-optimizers': { landscape: 'ravine', learningRate: 0.148, activeRacers: ALL_RACERS, startW1: -1.55, startW2: 1.15 },
};

/**
 * Beat 02's step sizes, named for what each does from that beat's start. The names are
 * claims: `lossLandscape.claims.test.ts` runs every one and fails if a name stops fitting.
 */
export const BOWL_STEP_SIZES = [
  { lr: 0.08, label: 'CREEP' },
  { lr: 0.32, label: 'STEADY' },
  { lr: 0.94, label: 'ZIG-ZAG' },
  { lr: 1.12, label: 'EXPLODE' },
] as const;

/** Beat 03's step sizes for plain gradient descent in the ravine, named the same way. */
export const RAVINE_STEP_SIZES = [
  { lr: 0.04, label: 'CRAWL' },
  { lr: 0.148, label: 'WALL BOUNCE' },
  { lr: 0.162, label: 'DIVERGE' },
] as const;
