import { Rng } from '../model/rng';
import type { GridWorldPayload } from '../telemetry/types';
import type { FixtureSequence } from './types';

const ROWS = 6;
const COLS = 6;
const STEP_COUNT = 20;

// 6x6 maze walls (row-major)
const WALL_INDICES = new Set([7, 8, 13, 21, 22, 27]);
const GOAL_INDEX = 35; // bottom-right (5, 5)
const PATH_PREFIX = [0, 1, 2, 3, 9, 15, 16, 17, 23, 29, 35];

/** Creates a deterministic 6x6 GridWorld value/policy sequence for Wave 4 isolated testing. */
export function createGridWorldFixture(seed = 505): FixtureSequence<GridWorldPayload> {
  const walls = new Uint8Array(ROWS * COLS);
  for (const idx of WALL_INDICES) walls[idx] = 1;

  return {
    id: 'gridworld-maze',
    label: '6x6 CAD Maze Value Iteration',
    kind: 'gridworld',
    stepCount: STEP_COUNT,
    getStep(stepIndex: number): GridWorldPayload {
      const step = Math.max(0, Math.min(STEP_COUNT - 1, Math.trunc(stepIndex)));
      const rng = new Rng((seed + step * 131) >>> 0);
      const t = step / Math.max(1, STEP_COUNT - 1);

      const values = new Float32Array(ROWS * COLS);
      const policy = new Int8Array(ROWS * COLS).fill(-1);
      const goalRow = Math.floor(GOAL_INDEX / COLS);
      const goalCol = GOAL_INDEX % COLS;

      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const idx = r * COLS + c;
          if (walls[idx] === 1) {
            values[idx] = 0;
            policy[idx] = -1;
            continue;
          }
          const dist = Math.abs(goalRow - r) + Math.abs(goalCol - c);
          const convergedValue = Math.pow(0.88, dist);
          values[idx] = convergedValue * (0.2 + 0.8 * t) + rng.next() * 0.03 * (1 - t);

          if (idx === GOAL_INDEX) {
            policy[idx] = -1;
          } else {
            // Greedy direction toward goal (0=N, 1=E, 2=S, 3=W)
            policy[idx] = goalCol - c >= goalRow - r ? 1 : 2;
          }
        }
      }

      const pathLength = Math.min(PATH_PREFIX.length, 2 + Math.floor(t * (PATH_PREFIX.length - 1)));
      return {
        kind: 'gridworld',
        step,
        rows: ROWS,
        cols: COLS,
        values,
        policy,
        walls: walls.slice(),
        goalIndex: GOAL_INDEX,
        agentPath: PATH_PREFIX.slice(0, pathLength),
      };
    },
  };
}
