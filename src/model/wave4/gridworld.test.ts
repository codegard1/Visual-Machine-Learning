import { describe, expect, it } from 'vitest';
import { DEFAULT_GRIDWORLD_CONFIG, GridWorldEngine } from './gridworld';

function bfsDistances(
  rows: number,
  cols: number,
  walls: readonly number[],
  goal: number,
): Int32Array {
  const wallSet = new Set(walls);
  const dist = new Int32Array(rows * cols).fill(-1);
  const queue: number[] = [goal];
  dist[goal] = 0;
  const deltas = [
    [-1, 0],
    [0, 1],
    [1, 0],
    [0, -1],
  ];

  for (let head = 0; head < queue.length; head++) {
    const idx = queue[head];
    const r = Math.floor(idx / cols);
    const c = idx % cols;
    for (const [dr, dc] of deltas) {
      const nr = r + dr;
      const nc = c + dc;
      if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
      const nextIdx = nr * cols + nc;
      if (wallSet.has(nextIdx) || dist[nextIdx] !== -1) continue;
      dist[nextIdx] = dist[idx] + 1;
      queue.push(nextIdx);
    }
  }
  return dist;
}

describe('GridWorldEngine (Wave 4 RL)', () => {
  it('converges Value Iteration to exact Bellman fixed point and shortest maze path', () => {
    const engine = new GridWorldEngine({ seed: 4001, algorithm: 'value-iteration' });
    const deltas: number[] = [];
    for (let i = 0; i < 40; i++) deltas.push(engine.trainStep());

    expect(deltas[deltas.length - 1]).toBeLessThan(1e-5);
    expect(deltas[0]).toBeGreaterThan(deltas[deltas.length - 1]);

    const snap = engine.snapshot();
    expect(snap.reachedGoal).toBe(true);
    expect(snap.agentPath[0]).toBe(0);
    expect(snap.agentPath[snap.agentPath.length - 1]).toBe(35);

    const { rows, cols, walls, goalIndex, gamma, stepReward, goalReward } =
      DEFAULT_GRIDWORLD_CONFIG;
    const dists = bfsDistances(rows, cols, walls, goalIndex);
    expect(snap.agentPath).toHaveLength(dists[0] + 1);
    expect(snap.episodeReturn).toBeCloseTo(snap.values[0], 5);

    for (let s = 0; s < rows * cols; s++) {
      if (snap.walls[s] === 1) {
        expect(snap.values[s]).toBe(0);
        expect(snap.policy[s]).toBe(-1);
      } else {
        const d = dists[s];
        const exact =
          goalReward * Math.pow(gamma, d) +
          stepReward * ((1 - Math.pow(gamma, d)) / (1 - gamma));
        expect(snap.values[s]).toBeCloseTo(exact, 4);
      }
    }
  });

  it('trains Q-Learning and TD(0) to navigate the maze and increase values near goal', () => {
    const qEngine = new GridWorldEngine({
      seed: 4002,
      algorithm: 'q-learning',
      alpha: 0.45,
      epsilon: 0.25,
    });
    for (let i = 0; i < 150; i++) qEngine.trainStep();
    const qSnap = qEngine.snapshot();

    // Adjacent open cell (29 or 34) should learn high discounted value near goal (35).
    expect(qSnap.values[35]).toBeCloseTo(1.0, 4);
    expect(Math.max(qSnap.values[29], qSnap.values[34])).toBeGreaterThan(0.75);
    expect(qSnap.values[34]).toBeGreaterThan(qSnap.values[0]);

    // Evaluating purely greedy policy after Q-learning training solves the maze.
    qEngine.setHyperparameter('epsilon', 0);
    qEngine.trainStep();
    const greedySnap = qEngine.snapshot();
    expect(greedySnap.reachedGoal).toBe(true);
    expect(greedySnap.agentPath[greedySnap.agentPath.length - 1]).toBe(35);
    expect(greedySnap.episodeReturn).toBeGreaterThan(0.25);

    const tdEngine = new GridWorldEngine({
      seed: 4003,
      algorithm: 'td0',
      alpha: 0.35,
      epsilon: 0.2,
    });
    for (let i = 0; i < 120; i++) tdEngine.trainStep();
    const tdSnap = tdEngine.snapshot();
    expect(tdSnap.values[35]).toBeCloseTo(1.0, 4);
    expect(Math.max(tdSnap.values[29], tdSnap.values[34])).toBeGreaterThan(0.6);
    expect(tdSnap.visitCounts[35]).toBeGreaterThan(10);
  });

  it('hydrates checkpoints atomically, continues deterministically, and validates hyperparameters', () => {
    const source = new GridWorldEngine({ seed: 12, algorithm: 'q-learning' });
    for (let i = 0; i < 15; i++) source.trainStep();
    const checkpoint = source.getWeights();

    const restored = new GridWorldEngine({ seed: 12, algorithm: 'q-learning' });
    restored.loadWeights(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());

    const before = restored.getWeights();
    expect(() => restored.loadWeights({ values: new Float32Array(1) })).toThrow(/exactly/);
    expect(() =>
      restored.loadWeights({ ...before, qTable: new Float32Array(2) }),
    ).toThrow(/length/);
    expect(restored.getWeights()).toEqual(before);

    expect(() => restored.setHyperparameter('algorithm', 'sarsa')).toThrow();
    expect(() => restored.setHyperparameter('gamma', 1)).toThrow();
    expect(() => restored.setHyperparameter('alpha', 0)).toThrow();
    expect(() => restored.setHyperparameter('epsilon', 1.5)).toThrow();
  });
});
