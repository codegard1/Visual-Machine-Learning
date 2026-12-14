import { describe, expect, it } from 'vitest';
import { SwapDuel } from './swapDuel';
import { Trainer } from './trainer';

describe('SwapDuel (#40)', () => {
  it('forks a ghost with the pre-swap components and scores both on one held-out set', () => {
    const live = new Trainer({ seed: 21 });
    for (let i = 0; i < 30; i++) live.trainStep();
    const weightsAtFork = live.getWeights();

    const duel = new SwapDuel(live, { horizon: 40, evalEvery: 10 });
    // Building the duel must not disturb the live run.
    expect(live.getWeights()).toEqual(weightsAtFork);
    expect(live.step).toBe(30);

    live.setHyperparameter('optimizer', 'adam');
    duel.begin(live, 'OPT ADAM', 'OPT SGD');
    const start = duel.status();
    expect(start.verdict).toBeNull();
    // Identical weights at the fork mean identical held-out loss.
    expect(start.challengerLoss).toBeCloseTo(start.defenderLoss, 6);

    let verdict = null;
    let calls = 0;
    while (verdict === null && calls < 100) {
      live.trainStep();
      verdict = duel.advance(live);
      calls++;
    }
    expect(calls).toBe(40);
    expect(duel.finished).toBe(true);
    expect(duel.ghostTrace).toHaveLength(40);
    const end = duel.status();
    expect(end.stepsElapsed).toBe(40);
    expect(Number.isFinite(end.margin)).toBe(true);
    expect(end.verdict).toBe(end.margin > 0.02 ? 'won' : end.margin < -0.02 ? 'lost' : 'draw');
    // Further calls are inert once the verdict is in.
    live.trainStep();
    expect(duel.advance(live)).toBeNull();
  });

  it('catches the ghost up when the live run advances several steps per call', () => {
    const live = new Trainer({ seed: 22 });
    const duel = new SwapDuel(live, { horizon: 30 });
    live.setHyperparameter('activation', 'relu');
    duel.begin(live, 'UNIT RELU', 'UNIT TANH');
    for (let i = 0; i < 16; i++) live.trainStep();
    expect(duel.advance(live)).toBeNull();
    expect(duel.status().stepsElapsed).toBe(16);
    for (let i = 0; i < 64; i++) live.trainStep();
    expect(duel.advance(live)).not.toBeNull();
    expect(duel.status().stepsElapsed).toBe(30);
    expect(duel.ghostTrace).toHaveLength(2);
  });

  it('declares a draw when nothing was actually swapped', () => {
    const live = new Trainer({ seed: 23 });
    const duel = new SwapDuel(live, { horizon: 20, drawMargin: 0.5 });
    duel.begin(live, 'SAME', 'SAME');
    let verdict = null;
    while (verdict === null) {
      live.trainStep();
      verdict = duel.advance(live);
    }
    expect(verdict).toBe('draw');
  });

  it('forks the ghost on the corpus the live run swapped to', () => {
    // 'names' has a different vocabulary size; 'observatory' has the same size but different text.
    for (const corpus of ['names', 'observatory'] as const) {
      const live = new Trainer({ seed: 4 });
      live.setHyperparameter('corpus', corpus);
      for (let i = 0; i < 5; i++) live.trainStep();
      const duel = new SwapDuel(live, { horizon: 10 });
      live.setHyperparameter('optimizer', 'adam');
      duel.begin(live, 'OPT ADAM', 'OPT SGD');
      const start = duel.status();
      expect(Number.isFinite(start.defenderLoss)).toBe(true);
      // Same weights on the same corpus score the same; a ghost on the wrong corpus would not.
      expect(start.challengerLoss).toBeCloseTo(start.defenderLoss, 6);
    }
  });
});
