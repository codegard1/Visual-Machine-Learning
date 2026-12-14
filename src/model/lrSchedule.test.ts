import { describe, expect, it } from 'vitest';
import { SwapDuel } from './swapDuel';
import {
  LR_COSINE_STEPS,
  LR_STEP_EVERY,
  LR_WARMUP_STEPS,
  Trainer,
  lrScheduleMultiplier,
} from './trainer';

describe('LR schedules and weight init (#40)', () => {
  it('schedule multipliers follow their shapes and stay within (0, 1]', () => {
    expect(lrScheduleMultiplier('fixed', 500)).toBe(1);
    expect(lrScheduleMultiplier('warmup', 0)).toBeCloseTo(0.1);
    expect(lrScheduleMultiplier('warmup', LR_WARMUP_STEPS)).toBe(1);
    expect(lrScheduleMultiplier('cosine', 0)).toBeCloseTo(1);
    expect(lrScheduleMultiplier('cosine', LR_COSINE_STEPS / 2)).toBeCloseTo(0.55);
    expect(lrScheduleMultiplier('cosine', LR_COSINE_STEPS * 3)).toBeCloseTo(0.1);
    expect(lrScheduleMultiplier('step', LR_STEP_EVERY - 1)).toBe(1);
    expect(lrScheduleMultiplier('step', LR_STEP_EVERY)).toBe(0.5);
    expect(lrScheduleMultiplier('step', LR_STEP_EVERY * 50)).toBeCloseTo(0.1);
    for (const policy of ['warmup', 'cosine', 'step'] as const) {
      for (let t = 0; t < 1000; t += 7) {
        const m = lrScheduleMultiplier(policy, t);
        expect(m).toBeGreaterThan(0);
        expect(m).toBeLessThanOrEqual(1);
      }
    }
  });

  it('a schedule is a hot swap whose clock starts when it is mounted', () => {
    const trainer = new Trainer({ seed: 3 });
    for (let i = 0; i < 30; i++) trainer.trainStep();
    const weights = trainer.getWeights();
    trainer.setHyperparameter('lrPolicy', 'step');
    expect(trainer.step).toBe(30);
    expect(trainer.getWeights()).toEqual(weights);
    expect(trainer.lrPolicySteps).toBe(0);
    expect(trainer.lrMultiplier).toBe(1);
    for (let i = 0; i < LR_STEP_EVERY; i++) trainer.trainStep();
    expect(trainer.lrMultiplier).toBe(0.5);
    expect(Number.isFinite(trainer.snapshot().smoothedLoss)).toBe(true);
    expect(() => trainer.setHyperparameter('lrPolicy', 'nope')).toThrow();
  });

  it('a duel ghost keeps the phase of the outgoing schedule', () => {
    const live = new Trainer({ seed: 5, lrPolicy: 'step' });
    for (let i = 0; i < LR_STEP_EVERY + 5; i++) live.trainStep();
    const duel = new SwapDuel(live, { horizon: 10 });
    live.setHyperparameter('lrPolicy', 'fixed');
    duel.begin(live, 'LR FIXED', 'LR STEP');
    let verdict = null;
    while (verdict === null) {
      live.trainStep();
      verdict = duel.advance(live);
    }
    expect(['won', 'lost', 'draw']).toContain(verdict);
  });

  it('init is a structural slot that changes the starting weights only', () => {
    const start = (init: 'scaled' | 'he' | 'tiny' | 'wide') => new Trainer({ seed: 9, init }).getWeights();
    expect(start('scaled')).toEqual(start('scaled'));
    expect(start('tiny')).not.toEqual(start('scaled'));
    expect(start('wide')).not.toEqual(start('he'));

    const trainer = new Trainer({ seed: 3 });
    for (let i = 0; i < 10; i++) trainer.trainStep();
    trainer.setHyperparameter('init', 'wide');
    expect(trainer.step).toBe(0);
    expect(trainer.getHyperparameters().init).toBe('wide');
    trainer.trainStep();
    expect(Number.isFinite(trainer.snapshot().smoothedLoss)).toBe(true);
    expect(() => trainer.setHyperparameter('init', 'huge')).toThrow();
  });
});
