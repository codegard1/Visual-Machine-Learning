import { describe, expect, it, vi } from 'vitest';
import { SecondaryFixtureScheduler } from './fixtureScheduler';

describe('SecondaryFixtureScheduler', () => {
  it('throttles tasks by minStepInterval and resets cleanly', () => {
    const probeRun = vi.fn();
    const optRun = vi.fn();
    const scheduler = new SecondaryFixtureScheduler({ maxFrameBudgetMs: 10 });
    scheduler.register({ id: 'probe', minStepInterval: 5, run: probeRun });
    scheduler.register({ id: 'optimizer', minStepInterval: 10, run: optRun });

    expect(scheduler.tick(0)).toEqual(['probe', 'optimizer']);
    expect(scheduler.tick(3)).toEqual([]);
    expect(scheduler.tick(5)).toEqual(['probe']);
    expect(scheduler.tick(10)).toEqual(['probe', 'optimizer']);

    scheduler.resetSteps();
    expect(scheduler.tick(11)).toEqual(['probe', 'optimizer']);
  });

  it('defers remaining tasks once the per-frame wall-clock budget is exceeded', () => {
    let clock = 0;
    const scheduler = new SecondaryFixtureScheduler({
      maxFrameBudgetMs: 2.0,
      nowFn: () => clock,
    });
    const slowRun = vi.fn(() => {
      clock += 2.5;
    });
    const secondRun = vi.fn();

    scheduler.register({ id: 'slow', minStepInterval: 1, run: slowRun });
    scheduler.register({ id: 'second', minStepInterval: 1, run: secondRun });

    // First task runs and exhausts the 2ms budget; second task is deferred to next tick
    expect(scheduler.tick(1)).toEqual(['slow']);
    expect(secondRun).not.toHaveBeenCalled();

    // Next tick: slow is not due yet (step 1 already ran), so second runs immediately
    expect(scheduler.tick(1)).toEqual(['second']);
    expect(secondRun).toHaveBeenCalledTimes(1);
  });
});
