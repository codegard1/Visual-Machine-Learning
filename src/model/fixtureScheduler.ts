export interface SecondaryFixtureTask {
  readonly id: string;
  /** Minimum training step delta between updates (default 1). */
  readonly minStepInterval: number;
  /** Runs the secondary fixture update for the given step. */
  run(step: number): void;
}

export interface SecondaryFixtureSchedulerOptions {
  /** Maximum total wall-clock milliseconds per tick spent on secondary fixtures (default 2.0ms). */
  readonly maxFrameBudgetMs?: number;
  /** Monotonic clock for deterministic testing. */
  readonly nowFn?: () => number;
}

/**
 * Throttles secondary pipeline fixture updates (Embedding Probe, Optimizer loss-slice,
 * Bandit gauge) by step cadence and per-frame wall-clock budget so fast training loops
 * never stall on secondary visualizations.
 */
export class SecondaryFixtureScheduler {
  private readonly maxFrameBudgetMs: number;
  private readonly nowFn: () => number;
  private readonly tasks = new Map<
    string,
    {
      readonly task: SecondaryFixtureTask;
      lastRunStep: number;
    }
  >();

  constructor(options: SecondaryFixtureSchedulerOptions = {}) {
    this.maxFrameBudgetMs = options.maxFrameBudgetMs ?? 2.0;
    this.nowFn = options.nowFn ?? (() => (typeof performance !== 'undefined' ? performance.now() : Date.now()));
  }

  register(task: SecondaryFixtureTask): void {
    this.tasks.set(task.id, { task, lastRunStep: -Infinity });
  }

  unregister(id: string): void {
    this.tasks.delete(id);
  }

  clear(): void {
    this.tasks.clear();
  }

  resetSteps(): void {
    for (const entry of this.tasks.values()) {
      entry.lastRunStep = -Infinity;
    }
  }

  /**
   * Executes due secondary tasks within `maxFrameBudgetMs`.
   * Returns IDs of tasks that ran during this tick.
   */
  tick(step: number, forceAll = false): string[] {
    const startMs = this.nowFn();
    const executed: string[] = [];

    for (const entry of this.tasks.values()) {
      const due = forceAll || step - entry.lastRunStep >= entry.task.minStepInterval;
      if (!due) continue;

      if (!forceAll && executed.length > 0 && this.nowFn() - startMs >= this.maxFrameBudgetMs) {
        break;
      }

      entry.task.run(step);
      entry.lastRunStep = step;
      executed.push(entry.task.id);
    }

    return executed;
  }
}
