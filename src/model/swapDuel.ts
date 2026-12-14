import { Trainer } from './trainer';

export type DuelVerdict = 'won' | 'lost' | 'draw';

export interface SwapDuelOptions {
  /** Number of training steps both sides get before the verdict (default 120). */
  readonly horizon?: number;
  /** Held-out minibatches both sides are scored on (default 8). */
  readonly evalBatches?: number;
  /** Margin in held-out loss below which the duel is a draw (default 0.02). */
  readonly drawMargin?: number;
  /** Steps between interim held-out evaluations (default 10). */
  readonly evalEvery?: number;
}

export interface SwapDuelStatus {
  readonly challenger: string;
  readonly defender: string;
  readonly stepsElapsed: number;
  readonly horizon: number;
  /** Held-out loss of the live run that received the swap. */
  readonly challengerLoss: number;
  /** Held-out loss of the ghost still training with the pre-swap components. */
  readonly defenderLoss: number;
  /** `defenderLoss - challengerLoss`; positive means the swap is ahead. */
  readonly margin: number;
  readonly verdict: DuelVerdict | null;
}

/**
 * A/B duel between a live trainer that just had a component swapped and a
 * "ghost" forked from it the moment before the swap.
 *
 * Construct it BEFORE applying the swap (so the ghost inherits the pre-swap
 * components, weights and optimizer state), then call `begin` once the swap has
 * been applied. Both sides train for `horizon` steps and are scored on the same
 * held-out examples, which separates the effect of the swap from the progress
 * the run would have made anyway.
 */
export class SwapDuel {
  readonly horizon: number;
  readonly #ghost: Trainer;
  readonly #evalContexts: Int32Array;
  readonly #evalTargets: Int32Array;
  readonly #evalCount: number;
  readonly #drawMargin: number;
  readonly #evalEvery: number;
  readonly #ghostTrace: number[] = [];
  #challenger = '';
  #defender = '';
  #startStep = 0;
  #started = false;
  #ghostSteps = 0;
  #lastEvalStep = -1;
  #challengerLoss = Number.NaN;
  #defenderLoss = Number.NaN;
  #verdict: DuelVerdict | null = null;

  constructor(live: Trainer, options: SwapDuelOptions = {}) {
    this.horizon = Math.max(1, Math.round(options.horizon ?? 120));
    this.#drawMargin = Math.max(0, options.drawMargin ?? 0.02);
    this.#evalEvery = Math.max(1, Math.round(options.evalEvery ?? 10));

    const ghost = new Trainer({
      ...live.config,
      // `config` keeps the corpus the trainer was built with; a CORPUS swap changes these two.
      corpusId: live.corpusId,
      corpus: live.corpusText,
      seed: (live.config.seed ^ 0x5bd1e995) >>> 0,
      hiddenLayers: live.hiddenLayers,
      learningRate: live.learningRate,
      optimizer: live.optimizer,
      activation: live.activation,
      lrPolicy: live.lrPolicy,
    });
    ghost.loadWeights(live.getWeights());
    ghost.loadOptimizerState(live.getOptimizerState());
    ghost.setLrPolicySteps(live.lrPolicySteps);
    this.#ghost = ghost;

    // The ghost's sampler draws the held-out set; both sides are scored on it.
    const batches = Math.max(1, Math.round(options.evalBatches ?? 8));
    const { batchSize, contextSize } = ghost.config;
    this.#evalCount = batches * batchSize;
    this.#evalContexts = new Int32Array(this.#evalCount * contextSize);
    this.#evalTargets = new Int32Array(this.#evalCount);
    for (let b = 0; b < batches; b++) {
      const batch = ghost.sampleBatch();
      this.#evalContexts.set(batch.contexts, b * batchSize * contextSize);
      this.#evalTargets.set(batch.targets, b * batchSize);
    }
  }

  get started(): boolean {
    return this.#started;
  }

  get finished(): boolean {
    return this.#verdict !== null;
  }

  /** Ghost minibatch loss, one sample per `advance` call (aligned with the live metric trace). */
  get ghostTrace(): readonly number[] {
    return this.#ghostTrace;
  }

  /** Starts the clock once the swap has been applied to `live`. */
  begin(live: Trainer, challenger: string, defender: string): void {
    this.#challenger = challenger;
    this.#defender = defender;
    this.#startStep = live.step;
    this.#started = true;
    this.evaluate(live, 0);
  }

  /**
   * Trains the ghost up to the live run's progress and refreshes the score.
   * Returns the verdict on the call that ends the duel, otherwise `null`.
   */
  advance(live: Trainer): DuelVerdict | null {
    if (!this.#started || this.#verdict !== null) return null;
    const elapsed = Math.min(this.horizon, Math.max(0, live.step - this.#startStep));
    const ghostElapsed = this.#ghostSteps;
    if (this.#ghost.learningRate !== live.learningRate) {
      this.#ghost.setHyperparameter('learningRate', live.learningRate);
    }
    for (let s = ghostElapsed; s < elapsed; s++) this.#ghost.trainStep();
    this.#ghostSteps = elapsed;
    if (elapsed > ghostElapsed) this.#ghostTrace.push(this.#ghost.loss);

    const done = elapsed >= this.horizon;
    if (done || elapsed - this.#lastEvalStep >= this.#evalEvery) this.evaluate(live, elapsed);
    if (!done) return null;

    // A side whose loss blew up loses; NaN would otherwise fail both comparisons and read as a draw.
    const challengerOk = Number.isFinite(this.#challengerLoss);
    const defenderOk = Number.isFinite(this.#defenderLoss);
    const margin = this.#defenderLoss - this.#challengerLoss;
    if (!challengerOk || !defenderOk) this.#verdict = challengerOk ? 'won' : defenderOk ? 'lost' : 'draw';
    else this.#verdict = margin > this.#drawMargin ? 'won' : margin < -this.#drawMargin ? 'lost' : 'draw';
    return this.#verdict;
  }

  status(): SwapDuelStatus {
    return {
      challenger: this.#challenger,
      defender: this.#defender,
      stepsElapsed: this.#ghostSteps,
      horizon: this.horizon,
      challengerLoss: this.#challengerLoss,
      defenderLoss: this.#defenderLoss,
      margin: this.#defenderLoss - this.#challengerLoss,
      verdict: this.#verdict,
    };
  }

  private evaluate(live: Trainer, elapsed: number): void {
    this.#lastEvalStep = elapsed;
    this.#challengerLoss = heldOutLoss(live, this.#evalContexts, this.#evalTargets, this.#evalCount);
    this.#defenderLoss = heldOutLoss(this.#ghost, this.#evalContexts, this.#evalTargets, this.#evalCount);
  }
}

function heldOutLoss(trainer: Trainer, contexts: Int32Array, targets: Int32Array, count: number): number {
  const cache = trainer.model.forward(contexts, count);
  return trainer.model.loss(cache, targets);
}
