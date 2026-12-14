import type { HyperparameterSpec } from '../telemetry/types';
import type { StageClocks } from './stageRecord';
import { lrScheduleMultiplier, type TrainerOptimizerKind } from './trainer';

/** Update rules a core can mount in the OPTIMIZER slot. */
export type SlotOptimizerKind = TrainerOptimizerKind;
/** Deterministic schedules a core can mount in the LR POLICY slot. */
export type SlotLrPolicy = 'fixed' | 'warmup' | 'cosine' | 'step';

export const SLOT_OPTIMIZER_KINDS: readonly SlotOptimizerKind[] = ['sgd', 'momentum', 'rmsprop', 'adam'];
export const SLOT_LR_POLICIES: readonly SlotLrPolicy[] = ['fixed', 'warmup', 'cosine', 'step'];

const BETA1 = 0.9;
const BETA2 = 0.999;
const EPS = 1e-8;

/**
 * Stage-slot hyperparameters shared by the cores that train with
 * {@link SlotOptimizer}. Adam is their baseline: their default learning rates
 * were tuned for it.
 */
export const SLOT_OPTIMIZER_SPECS: readonly HyperparameterSpec[] = [
  {
    kind: 'select',
    key: 'optimizer',
    label: 'Optimizer',
    options: [
      { value: 'adam', label: 'Adam (Baseline)' },
      { value: 'rmsprop', label: 'RMSProp' },
      { value: 'momentum', label: 'Momentum' },
      { value: 'sgd', label: 'SGD' },
    ],
    defaultValue: 'adam',
  },
  {
    kind: 'select',
    key: 'lrPolicy',
    label: 'LR policy',
    options: [
      { value: 'fixed', label: 'Fixed (Baseline)' },
      { value: 'warmup', label: 'Warmup Ramp' },
      { value: 'cosine', label: 'Cosine Anneal' },
      { value: 'step', label: 'Step Decay' },
    ],
    defaultValue: 'fixed',
  },
];

export const SLOT_OPTIMIZER_DEFAULTS = { optimizer: 'adam', lrPolicy: 'fixed' } as const;

/**
 * Swappable update rule over a flat parameter vector. The owning engine keeps
 * two moment buffers (`m`, `v`) the size of its parameter count; this class
 * decides how they are used. Swapping the rule or the schedule mid-run keeps
 * the weights and clears only the optimizer state.
 */
export class SlotOptimizer {
  #kind: SlotOptimizerKind;
  #lrPolicy: SlotLrPolicy;
  /** Updates applied since the rule was mounted (Adam bias correction). */
  #ruleSteps = 0;
  /** Updates applied since the LR policy was mounted. */
  #policySteps = 0;
  #lr = 0;
  #bias1 = 1;
  #bias2 = 1;

  constructor(kind: SlotOptimizerKind = 'adam', lrPolicy: SlotLrPolicy = 'fixed') {
    this.#kind = SLOT_OPTIMIZER_KINDS.includes(kind) ? kind : 'adam';
    this.#lrPolicy = SLOT_LR_POLICIES.includes(lrPolicy) ? lrPolicy : 'fixed';
  }

  get kind(): SlotOptimizerKind {
    return this.#kind;
  }

  get lrPolicy(): SlotLrPolicy {
    return this.#lrPolicy;
  }

  /** Current multiplier the LR policy applies to the base learning rate. */
  get lrMultiplier(): number {
    return lrScheduleMultiplier(this.#lrPolicy, this.#policySteps);
  }

  /**
   * Handles the `optimizer` and `lrPolicy` hyperparameters. Returns `false`
   * for any other key so the engine can continue with its own.
   */
  setHyperparameter(key: string, value: unknown, m: Float32Array, v: Float32Array): boolean {
    if (key === 'optimizer') {
      if (!SLOT_OPTIMIZER_KINDS.includes(value as SlotOptimizerKind)) {
        throw new Error(`Unknown optimizer "${String(value)}"`);
      }
      if (value !== this.#kind) {
        this.#kind = value as SlotOptimizerKind;
        this.#ruleSteps = 0;
        m.fill(0);
        v.fill(0);
      }
      return true;
    }
    if (key === 'lrPolicy') {
      if (!SLOT_LR_POLICIES.includes(value as SlotLrPolicy)) {
        throw new Error(`Unknown LR policy "${String(value)}"`);
      }
      if (value !== this.#lrPolicy) {
        this.#lrPolicy = value as SlotLrPolicy;
        this.#policySteps = 0;
      }
      return true;
    }
    return false;
  }

  /** Realigns the clocks after weights from `step` updates were loaded. */
  syncToStep(step: number): void {
    const s = Math.max(0, Math.round(step));
    this.#ruleSteps = s;
    this.#policySteps = s;
  }

  get clocks(): StageClocks {
    return { ruleSteps: this.#ruleSteps, policySteps: this.#policySteps };
  }

  /** Restores clocks captured with a checkpoint, after `syncToStep`. */
  setClocks(clocks: StageClocks): void {
    this.#ruleSteps = Math.max(0, Math.round(clocks.ruleSteps));
    this.#policySteps = Math.max(0, Math.round(clocks.policySteps));
  }

  /** Call once per training step, before the per-parameter updates. */
  beginStep(learningRate: number): void {
    this.#lr = learningRate * this.lrMultiplier;
    this.#ruleSteps++;
    this.#policySteps++;
    this.#bias1 = 1 - Math.pow(BETA1, this.#ruleSteps);
    this.#bias2 = 1 - Math.pow(BETA2, this.#ruleSteps);
  }

  /** Amount to subtract from parameter `index` given its gradient `g`. */
  delta(index: number, g: number, m: Float32Array, v: Float32Array): number {
    switch (this.#kind) {
      case 'sgd':
        return this.#lr * g;
      case 'momentum': {
        const vel = BETA1 * m[index] + g;
        m[index] = vel;
        return this.#lr * vel;
      }
      case 'rmsprop': {
        const sq = 0.9 * v[index] + 0.1 * g * g;
        v[index] = sq;
        return (this.#lr * g) / (Math.sqrt(sq) + EPS);
      }
      default: {
        const mi = BETA1 * m[index] + (1 - BETA1) * g;
        const vi = BETA2 * v[index] + (1 - BETA2) * g * g;
        m[index] = mi;
        v[index] = vi;
        return (this.#lr * (mi / this.#bias1)) / (Math.sqrt(vi / this.#bias2) + EPS);
      }
    }
  }
}
