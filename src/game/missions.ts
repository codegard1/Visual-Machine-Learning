import type { DuelVerdict } from '../model/swapDuel';

/** `slot:value` id of a stage component, or `slot:*` for every component in a slot. */
export type ComponentId = string;

export type MissionObjective =
  | {
      readonly kind: 'reach-loss';
      /** Smoothed training loss to reach, from a fresh run. */
      readonly targetLoss: number;
      /** Steps allowed before the order fails. */
      readonly stepBudget: number;
      /** Components that must be mounted when the target is reached. */
      readonly requires?: readonly { readonly key: string; readonly anyOf: readonly string[]; readonly label: string }[];
    }
  | {
      readonly kind: 'win-duels';
      /** Duel wins needed while the order is active. */
      readonly wins: number;
      /** Only duels started by swapping this stage slot count. */
      readonly slot?: { readonly id: string; readonly label: string };
    };

export interface Mission {
  readonly id: string;
  readonly code: string;
  readonly title: string;
  readonly brief: string;
  readonly objective: MissionObjective;
  /** Components added to the campaign inventory on first completion. */
  readonly unlocks: readonly ComponentId[];
  readonly unlockLabel: string;
}

/**
 * Campaign for the Char-MLP stage. Targets and budgets are calibrated against
 * the default corpus at the default learning rate (first step at which the
 * smoothed loss crosses the target, over several seeds) so each order is
 * beatable with the components unlocked before it, but three stars are not
 * guaranteed.
 */
export const MISSIONS: readonly Mission[] = [
  {
    id: 'first-light',
    code: '01',
    title: 'FIRST LIGHT',
    brief: 'Bring the baseline pipeline online. Plain SGD will do; the learning rate is yours to tune.',
    objective: { kind: 'reach-loss', targetLoss: 2.8, stepBudget: 200 },
    unlocks: ['optimizer:momentum'],
    unlockLabel: 'MOMENTUM',
  },
  {
    id: 'heavy-ball',
    code: '02',
    title: 'HEAVY BALL',
    brief: 'Swap Momentum in mid-run and beat the ghost of your previous setup. If it overshoots, ease the learning rate down.',
    objective: { kind: 'win-duels', wins: 1 },
    unlocks: ['optimizer:rmsprop', 'activation:relu'],
    unlockLabel: 'RMSPROP + RELU',
  },
  {
    id: 'adaptive',
    code: '03',
    title: 'ADAPTIVE',
    brief: 'Per-parameter step sizes change the pace. Hit the target well inside the budget.',
    objective: { kind: 'reach-loss', targetLoss: 2.5, stepBudget: 180 },
    unlocks: ['optimizer:adam', 'activation:gelu'],
    unlockLabel: 'ADAM + GELU',
  },
  {
    id: 'rectified',
    code: '04',
    title: 'RECTIFIED',
    brief: 'Retire tanh. Finish with a ReLU or GELU hidden unit mounted.',
    objective: {
      kind: 'reach-loss',
      targetLoss: 2.45,
      stepBudget: 220,
      requires: [{ key: 'activation', anyOf: ['relu', 'gelu'], label: 'RELU OR GELU UNIT' }],
    },
    unlocks: ['lrPolicy:warmup', 'lrPolicy:cosine', 'lrPolicy:step', 'probe:*'],
    unlockLabel: 'LR SCHEDULES + EMBED PROBES',
  },
  {
    id: 'on-schedule',
    code: '05',
    title: 'ON SCHEDULE',
    brief: 'A fixed step size stalls late in a run. Let it train a while, then swap in a decaying LR policy and beat the ghost.',
    objective: { kind: 'win-duels', wins: 1, slot: { id: 'lrPolicy', label: 'LR POLICY' } },
    unlocks: ['lrPolicy:bandit', 'init:*'],
    unlockLabel: 'BANDIT LR + WEIGHT INITS',
  },
  {
    id: 'field-trials',
    code: '06',
    title: 'FIELD TRIALS',
    brief: 'Run controlled experiments: win three swap duels. Losing costs nothing but time.',
    objective: { kind: 'win-duels', wins: 3 },
    unlocks: ['activation:linear', 'corpus:*'],
    unlockLabel: 'LINEAR UNIT + ALL CORPORA',
  },
  {
    id: 'cold-start',
    code: '07',
    title: 'COLD START',
    brief: 'Start from a bad draw. Mount the Tiny or Wide weight init and still reach the target; a good optimizer can dig out.',
    objective: {
      kind: 'reach-loss',
      targetLoss: 2.5,
      stepBudget: 200,
      requires: [{ key: 'init', anyOf: ['tiny', 'wide'], label: 'TINY OR WIDE INIT' }],
    },
    unlocks: [],
    unlockLabel: '',
  },
  {
    id: 'linear-limit',
    code: '08',
    title: 'LINEAR LIMIT',
    brief: 'Remove the nonlinearity entirely and find out how far a linear model can go.',
    objective: {
      kind: 'reach-loss',
      targetLoss: 2.55,
      stepBudget: 220,
      requires: [{ key: 'activation', anyOf: ['linear'], label: 'LINEAR UNIT' }],
    },
    unlocks: ['model:*'],
    unlockLabel: 'ALL CORE MODELS',
  },
  {
    id: 'speedrun',
    code: '09',
    title: 'SPEEDRUN',
    brief: 'Everything is unlocked. Assemble the fastest pipeline you can.',
    objective: { kind: 'reach-loss', targetLoss: 2.3, stepBudget: 400 },
    unlocks: [],
    unlockLabel: '',
  },
  {
    id: 'master-draft',
    code: '10',
    title: 'MASTER DRAFT',
    brief: 'The hard one. Component choice alone will not get you there; swap and tune as you go.',
    objective: { kind: 'reach-loss', targetLoss: 2.22, stepBudget: 500 },
    unlocks: [],
    unlockLabel: '',
  },
];

export function missionById(id: string | null | undefined): Mission | null {
  return MISSIONS.find((m) => m.id === id) ?? null;
}

/** An order is available once every order before it has been completed. */
export function isMissionAvailable(missionId: string, completed: ReadonlySet<string>): boolean {
  const index = MISSIONS.findIndex((m) => m.id === missionId);
  if (index < 0) return false;
  return MISSIONS.slice(0, index).every((m) => completed.has(m.id));
}

export type MissionPhase = 'active' | 'complete' | 'failed';

export interface MissionRunState {
  readonly missionId: string;
  readonly phase: MissionPhase;
  readonly step: number;
  readonly loss: number;
  readonly duelWins: number;
  /** Stars earned (1..3) once complete, otherwise 0. */
  readonly stars: number;
  /** Requirement labels not currently satisfied. */
  readonly unmet: readonly string[];
}

export function startMission(mission: Mission): MissionRunState {
  return { missionId: mission.id, phase: 'active', step: 0, loss: Number.NaN, duelWins: 0, stars: 0, unmet: [] };
}

/** Stars for a loss target: fewer steps used earns more. */
export function starsForSteps(step: number, stepBudget: number): number {
  const used = step / Math.max(1, stepBudget);
  return used <= 0.6 ? 3 : used <= 0.8 ? 2 : 1;
}

/** Stars for a duel order: a wider winning margin earns more. */
export function starsForMargin(margin: number): number {
  return margin >= 0.1 ? 3 : margin >= 0.05 ? 2 : 1;
}

/** Advances an active order with the latest training telemetry. */
export function observeTraining(
  mission: Mission,
  state: MissionRunState,
  sample: { readonly step: number; readonly loss: number; readonly components: Readonly<Record<string, unknown>> },
): MissionRunState {
  if (state.phase !== 'active') return state;
  const objective = mission.objective;
  if (objective.kind !== 'reach-loss') return { ...state, step: sample.step, loss: sample.loss };

  const unmet = (objective.requires ?? [])
    .filter((r) => !r.anyOf.includes(String(sample.components[r.key])))
    .map((r) => r.label);
  const next = { ...state, step: sample.step, loss: sample.loss, unmet };
  if (sample.step > objective.stepBudget) return { ...next, phase: 'failed' };
  if (sample.step > 0 && Number.isFinite(sample.loss) && sample.loss <= objective.targetLoss && unmet.length === 0) {
    return { ...next, phase: 'complete', stars: starsForSteps(sample.step, objective.stepBudget) };
  }
  return next;
}

/** Advances an active order with a finished duel. */
export function observeDuel(
  mission: Mission,
  state: MissionRunState,
  duel: { readonly verdict: DuelVerdict; readonly margin: number; readonly slotId?: string },
): MissionRunState {
  if (state.phase !== 'active' || mission.objective.kind !== 'win-duels') return state;
  if (duel.verdict !== 'won') return state;
  if (mission.objective.slot && mission.objective.slot.id !== duel.slotId) return state;
  const duelWins = state.duelWins + 1;
  if (duelWins < mission.objective.wins) return { ...state, duelWins };
  return { ...state, duelWins, phase: 'complete', stars: starsForMargin(duel.margin) };
}

export function describeObjective(mission: Mission): string {
  const o = mission.objective;
  if (o.kind === 'win-duels') {
    const via = o.slot ? ` BY SWAPPING ${o.slot.label}` : '';
    return (o.wins === 1 ? 'WIN 1 SWAP DUEL' : `WIN ${o.wins} SWAP DUELS`) + via;
  }
  const req = (o.requires ?? []).map((r) => ` WITH ${r.label}`).join('');
  return `LOSS ≤ ${o.targetLoss.toFixed(2)} IN ${o.stepBudget} STEPS${req}`;
}
