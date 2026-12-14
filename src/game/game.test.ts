import { describe, expect, it } from 'vitest';
import { STAGE_SLOTS } from '../model/pipelineStage';
import { CHAR_MLP_DESCRIPTOR } from '../model/registry';
import {
  completedMissionIds,
  describeObjective,
  duelXp,
  EMPTY_PROGRESS,
  GameProgressStore,
  isComponentAvailable,
  isMissionAvailable,
  missionById,
  MISSIONS,
  observeDuel,
  observeTraining,
  rankFor,
  rankedMatchups,
  recordDuel,
  recordMission,
  sanitizeProgress,
  starsForSteps,
  startMission,
  unlockedComponents,
  type GameProgress,
} from './index';

const campaign: GameProgress = { ...EMPTY_PROGRESS, mode: 'campaign' };

describe('campaign missions (#40)', () => {
  it('every unlock names a real stage component or a whole slot', () => {
    const slotIds = new Set<string>(STAGE_SLOTS.map((s) => s.id));
    for (const mission of MISSIONS) {
      expect(describeObjective(mission).length).toBeGreaterThan(0);
      for (const unlock of mission.unlocks) {
        const [slot, value] = unlock.split(':');
        expect(slotIds.has(slot)).toBe(true);
        if (value === '*' || slot === 'model') continue;
        const spec = CHAR_MLP_DESCRIPTOR.hyperparameters.find((h) => h.key === slot);
        expect(spec?.kind === 'select' && spec.options.some((o) => o.value === value)).toBe(true);
      }
    }
  });

  it('orders open in sequence', () => {
    expect(isMissionAvailable(MISSIONS[0].id, new Set())).toBe(true);
    expect(isMissionAvailable(MISSIONS[1].id, new Set())).toBe(false);
    expect(isMissionAvailable(MISSIONS[1].id, new Set([MISSIONS[0].id]))).toBe(true);
    expect(isMissionAvailable('nope', new Set())).toBe(false);
  });

  it('a loss order completes inside the budget, fails past it, and enforces required components', () => {
    const first = missionById('first-light')!;
    let run = startMission(first);
    run = observeTraining(first, run, { step: 50, loss: 3.1, components: {} });
    expect(run.phase).toBe('active');
    run = observeTraining(first, run, { step: 90, loss: 2.79, components: {} });
    expect(run.phase).toBe('complete');
    expect(run.stars).toBe(3);
    // A finished order ignores further telemetry.
    expect(observeTraining(first, run, { step: 999, loss: 9, components: {} })).toBe(run);

    const late = observeTraining(first, startMission(first), { step: 201, loss: 2.0, components: {} });
    expect(late.phase).toBe('failed');

    const rectified = missionById('rectified')!;
    const wrongUnit = observeTraining(rectified, startMission(rectified), {
      step: 100,
      loss: 2.0,
      components: { activation: 'tanh' },
    });
    expect(wrongUnit.phase).toBe('active');
    expect(wrongUnit.unmet).toHaveLength(1);
    const rightUnit = observeTraining(rectified, wrongUnit, {
      step: 101,
      loss: 2.0,
      components: { activation: 'gelu' },
    });
    expect(rightUnit.phase).toBe('complete');
    expect(starsForSteps(200, 220)).toBe(1);
  });

  it('a duel order counts wins only', () => {
    const trials = missionById('field-trials')!;
    let run = startMission(trials);
    run = observeDuel(trials, run, { verdict: 'lost', margin: -0.2 });
    run = observeDuel(trials, run, { verdict: 'draw', margin: 0 });
    expect(run.duelWins).toBe(0);
    run = observeDuel(trials, run, { verdict: 'won', margin: 0.03 });
    run = observeDuel(trials, run, { verdict: 'won', margin: 0.03 });
    expect(run.phase).toBe('active');
    run = observeDuel(trials, run, { verdict: 'won', margin: 0.12 });
    expect(run.phase).toBe('complete');
    expect(run.stars).toBe(3);
    // Loss orders are not advanced by duels.
    const first = missionById('first-light')!;
    expect(observeDuel(first, startMission(first), { verdict: 'won', margin: 1 }).phase).toBe('active');
  });
});

describe('game progress (#40)', () => {
  it('free play allows everything; the campaign allows baselines plus earned components', () => {
    expect(isComponentAvailable(EMPTY_PROGRESS, 'optimizer', 'adam', 'sgd')).toBe(true);
    expect(isComponentAvailable(campaign, 'optimizer', 'sgd', 'sgd')).toBe(true);
    expect(isComponentAvailable(campaign, 'optimizer', 'momentum', 'sgd')).toBe(false);

    const afterFirst = recordMission(campaign, MISSIONS[0], 2);
    expect(afterFirst.firstClear).toBe(true);
    expect(afterFirst.xpGained).toBe(100);
    expect(isComponentAvailable(afterFirst.progress, 'optimizer', 'momentum', 'sgd')).toBe(true);
    expect(isComponentAvailable(afterFirst.progress, 'optimizer', 'adam', 'sgd')).toBe(false);
    expect(isComponentAvailable(afterFirst.progress, 'probe', 'pca-svd', 'none')).toBe(false);

    // Replays only pay for improvement and never lower the record.
    const worse = recordMission(afterFirst.progress, MISSIONS[0], 1);
    expect(worse.xpGained).toBe(0);
    expect(worse.progress.missions[MISSIONS[0].id].stars).toBe(2);
    const better = recordMission(afterFirst.progress, MISSIONS[0], 3);
    expect(better.xpGained).toBe(50);
    expect(better.firstClear).toBe(false);

    // Slot wildcards unlock every component in the slot.
    let all = campaign;
    for (const mission of MISSIONS) all = recordMission(all, mission, 1).progress;
    expect(completedMissionIds(all).size).toBe(MISSIONS.length);
    expect(unlockedComponents(all).has('probe:*')).toBe(true);
    expect(isComponentAvailable(all, 'probe', 'pca-svd', 'none')).toBe(true);
    expect(isComponentAvailable(all, 'model', 'tiny-transformer', 'char-mlp')).toBe(true);
  });

  it('scores duels and ranks', () => {
    expect(duelXp('won', 0.3)).toBe(60);
    expect(duelXp('won', 0.05)).toBe(30);
    expect(duelXp('draw', 0)).toBe(5);
    expect(duelXp('lost', -0.4)).toBe(2);
    const next = recordDuel(recordDuel(EMPTY_PROGRESS, 'won', 0.1), 'lost', -0.1);
    expect(next.duels).toEqual({ won: 1, lost: 1, drawn: 0 });
    expect(next.xp).toBe(42);
    expect(rankFor(0).title).toBe('TRACER');
    expect(rankFor(100).title).toBe('DRAFTER');
    expect(rankFor(200).progress).toBeCloseTo(0.5);
    expect(rankFor(99999).nextTitle).toBeNull();
  });

  it('persists through a store and survives corrupt or hostile data', () => {
    const data = new Map<string, string>();
    const storage = {
      getItem: (k: string) => data.get(k) ?? null,
      setItem: (k: string, v: string) => void data.set(k, v),
    };
    const store = new GameProgressStore(storage);
    expect(store.progress).toEqual(EMPTY_PROGRESS);
    store.update(recordMission(campaign, MISSIONS[0], 3).progress);
    expect(new GameProgressStore(storage).progress.missions[MISSIONS[0].id].stars).toBe(3);

    data.set('vml.game.v1', '{not json');
    expect(new GameProgressStore(storage).progress).toEqual(EMPTY_PROGRESS);
    expect(
      sanitizeProgress({ mode: 'x', xp: -5, duels: { won: 'many' }, missions: { bogus: { stars: 3 }, speedrun: { stars: 99 } } }),
    ).toEqual({ ...EMPTY_PROGRESS, missions: { speedrun: { stars: 3 } } });
    expect(new GameProgressStore(null).progress).toEqual(EMPTY_PROGRESS);
  });
});

describe('schedules, inits and field notes (#40)', () => {
  it('a slot-restricted duel order ignores wins from other slots', () => {
    const mission = missionById('on-schedule')!;
    expect(describeObjective(mission)).toContain('LR POLICY');
    let state = startMission(mission);
    state = observeDuel(mission, state, { verdict: 'won', margin: 0.2, slotId: 'optimizer' });
    expect(state.phase).toBe('active');
    state = observeDuel(mission, state, { verdict: 'won', margin: 0.2 });
    expect(state.phase).toBe('active');
    state = observeDuel(mission, state, { verdict: 'won', margin: 0.2, slotId: 'lrPolicy' });
    expect(state.phase).toBe('complete');
    expect(state.stars).toBe(3);
  });

  it('weight inits and the bandit are earned after the schedules', () => {
    let progress = campaign;
    expect(isComponentAvailable(progress, 'init', 'tiny', 'scaled')).toBe(false);
    expect(isComponentAvailable(progress, 'lrPolicy', 'cosine', 'fixed')).toBe(false);
    progress = recordMission(progress, missionById('rectified')!, 1).progress;
    expect(isComponentAvailable(progress, 'lrPolicy', 'cosine', 'fixed')).toBe(true);
    expect(isComponentAvailable(progress, 'lrPolicy', 'bandit', 'fixed')).toBe(false);
    progress = recordMission(progress, missionById('on-schedule')!, 1).progress;
    expect(isComponentAvailable(progress, 'lrPolicy', 'bandit', 'fixed')).toBe(true);
    expect(isComponentAvailable(progress, 'init', 'tiny', 'scaled')).toBe(true);
  });

  it('keeps a per-matchup ledger and the best step count, and sanitizes both', () => {
    const a = { challenger: 'OPT ADAM', defender: 'OPT SGD' };
    const b = { challenger: 'LR STEP', defender: 'LR FIXED' };
    let progress = recordDuel(EMPTY_PROGRESS, 'won', 0.1, a);
    progress = recordDuel(progress, 'lost', -0.04, a);
    progress = recordDuel(progress, 'draw', 0.01, b);
    progress = recordDuel(progress, 'won', 0.3);
    expect(progress.duels).toEqual({ won: 2, lost: 1, drawn: 1 });
    const ranked = rankedMatchups(progress);
    expect(ranked.map((m) => m.challenger)).toEqual(['OPT ADAM', 'LR STEP']);
    expect(ranked[0]).toMatchObject({ won: 1, lost: 1, drawn: 0 });
    expect(ranked[0].marginSum).toBeCloseTo(0.06);

    const mission = missionById('first-light')!;
    progress = recordMission(progress, mission, 2, 150).progress;
    progress = recordMission(progress, mission, 1, 190).progress;
    expect(progress.missions[mission.id]).toEqual({ stars: 2, bestSteps: 150 });
    progress = recordMission(progress, mission, 3, 90).progress;
    expect(progress.missions[mission.id]).toEqual({ stars: 3, bestSteps: 90 });

    expect(sanitizeProgress(JSON.parse(JSON.stringify(progress)))).toEqual(progress);
    const hostile = sanitizeProgress({
      matchups: { x: { challenger: 5, defender: 'B' }, y: null, z: { challenger: 'A', defender: 'B', won: -3, marginSum: 'NaN' } },
    });
    expect(rankedMatchups(hostile)).toEqual([
      { challenger: 'A', defender: 'B', won: 0, lost: 0, drawn: 0, marginSum: 0 },
    ]);
  });
});
