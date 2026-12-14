// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EMPTY_PROGRESS, MISSIONS, rankFor, startMission, type GameMode } from '../game';
import { GamePanel, starString, type GamePanelState } from './gamePanel';

function state(extra: Partial<GamePanelState> = {}): GamePanelState {
  return {
    mode: 'free',
    xp: 0,
    rank: rankFor(0),
    duels: EMPTY_PROGRESS.duels,
    duel: null,
    missions: MISSIONS.map((mission, i) => ({ mission, stars: 0, available: i === 0 })),
    activeMission: null,
    ...extra,
  };
}

describe('GamePanel (#40)', () => {
  afterEach(() => document.body.replaceChildren());

  it('shows rank, the duel scoreboard and its verdict', () => {
    const root = document.createElement('section');
    document.body.appendChild(root);
    const panel = new GamePanel(root, { onSetMode: vi.fn(), onStartMission: vi.fn(), onAbandonMission: vi.fn() });
    panel.render(state());
    expect(root.querySelector('[data-game="rank"]')?.textContent).toContain('TRACER');
    expect(root.querySelector('.game-hint')).not.toBeNull();
    expect(root.querySelector<HTMLElement>('[data-game="list"]')!.hidden).toBe(true);

    const duel = {
      challenger: 'OPT ADAM',
      defender: 'OPT SGD',
      stepsElapsed: 40,
      horizon: 120,
      challengerLoss: 2.4,
      defenderLoss: 2.6,
      margin: 0.2,
      verdict: null,
    } as const;
    panel.render(state({ duel }));
    expect(root.querySelector('.game-duel-verdict')?.textContent).toContain('80 STEPS LEFT');
    expect(root.querySelectorAll('.game-duel-row')).toHaveLength(2);

    panel.render(state({ duel: { ...duel, stepsElapsed: 120, verdict: 'won' }, xp: 60, rank: rankFor(60) }));
    expect(root.querySelector('.game-duel-verdict')?.classList.contains('is-won')).toBe(true);
    expect(root.querySelector('[data-game="rank"]')?.textContent).toContain('60 XP');
    panel.dispose();
    expect(root.childElementCount).toBe(0);
  });

  it('lists campaign orders, gates locked ones and reports the active order', () => {
    const root = document.createElement('section');
    document.body.appendChild(root);
    const actions = {
      onSetMode: vi.fn<(mode: GameMode) => void>(),
      onStartMission: vi.fn<(id: string) => void>(),
      onAbandonMission: vi.fn<() => void>(),
    };
    const panel = new GamePanel(root, actions);
    panel.render(state());
    root.querySelector<HTMLButtonElement>('[data-game-mode="campaign"]')!.click();
    expect(actions.onSetMode).toHaveBeenCalledWith('campaign');

    panel.render(state({ mode: 'campaign' }));
    const rows = [...root.querySelectorAll<HTMLElement>('.game-list-row')];
    expect(rows).toHaveLength(MISSIONS.length);
    expect(rows[1].classList.contains('is-locked')).toBe(true);
    rows[1].querySelector('button')!.click();
    expect(actions.onStartMission).not.toHaveBeenCalled();
    rows[0].querySelector('button')!.click();
    expect(actions.onStartMission).toHaveBeenCalledWith(MISSIONS[0].id);

    const active = { ...startMission(MISSIONS[0]), step: 50, loss: 3.0 };
    panel.render(state({ mode: 'campaign', activeMission: active }));
    const order = root.querySelector<HTMLElement>('[data-game="order"]')!;
    expect(order.hidden).toBe(false);
    expect(order.textContent).toContain('STEP 50/200');
    order.querySelector<HTMLButtonElement>('[data-game-abandon]')!.click();
    expect(actions.onAbandonMission).toHaveBeenCalledTimes(1);

    panel.render(state({ mode: 'campaign', activeMission: { ...active, phase: 'complete', stars: 2 } }));
    expect(order.textContent).toContain(`COMPLETE ${starString(2)}`);
    expect(order.querySelector('[data-game-start]')).not.toBeNull();
    panel.dispose();
  });
});
