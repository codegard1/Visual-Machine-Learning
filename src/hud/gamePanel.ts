import {
  describeObjective,
  type GameMode,
  type MatchupRecord,
  type Mission,
  type MissionRunState,
  type RankInfo,
} from '../game';
import type { SwapDuelStatus } from '../model/swapDuel';

export interface GamePanelMissionRow {
  readonly mission: Mission;
  readonly stars: number;
  readonly available: boolean;
  /** Fewest steps used to clear the order, when recorded. */
  readonly bestSteps?: number;
}

export interface GamePanelState {
  readonly mode: GameMode;
  readonly xp: number;
  readonly rank: RankInfo;
  readonly duels: { readonly won: number; readonly lost: number; readonly drawn: number };
  /** Latest duel (running or decided), or `null` before the first swap. */
  readonly duel: SwapDuelStatus | null;
  readonly missions: readonly GamePanelMissionRow[];
  readonly activeMission: MissionRunState | null;
  /** Field notes: duel record per swap matchup, most-tested first. */
  readonly matchups?: readonly MatchupRecord[];
}

/** Rows of field notes shown before the list is cut off. */
const MAX_NOTE_ROWS = 6;

export interface GamePanelActions {
  onSetMode(mode: GameMode): void;
  onStartMission(missionId: string): void;
  onAbandonMission(): void;
}

const STAR_ON = '★';
const STAR_OFF = '☆';

export function starString(stars: number): string {
  const n = Math.max(0, Math.min(3, Math.round(stars)));
  return STAR_ON.repeat(n) + STAR_OFF.repeat(3 - n);
}

/**
 * Operator panel for the game layer: rank and XP, the current swap duel
 * (live run versus the ghost of the previous setup), and campaign work orders.
 */
export class GamePanel {
  private readonly root: HTMLElement;
  private readonly actions: GamePanelActions;
  private readonly freeBtn: HTMLButtonElement;
  private readonly campaignBtn: HTMLButtonElement;
  private readonly rankEl: HTMLElement;
  private readonly xpBarEl: HTMLElement;
  private readonly recordEl: HTMLElement;
  private readonly duelEl: HTMLElement;
  private readonly orderEl: HTMLElement;
  private readonly listEl: HTMLElement;
  private readonly notesEl: HTMLElement;
  private signature = '';

  constructor(root: HTMLElement, actions: GamePanelActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'game-panel');
    root.innerHTML = /* html */ `
      <div class="widget-header">
        <h2>WORK ORDERS</h2>
        <div class="picker-mode-tabs">
          <button type="button" data-game-mode="free">FREE PLAY</button>
          <button type="button" data-game-mode="campaign">CAMPAIGN</button>
        </div>
      </div>
      <div class="game-rank">
        <span data-game="rank"></span>
        <span class="game-record" data-game="record"></span>
      </div>
      <div class="game-xp-track"><span class="game-xp-bar" data-game="xpBar"></span></div>
      <div class="game-duel" data-game="duel"></div>
      <div class="game-order" data-game="order" hidden></div>
      <div class="game-list" data-game="list" hidden></div>
      <div class="game-notes" data-game="notes" hidden></div>
    `;
    const q = <T extends HTMLElement>(sel: string): T => {
      const el = root.querySelector<T>(sel);
      if (!el) throw new Error(`GamePanel element not found: ${sel}`);
      return el;
    };
    this.freeBtn = q('[data-game-mode="free"]');
    this.campaignBtn = q('[data-game-mode="campaign"]');
    this.rankEl = q('[data-game="rank"]');
    this.xpBarEl = q('[data-game="xpBar"]');
    this.recordEl = q('[data-game="record"]');
    this.duelEl = q('[data-game="duel"]');
    this.orderEl = q('[data-game="order"]');
    this.listEl = q('[data-game="list"]');
    this.notesEl = q('[data-game="notes"]');
    root.addEventListener('click', this.onClick);
  }

  private listSignature = '';
  private notesSignature = '';
  private orderShell: { key: string; bar: HTMLElement; status: HTMLElement } | null = null;

  render(state: GamePanelState): void {
    // Rendering runs every snapshot; skip the DOM work when nothing visible changed.
    const signature = JSON.stringify([
      state.mode,
      state.xp,
      state.duels,
      state.duel && [
        state.duel.stepsElapsed,
        state.duel.verdict,
        state.duel.challengerLoss.toFixed(3),
        state.duel.defenderLoss.toFixed(3),
        state.duel.challenger,
      ],
      state.missions.map((m) => [m.stars, m.available, m.bestSteps ?? 0]),
      (state.matchups ?? []).slice(0, MAX_NOTE_ROWS).map((m) => [m.challenger, m.defender, m.won, m.lost, m.drawn]),
      state.activeMission && [
        state.activeMission.missionId,
        state.activeMission.phase,
        state.activeMission.step,
        Number.isFinite(state.activeMission.loss) ? state.activeMission.loss.toFixed(3) : '',
        state.activeMission.duelWins,
        state.activeMission.unmet,
      ],
    ]);
    if (signature === this.signature) return;
    this.signature = signature;

    this.freeBtn.classList.toggle('active', state.mode === 'free');
    this.campaignBtn.classList.toggle('active', state.mode === 'campaign');
    this.rankEl.textContent = `${state.rank.title} · ${state.xp} XP`;
    this.rankEl.title = state.rank.nextTitle ? `Next rank: ${state.rank.nextTitle}` : 'Top rank';
    this.xpBarEl.style.width = `${(Math.max(0, Math.min(1, state.rank.progress)) * 100).toFixed(1)}%`;
    this.recordEl.textContent = `DUELS ${state.duels.won}W ${state.duels.lost}L ${state.duels.drawn}D`;

    this.renderDuel(state.duel);
    this.renderOrder(state);
    // The list and notes hold buttons and tooltips, and change far less often than the step
    // counter: rebuilding them every snapshot would swap a button out from under a click.
    const listSignature = JSON.stringify([
      state.mode,
      state.missions.map((m) => [m.stars, m.available, m.bestSteps ?? 0]),
      state.activeMission?.missionId ?? null,
    ]);
    if (listSignature !== this.listSignature) {
      this.listSignature = listSignature;
      this.renderList(state);
    }
    const notesSignature = JSON.stringify(
      (state.matchups ?? []).slice(0, MAX_NOTE_ROWS).map((m) => [m.challenger, m.defender, m.won, m.lost, m.drawn, m.marginSum]),
    );
    if (notesSignature !== this.notesSignature) {
      this.notesSignature = notesSignature;
      this.renderNotes(state.matchups ?? []);
    }
  }

  private renderNotes(matchups: readonly MatchupRecord[]): void {
    if (matchups.length === 0) {
      this.notesEl.hidden = true;
      return;
    }
    this.notesEl.hidden = false;
    const rows = matchups.slice(0, MAX_NOTE_ROWS).map((m) => {
      const total = Math.max(1, m.won + m.lost + m.drawn);
      const mean = m.marginSum / total;
      const row = document.createElement('div');
      row.className = 'game-note-row';
      row.classList.add(mean > 0.02 ? 'is-won' : mean < -0.02 ? 'is-lost' : 'is-draw');
      row.title = `Swapping ${m.defender} for ${m.challenger}: ${m.won} won, ${m.lost} lost, ${m.drawn} drawn; mean held-out loss change ${(-mean).toFixed(3)}`;
      row.append(
        textDiv('game-note-name', `${m.challenger} \u203A ${m.defender}`),
        textDiv('game-note-record', `${m.won}-${m.lost}-${m.drawn}`),
        textDiv('game-note-margin', `${mean >= 0 ? '+' : ''}${mean.toFixed(3)}`),
      );
      return row;
    });
    this.notesEl.replaceChildren(textDiv('game-notes-title', 'FIELD NOTES \u00B7 W-L-D \u00B7 MEAN MARGIN'), ...rows);
  }

  dispose(): void {
    this.root.removeEventListener('click', this.onClick);
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'game-panel');
  }

  private renderDuel(duel: SwapDuelStatus | null): void {
    if (!duel) {
      this.duelEl.replaceChildren(textDiv('game-hint', 'SWAP A COMPONENT MID-RUN TO START A DUEL AGAINST ITS GHOST.'));
      return;
    }
    const worst = Math.max(duel.challengerLoss, duel.defenderLoss, 1e-6);
    const best = Math.min(duel.challengerLoss, duel.defenderLoss);
    // Bars show each side's held-out loss on a scale that exaggerates the gap between them.
    const floor = Math.max(0, best - Math.max(0.25, (worst - best) * 3));
    const width = (loss: number): string =>
      `${(Math.max(0.04, Math.min(1, (loss - floor) / Math.max(1e-6, worst - floor))) * 100).toFixed(1)}%`;
    const side = (label: string, tag: string, loss: number, cls: string): HTMLElement => {
      const row = document.createElement('div');
      row.className = `game-duel-row ${cls}`;
      const name = textDiv('game-duel-name', label);
      name.title = tag;
      const track = document.createElement('span');
      track.className = 'game-duel-track';
      const bar = document.createElement('span');
      bar.className = 'game-duel-bar';
      bar.style.width = width(loss);
      track.appendChild(bar);
      row.append(name, track, textDiv('game-duel-loss', Number.isFinite(loss) ? loss.toFixed(3) : '--'));
      return row;
    };
    const verdictText =
      duel.verdict === null
        ? `DUEL · ${duel.horizon - duel.stepsElapsed} STEPS LEFT · LOWER LOSS WINS`
        : duel.verdict === 'won'
          ? `DUEL WON · SWAP AHEAD BY ${duel.margin.toFixed(3)}`
          : duel.verdict === 'lost'
            ? `DUEL LOST · GHOST AHEAD BY ${Math.abs(duel.margin).toFixed(3)}`
            : `DUEL DRAWN · GAP ${Math.abs(duel.margin).toFixed(3)}`;
    const verdict = textDiv(`game-duel-verdict is-${duel.verdict ?? 'running'}`, verdictText);
    this.duelEl.replaceChildren(
      verdict,
      side(duel.challenger, 'Live run with the swapped component', duel.challengerLoss, 'is-live'),
      side(`${duel.defender} (GHOST)`, 'Ghost run still using the previous component', duel.defenderLoss, 'is-ghost'),
    );
  }

  private renderOrder(state: GamePanelState): void {
    const run = state.activeMission;
    const row = run ? state.missions.find((m) => m.mission.id === run.missionId) : undefined;
    if (state.mode !== 'campaign' || !run || !row) {
      this.orderEl.hidden = true;
      this.orderShell = null;
      return;
    }
    this.orderEl.hidden = false;
    const mission = row.mission;
    const objective = mission.objective;
    const title = textDiv('game-order-title', `ORDER ${mission.code} · ${mission.title}`);
    const brief = textDiv('game-order-brief', mission.brief);
    const goal = textDiv('game-order-goal', describeObjective(mission));

    let fraction: number;
    let status: string;
    if (objective.kind === 'reach-loss') {
      fraction = run.step / objective.stepBudget;
      const loss = Number.isFinite(run.loss) ? run.loss.toFixed(3) : '--';
      status = `STEP ${Math.min(run.step, objective.stepBudget)}/${objective.stepBudget} · LOSS ${loss}`;
      if (run.unmet.length > 0) status += ` · NEEDS ${run.unmet.join(', ')}`;
    } else {
      fraction = run.duelWins / objective.wins;
      status = `DUELS WON ${run.duelWins}/${objective.wins}`;
    }
    if (run.phase === 'complete') {
      status = `COMPLETE ${starString(run.stars)}`;
      if (objective.kind === 'reach-loss') status += ` \u00B7 STEP ${run.step}/${objective.stepBudget}`;
    }
    else if (run.phase === 'failed') status = 'OUT OF STEPS · RETRY';

    const barWidth = `${(Math.max(0, Math.min(1, fraction)) * 100).toFixed(1)}%`;
    // While the order and its phase are unchanged only the progress moves; keep the buttons in place.
    const shellKey = `${mission.id}|${run.phase}`;
    if (this.orderShell?.key === shellKey) {
      this.orderShell.bar.style.width = barWidth;
      this.orderShell.status.textContent = status;
      return;
    }

    const track = document.createElement('div');
    track.className = 'game-order-track';
    const bar = document.createElement('span');
    bar.className = `game-order-bar is-${run.phase}`;
    bar.style.width = barWidth;
    track.appendChild(bar);

    const actions = document.createElement('div');
    actions.className = 'row';
    if (run.phase !== 'active') actions.appendChild(button('RETRY', { gameStart: mission.id }));
    actions.appendChild(button(run.phase === 'active' ? 'ABANDON' : 'CLOSE', { gameAbandon: 'true' }));

    const statusEl = textDiv('game-order-status', status);
    this.orderEl.className = `game-order is-${run.phase}`;
    this.orderEl.replaceChildren(title, brief, goal, track, statusEl, actions);
    this.orderShell = { key: shellKey, bar, status: statusEl };
  }

  private renderList(state: GamePanelState): void {
    if (state.mode !== 'campaign') {
      this.listEl.hidden = true;
      return;
    }
    this.listEl.hidden = false;
    const activeId = state.activeMission?.phase === 'active' ? state.activeMission.missionId : null;
    this.listEl.replaceChildren(
      ...state.missions.map((row) => {
        const el = document.createElement('div');
        el.className = 'game-list-row';
        el.classList.toggle('is-locked', !row.available);
        el.classList.toggle('is-active', row.mission.id === activeId);
        const label = textDiv('game-list-title', `${row.mission.code} ${row.mission.title}`);
        label.title = `${describeObjective(row.mission)}${
          row.mission.unlockLabel ? ` \u00B7 unlocks ${row.mission.unlockLabel}` : ''
        }`;
        const stars = textDiv('game-list-stars', row.available ? starString(row.stars) : 'LOCKED');
        if (row.bestSteps) stars.title = `Best: ${row.bestSteps} steps`;
        const start = button(row.stars > 0 ? 'REPLAY' : 'START', { gameStart: row.mission.id });
        start.disabled = !row.available || row.mission.id === activeId;
        el.append(label, stars, start);
        return el;
      }),
    );
  }

  private readonly onClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!btn || btn.disabled) return;
    btn.blur();
    const { gameMode, gameStart, gameAbandon } = btn.dataset;
    if (gameMode === 'free' || gameMode === 'campaign') this.actions.onSetMode(gameMode);
    else if (gameStart) this.actions.onStartMission(gameStart);
    else if (gameAbandon) this.actions.onAbandonMission();
  };
}

function textDiv(className: string, text: string): HTMLElement {
  const el = document.createElement('div');
  el.className = className;
  el.textContent = text;
  return el;
}

function button(label: string, data: Record<string, string>): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = label;
  for (const [key, value] of Object.entries(data)) btn.dataset[key] = value;
  return btn;
}
