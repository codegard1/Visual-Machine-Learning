import type { DuelVerdict } from '../model/swapDuel';
import { MISSIONS, type ComponentId, type Mission } from './missions';

export type GameMode = 'free' | 'campaign';

export interface MissionRecord {
  readonly stars: number;
  /** Fewest steps used to clear a loss-target order, when recorded. */
  readonly bestSteps?: number;
}

/** Running record of one swap matchup, e.g. `OPT ADAM` against `OPT SGD`. */
export interface MatchupRecord {
  readonly challenger: string;
  readonly defender: string;
  readonly won: number;
  readonly lost: number;
  readonly drawn: number;
  /** Sum of duel margins (positive favours the challenger). */
  readonly marginSum: number;
}

export const MAX_MATCHUPS = 40;

export function matchupKey(challenger: string, defender: string): string {
  return `${challenger}>${defender}`;
}

export function matchupTotal(m: MatchupRecord): number {
  return m.won + m.lost + m.drawn;
}

/** Matchups with the most trials first. */
export function rankedMatchups(progress: GameProgress): MatchupRecord[] {
  return Object.values(progress.matchups).sort((a, b) => matchupTotal(b) - matchupTotal(a));
}

export interface GameProgress {
  readonly version: 1;
  readonly mode: GameMode;
  readonly xp: number;
  readonly duels: { readonly won: number; readonly lost: number; readonly drawn: number };
  readonly missions: Readonly<Record<string, MissionRecord>>;
  /** Field notes: duel results per swap matchup. */
  readonly matchups: Readonly<Record<string, MatchupRecord>>;
}

export const EMPTY_PROGRESS: GameProgress = {
  version: 1,
  mode: 'free',
  xp: 0,
  duels: { won: 0, lost: 0, drawn: 0 },
  missions: {},
  matchups: {},
};

export const RANKS: readonly { readonly title: string; readonly xp: number }[] = [
  { title: 'TRACER', xp: 0 },
  { title: 'DRAFTER', xp: 100 },
  { title: 'OPERATOR', xp: 300 },
  { title: 'ENGINEER', xp: 700 },
  { title: 'ARCHITECT', xp: 1500 },
];

export interface RankInfo {
  readonly title: string;
  readonly nextTitle: string | null;
  /** Progress toward the next rank in 0..1 (1 at the top rank). */
  readonly progress: number;
}

export function rankFor(xp: number): RankInfo {
  let index = 0;
  for (let i = 0; i < RANKS.length; i++) if (xp >= RANKS[i].xp) index = i;
  const next = RANKS[index + 1];
  if (!next) return { title: RANKS[index].title, nextTitle: null, progress: 1 };
  const span = next.xp - RANKS[index].xp;
  return { title: RANKS[index].title, nextTitle: next.title, progress: (xp - RANKS[index].xp) / span };
}

/** XP for a finished duel: wins scale with the margin; losses still pay for the experiment. */
export function duelXp(verdict: DuelVerdict, margin: number): number {
  if (verdict === 'won') return 20 + Math.min(40, Math.round(Math.max(0, margin) * 200));
  return verdict === 'draw' ? 5 : 2;
}

export const XP_PER_STAR = 50;

export function completedMissionIds(progress: GameProgress): Set<string> {
  return new Set(Object.keys(progress.missions).filter((id) => progress.missions[id].stars > 0));
}

/** Components earned so far in the campaign. */
export function unlockedComponents(progress: GameProgress): Set<ComponentId> {
  const done = completedMissionIds(progress);
  const out = new Set<ComponentId>();
  for (const mission of MISSIONS) {
    if (done.has(mission.id)) for (const id of mission.unlocks) out.add(id);
  }
  return out;
}

/**
 * Whether a component may be mounted. Free play allows everything; the
 * campaign allows each slot's baseline plus whatever has been earned.
 */
export function isComponentAvailable(
  progress: GameProgress,
  slotId: string,
  value: string,
  baselineValue: string,
): boolean {
  if (progress.mode === 'free' || value === baselineValue) return true;
  const unlocked = unlockedComponents(progress);
  return unlocked.has(`${slotId}:${value}`) || unlocked.has(`${slotId}:*`);
}

export function recordDuel(
  progress: GameProgress,
  verdict: DuelVerdict,
  margin: number,
  matchup?: { readonly challenger: string; readonly defender: string },
): GameProgress {
  const tally = <T extends { won: number; lost: number; drawn: number }>(t: T) => ({
    won: t.won + (verdict === 'won' ? 1 : 0),
    lost: t.lost + (verdict === 'lost' ? 1 : 0),
    drawn: t.drawn + (verdict === 'draw' ? 1 : 0),
  });
  let matchups = progress.matchups;
  if (matchup && matchup.challenger && matchup.defender) {
    const key = matchupKey(matchup.challenger, matchup.defender);
    const prev = matchups[key] ?? { ...matchup, won: 0, lost: 0, drawn: 0, marginSum: 0 };
    if (key in matchups || Object.keys(matchups).length < MAX_MATCHUPS) {
      const safeMargin = Number.isFinite(margin) ? margin : 0;
      matchups = { ...matchups, [key]: { ...prev, ...tally(prev), marginSum: prev.marginSum + safeMargin } };
    }
  }
  return { ...progress, duels: tally(progress.duels), matchups, xp: progress.xp + duelXp(verdict, margin) };
}

export interface MissionReward {
  readonly progress: GameProgress;
  readonly xpGained: number;
  readonly firstClear: boolean;
}

/** Records a cleared order; only an improved star count pays out again. */
export function recordMission(
  progress: GameProgress,
  mission: Mission,
  stars: number,
  steps?: number,
): MissionReward {
  const record = progress.missions[mission.id];
  const previous = record?.stars ?? 0;
  const candidates = [record?.bestSteps, mission.objective.kind === 'reach-loss' ? steps : undefined].filter(
    (n): n is number => typeof n === 'number' && n > 0,
  );
  const bestSteps = candidates.length > 0 ? Math.min(...candidates) : undefined;
  const best = Math.max(previous, Math.max(1, Math.min(3, Math.round(stars))));
  const xpGained = (best - previous) * XP_PER_STAR;
  return {
    progress: {
      ...progress,
      xp: progress.xp + xpGained,
      missions: {
        ...progress.missions,
        [mission.id]: bestSteps !== undefined ? { stars: best, bestSteps } : { stars: best },
      },
    },
    xpGained,
    firstClear: previous === 0,
  };
}

export interface KeyValueStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

const STORAGE_KEY = 'vml.game.v1';

/** Loads and saves campaign progress, tolerating missing or corrupt storage. */
export class GameProgressStore {
  readonly #storage: KeyValueStore | null;
  #progress: GameProgress;

  constructor(storage: KeyValueStore | null = defaultStorage()) {
    this.#storage = storage;
    this.#progress = this.load();
  }

  get progress(): GameProgress {
    return this.#progress;
  }

  update(next: GameProgress): void {
    this.#progress = next;
    try {
      this.#storage?.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Storage full or blocked: progress stays in memory for this session.
    }
  }

  private load(): GameProgress {
    try {
      const raw = this.#storage?.getItem(STORAGE_KEY);
      if (!raw) return EMPTY_PROGRESS;
      return sanitizeProgress(JSON.parse(raw));
    } catch {
      return EMPTY_PROGRESS;
    }
  }
}

function defaultStorage(): KeyValueStore | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage : null;
  } catch {
    return null;
  }
}

function count(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.floor(value) : 0;
}

export function sanitizeProgress(value: unknown): GameProgress {
  if (typeof value !== 'object' || value === null) return EMPTY_PROGRESS;
  const raw = value as Record<string, unknown>;
  const duels = (typeof raw.duels === 'object' && raw.duels !== null ? raw.duels : {}) as Record<string, unknown>;
  const rawMissions = (typeof raw.missions === 'object' && raw.missions !== null ? raw.missions : {}) as Record<
    string,
    unknown
  >;
  const missions: Record<string, MissionRecord> = {};
  for (const mission of MISSIONS) {
    const entry = rawMissions[mission.id];
    const stars = typeof entry === 'object' && entry !== null ? count((entry as Record<string, unknown>).stars) : 0;
    const bestSteps = typeof entry === 'object' && entry !== null ? count((entry as Record<string, unknown>).bestSteps) : 0;
    if (stars > 0) missions[mission.id] = bestSteps > 0 ? { stars: Math.min(3, stars), bestSteps } : { stars: Math.min(3, stars) };
  }
  const rawMatchups = (typeof raw.matchups === 'object' && raw.matchups !== null ? raw.matchups : {}) as Record<
    string,
    unknown
  >;
  const matchups: Record<string, MatchupRecord> = {};
  for (const entry of Object.values(rawMatchups).slice(0, MAX_MATCHUPS)) {
    if (typeof entry !== 'object' || entry === null) continue;
    const m = entry as Record<string, unknown>;
    if (typeof m.challenger !== 'string' || typeof m.defender !== 'string') continue;
    const challenger = m.challenger.slice(0, 40);
    const defender = m.defender.slice(0, 40);
    if (!challenger || !defender) continue;
    matchups[matchupKey(challenger, defender)] = {
      challenger,
      defender,
      won: count(m.won),
      lost: count(m.lost),
      drawn: count(m.drawn),
      marginSum: typeof m.marginSum === 'number' && Number.isFinite(m.marginSum) ? m.marginSum : 0,
    };
  }
  return {
    version: 1,
    mode: raw.mode === 'campaign' ? 'campaign' : 'free',
    xp: count(raw.xp),
    duels: { won: count(duels.won), lost: count(duels.lost), drawn: count(duels.drawn) },
    missions,
    matchups,
  };
}
