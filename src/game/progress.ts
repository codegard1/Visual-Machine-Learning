import type { DuelVerdict } from '../model/swapDuel';
import { MISSIONS, type ComponentId, type Mission } from './missions';

export type GameMode = 'free' | 'campaign';

export interface MissionRecord {
  readonly stars: number;
}

export interface GameProgress {
  readonly version: 1;
  readonly mode: GameMode;
  readonly xp: number;
  readonly duels: { readonly won: number; readonly lost: number; readonly drawn: number };
  readonly missions: Readonly<Record<string, MissionRecord>>;
}

export const EMPTY_PROGRESS: GameProgress = {
  version: 1,
  mode: 'free',
  xp: 0,
  duels: { won: 0, lost: 0, drawn: 0 },
  missions: {},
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

export function recordDuel(progress: GameProgress, verdict: DuelVerdict, margin: number): GameProgress {
  const duels = {
    won: progress.duels.won + (verdict === 'won' ? 1 : 0),
    lost: progress.duels.lost + (verdict === 'lost' ? 1 : 0),
    drawn: progress.duels.drawn + (verdict === 'draw' ? 1 : 0),
  };
  return { ...progress, duels, xp: progress.xp + duelXp(verdict, margin) };
}

export interface MissionReward {
  readonly progress: GameProgress;
  readonly xpGained: number;
  readonly firstClear: boolean;
}

/** Records a cleared order; only an improved star count pays out again. */
export function recordMission(progress: GameProgress, mission: Mission, stars: number): MissionReward {
  const previous = progress.missions[mission.id]?.stars ?? 0;
  const best = Math.max(previous, Math.max(1, Math.min(3, Math.round(stars))));
  const xpGained = (best - previous) * XP_PER_STAR;
  return {
    progress: {
      ...progress,
      xp: progress.xp + xpGained,
      missions: { ...progress.missions, [mission.id]: { stars: best } },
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
    if (stars > 0) missions[mission.id] = { stars: Math.min(3, stars) };
  }
  return {
    version: 1,
    mode: raw.mode === 'campaign' ? 'campaign' : 'free',
    xp: count(raw.xp),
    duels: { won: count(duels.won), lost: count(duels.lost), drawn: count(duels.drawn) },
    missions,
  };
}
