/** Discrete exponential speed stops from slow-motion inspection (`0.1/s`) to full-rate (`64/f`). */
export interface SpeedStop {
  readonly label: string;
  readonly stepsPerTick: number;
  readonly stepIntervalSec: number;
}

const ASSUMED_FPS = 60;

export const SPEED_STOPS: readonly SpeedStop[] = [
  { label: '0.1/s', stepsPerTick: 1, stepIntervalSec: 10 },
  { label: '0.2/s', stepsPerTick: 1, stepIntervalSec: 5 },
  { label: '0.25/s', stepsPerTick: 1, stepIntervalSec: 4 },
  { label: '0.5/s', stepsPerTick: 1, stepIntervalSec: 2 },
  { label: '1/s', stepsPerTick: 1, stepIntervalSec: 1 },
  { label: '2/s', stepsPerTick: 1, stepIntervalSec: 0.5 },
  { label: '4/s', stepsPerTick: 1, stepIntervalSec: 0.25 },
  { label: '8/s', stepsPerTick: 1, stepIntervalSec: 0.125 },
  { label: '15/s', stepsPerTick: 1, stepIntervalSec: 1 / 15 },
  { label: '30/s', stepsPerTick: 1, stepIntervalSec: 1 / 30 },
  { label: '1/f', stepsPerTick: 1, stepIntervalSec: 0 },
  { label: '2/f', stepsPerTick: 2, stepIntervalSec: 0 },
  { label: '4/f', stepsPerTick: 4, stepIntervalSec: 0 },
  { label: '8/f', stepsPerTick: 8, stepIntervalSec: 0 },
  { label: '16/f', stepsPerTick: 16, stepIntervalSec: 0 },
  { label: '32/f', stepsPerTick: 32, stepIntervalSec: 0 },
  { label: '64/f', stepsPerTick: 64, stepIntervalSec: 0 },
];

export function speedStopAt(index: number): SpeedStop {
  if (!Number.isFinite(index)) return SPEED_STOPS[0];
  const clamped = Math.max(0, Math.min(SPEED_STOPS.length - 1, Math.round(index)));
  return SPEED_STOPS[clamped];
}

function effectiveRate(stepsPerTick: number, stepIntervalSec: number): number {
  if (stepIntervalSec > 0) return 1 / stepIntervalSec;
  return Math.max(1, stepsPerTick) * ASSUMED_FPS;
}

export function findSpeedStopIndex(stepsPerTick: number, stepIntervalSec = 0): number {
  const targetLog = Math.log(effectiveRate(stepsPerTick, stepIntervalSec));
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < SPEED_STOPS.length; i++) {
    const s = SPEED_STOPS[i];
    const dist = Math.abs(Math.log(effectiveRate(s.stepsPerTick, s.stepIntervalSec)) - targetLog);
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
    }
  }
  return bestIdx;
}

export function formatSpeedLabel(stepsPerTick: number, stepIntervalSec = 0): string {
  if (stepIntervalSec <= 0) return `${stepsPerTick}/f`;
  const match = SPEED_STOPS.find(
    (s) => s.stepIntervalSec > 0 && Math.abs(s.stepIntervalSec - stepIntervalSec) < 1e-4,
  );
  if (match) return match.label;
  const hz = 1 / stepIntervalSec;
  if (hz >= 10) return `${Math.round(hz)}/s`;
  return `${Number(hz.toFixed(2))}/s`;
}
