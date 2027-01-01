import type { LiveHint } from '../chapterModule';
import type { LossLandscapePayload, RacerStateSnapshot } from './lossLandscapeEngine';

/**
 * What the reader is told about a run, worked out from the run itself. Nothing here looks at
 * which beat is open or which button was pressed: a sentence appears only when the racers'
 * positions make it true.
 */

const two = (v: number): string => v.toFixed(2);
/** A step size as the dock shows it: 0.32, 1.12, 0.162. */
const rate = (v: number): string => String(Number(v.toFixed(3)));

/** How to name the minimum a racer is at or near, given what else the surface has. */
function basinName(s: LossLandscapePayload, index: number): string {
  if (s.minima.length <= 1) return 'the minimum';
  if (s.minima.every((m) => m.lowest)) return 'a minimum';
  return s.minima[index]?.lowest ? 'the deeper basin' : 'the shallower basin';
}

function leftTheMap(r: RacerStateSnapshot): boolean {
  return r.diverged && r.divergedStep !== null;
}

/** The hint under the reading card. Null while there is nothing yet to report. */
export function landscapeHint(s: LossLandscapePayload): LiveHint | null {
  if (s.racers.length === 0) return null;
  if (s.landscape === 'step-staircase') {
    return s.stalledOnPlateau
      ? {
          text: 'Stuck. Every terrace is flat, so the slope is zero and a step moves nothing.',
          tone: 'warn',
        }
      : null;
  }
  return s.racers.length === 1 ? soloHint(s, s.racers[0]) : raceHint(s);
}

function soloHint(s: LossLandscapePayload, r: RacerStateSnapshot): LiveHint | null {
  if (leftTheMap(r)) {
    return {
      text: `Left the map at step ${r.divergedStep}. η = ${rate(s.learningRate)} is too large for this surface.`,
      tone: 'warn',
    };
  }
  if (r.settled) {
    const at = s.minima[r.minimumIndex];
    if (at.lowest) {
      const where = basinName(s, r.minimumIndex);
      return { text: `Reached ${where} at step ${r.insideSince}.`, tone: 'good' };
    }
    return {
      text: `Settled in the shallower basin at step ${r.insideSince}: loss ${two(at.loss)} there, ${two(s.minima[0].loss)} in the deeper one.`,
      tone: 'warn',
    };
  }
  if (r.stalled) {
    return {
      text: 'Resting on a flat spot that is not a minimum. The slope here is zero, so no step moves it.',
      tone: 'warn',
    };
  }
  if (s.finished) {
    return {
      text: `Out of steps: still ${two(r.distance)} from ${basinName(s, r.minimumIndex)} after ${s.step}.`,
      tone: 'warn',
    };
  }
  return null;
}

function raceHint(s: LossLandscapePayload): LiveHint | null {
  const parts: string[] = [];

  // Arrivals, in order, grouped by where they arrived.
  const settled = s.racers.filter((r) => r.settled).sort((a, b) => a.insideSince! - b.insideSince!);
  const groups = new Map<number, RacerStateSnapshot[]>();
  for (const r of settled) {
    const list = groups.get(r.minimumIndex) ?? [];
    list.push(r);
    groups.set(r.minimumIndex, list);
  }
  for (const [index, list] of groups) {
    const [first, ...rest] = list;
    const verb = s.minima[index].lowest ? 'reached' : 'settled in';
    const later = rest.map((r) => `, ${r.label} at ${r.insideSince}`).join('');
    parts.push(`${first.label} ${verb} ${basinName(s, index)} at step ${first.insideSince}${later}.`);
  }

  for (const r of s.racers) {
    if (leftTheMap(r)) parts.push(`${r.label} left the map at step ${r.divergedStep}.`);
  }

  if (s.finished) {
    const short: string[] = [];
    for (const r of s.racers) {
      if (r.settled || r.diverged) continue;
      if (r.stalled) parts.push(`${r.label} is resting on a flat spot that is not a minimum.`);
      else short.push(`${r.label} is ${two(r.distance)} from ${basinName(s, r.minimumIndex)}`);
    }
    if (short.length > 0) parts.push(`After ${s.step} steps ${short.join(' and ')}.`);
  }

  if (parts.length === 0) return null;
  const anyAtLowest = settled.some((r) => s.minima[r.minimumIndex].lowest);
  const anyLeft = s.racers.some(leftTheMap);
  const tone: LiveHint['tone'] = anyLeft || (s.finished && !anyAtLowest) ? 'warn' : anyAtLowest ? 'good' : 'info';
  return { text: parts.join(' '), tone };
}

/** The line under the surface on the stage: the same facts, in the stage's short form. */
export function landscapeBanner(s: LossLandscapePayload): { readonly text: string; readonly tone: LiveHint['tone'] } {
  const step = String(s.step).padStart(3, '0');
  if (s.landscape === 'step-staircase') {
    return s.stalledOnPlateau
      ? { text: 'FLAT TERRACE · SLOPE 0 · A STEP MOVES NOTHING', tone: 'warn' }
      : { text: `STEP ${step} · MISTAKES ${s.primaryLoss.toFixed(0)}`, tone: 'info' };
  }
  const running = `STEP ${step} · LOSS ${s.primaryLoss.toFixed(3)} · |∇L| ${two(s.primaryGradNorm)} · LR ${rate(s.learningRate)}`;
  if (s.racers.length === 1) {
    const r = s.racers[0];
    if (leftTheMap(r)) return { text: `LEFT THE MAP AT STEP ${r.divergedStep} · LR ${rate(s.learningRate)}`, tone: 'warn' };
    if (r.settled) {
      const lowest = s.minima[r.minimumIndex].lowest;
      return {
        text: `${lowest ? 'AT A MINIMUM' : 'IN THE SHALLOWER BASIN'} SINCE STEP ${r.insideSince} · LOSS ${r.loss.toFixed(4)}`,
        tone: lowest ? 'good' : 'warn',
      };
    }
    if (r.stalled) return { text: 'FLAT SPOT · SLOPE 0 · NOT A MINIMUM', tone: 'warn' };
    if (s.finished) return { text: `OUT OF STEPS · ${two(r.distance)} FROM A MINIMUM`, tone: 'warn' };
    return { text: running, tone: 'info' };
  }
  const arrived = s.racers.filter((r) => r.settled).length;
  const left = s.racers.filter(leftTheMap).length;
  if (arrived === 0 && left === 0) return { text: running, tone: 'info' };
  const tally = `STEP ${step} · ${arrived} OF ${s.racers.length} AT A MINIMUM${left > 0 ? ` · ${left} LEFT THE MAP` : ''}`;
  return { text: tally, tone: left > 0 ? 'warn' : 'good' };
}
