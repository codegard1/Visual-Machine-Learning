import type { LiveHint } from '../chapterModule';
import type { Chapter01BeatId } from '../types';
import type { SpaceFoldPayload } from './perceptronFoldEngine';
import { PHOTO_HIDDEN_UNITS, type PhotoClassifierPayload } from './photoClassifierEngine';

/**
 * Every sentence Chapter 01 says about the state of a run: the hint under the beat card, the
 * banner over the floor and the hint under the photo wall. Each is worked out from the snapshot
 * it is shown with, so none can be on screen in a state where it is false.
 */

/** A model that sorts its training photos but gets fewer than this share of new ones right has memorised. */
export const MEMORISED_BELOW = 0.75;

const count = (value: number): string => value.toLocaleString('en-US');

/** The hint under the beat card for the four beats on the floor. */
export function foldHint(beat: Chapter01BeatId, s: SpaceFoldPayload): LiveHint | null {
  const points = `${count(s.totalCount)} points`;
  if (beat === '01-linear' || beat === '02-xor') {
    if (s.mode !== 'perceptron') return null;
    if (s.errorCount === 0) {
      return {
        text: `All ${points} are on the right side: one straight line is enough for this set.`,
        tone: 'good',
      };
    }
    const best = s.bestLinearErrorCount;
    if (beat === '01-linear' || best === 0) return null;
    const wrong = `${count(s.errorCount)} of ${count(s.totalCount)} wrong`;
    if (s.errorCount > best) {
      return { text: `${wrong}. A straight line can get down to ${count(best)} wrong and no lower.`, tone: 'warn' };
    }
    return {
      text: `${wrong}, and no straight line does better: fix ${best === 1 ? 'this one' : 'any of them'} and another goes wrong.`,
      tone: 'warn',
    };
  }
  if (beat !== '03-fold' && beat !== '04-toy') return null;
  if (s.mode !== 'mlp-fold' || s.errorCount > 0) return null;
  const onFloor = s.activation === 'relu' ? 'a boundary of straight pieces' : 'a curved boundary';
  return {
    text: `Solved: all ${points} are on the right side. The cut is one flat sheet in the folded space and ${onFloor} on the floor.`,
    tone: 'good',
  };
}

export type VerdictTone = 'solved' | 'open';

/** The banner over the floor: how many points the model has wrong, and on XOR how low a line can go. */
export function verdictBanner(s: SpaceFoldPayload): { readonly text: string; readonly tone: VerdictTone } {
  const total = s.totalCount;
  if (s.errorCount === 0) {
    return { text: `SEPARATED · ${total}/${total} (100%) · 0 ERRORS`, tone: 'solved' };
  }
  if (s.mode === 'perceptron' && s.linearModel?.showXorDiagonals && s.bestLinearErrorCount > 0) {
    const best = s.bestLinearErrorCount;
    const floor = s.errorCount > best ? `BEST ANY LINE CAN DO: ${best} WRONG` : 'NO LINE DOES BETTER';
    return { text: `XOR WALL · ${s.errorCount} OF ${total} WRONG · ${floor}`, tone: 'open' };
  }
  const pct = Math.round(s.accuracy * 100);
  return {
    text: `STEP ${String(s.step).padStart(3, '0')} · ACCURACY ${pct}% · ${s.errorCount} ERROR${s.errorCount === 1 ? '' : 'S'}`,
    tone: 'open',
  };
}

/** The hint under the photo wall, once the photos have arrived. */
export function photoHint(s: PhotoClassifierPayload, classes: readonly [string, string]): LiveHint {
  const total = count(s.trainCount);
  const [zero, one] = classes;
  const wrong = `${count(s.wrongCount)} of ${total}`;
  if (s.model === 'perceptron') {
    if (s.step === 0) {
      return {
        text: `Untrained: every weight is zero, so the neuron calls every photo a ${zero} and is wrong about every ${one}.`,
        tone: 'info',
      };
    }
    if (s.wrongCount === 0) {
      return {
        text: `All ${total} photos are on the right side after ${count(s.step)} steps: one flat cut sorts this set.`,
        tone: 'good',
      };
    }
    if (!s.finished) {
      return {
        text: `${wrong} wrong. The last step moved ${count(s.fixedLastStep)} to the right side and ${count(s.brokenLastStep)} to the wrong side.`,
        tone: 'info',
      };
    }
    return {
      text: `Run complete: ${count(s.presentations)} photos shown, ${count(s.updates)} corrections, and ${wrong} are still on the wrong side. The fewest at any step was ${count(s.bestWrongCount)}.`,
      tone: 'warn',
    };
  }
  if (s.step === 0) {
    return {
      text: `Untrained: ${PHOTO_HIDDEN_UNITS} hidden neurons with random weights, each making its own cut through the photos.`,
      tone: 'info',
    };
  }
  // Whether the fit carries over is read off the photos held back, never assumed.
  const heldOutRight =
    s.heldOutCount === 0
      ? ''
      : ` Of ${count(s.heldOutCount)} photos it was never shown it gets ${count(s.heldOutRight)} right`;
  if (s.wrongCount === 0) {
    const verdict =
      s.heldOutCount === 0
        ? ''
        : s.heldOutRight / s.heldOutCount < MEMORISED_BELOW
          ? `: it has memorised this set far more than it has learned what a ${zero} is.`
          : ', so what it learned carries over to new photos.';
    return { text: `All ${total} photos are on the right side after ${count(s.step)} steps.${heldOutRight}${verdict}`, tone: 'good' };
  }
  if (s.finished) {
    return { text: `Run complete: ${wrong} still wrong.${heldOutRight}${heldOutRight ? '.' : ''}`, tone: 'warn' };
  }
  const start = count(s.startWrongCount);
  const trend =
    s.wrongCount < s.startWrongCount
      ? `down from ${start} at the start`
      : s.wrongCount > s.startWrongCount
        ? `up from ${start} at the start`
        : 'the same as at the start';
  return {
    text: `${wrong} wrong, ${trend}. The output combines ${PHOTO_HIDDEN_UNITS} cuts instead of making one.`,
    tone: 'info',
  };
}
