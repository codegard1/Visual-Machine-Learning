import type { LiveHint } from '../chapterModule';
import type { Chapter03BeatId } from '../types';
import { DEEP_LAYER_COUNT, DEEP_SOLVED_LOSS, type BackpropPayload } from './backpropEngine';

/**
 * What the reader is told about the network on stage, worked out from its numbers. A toggle being on
 * is never a reason to print a sentence: each one names a measured quantity and appears only while
 * that quantity makes it true.
 */

/** Layer 1 gets less than this share of Layer 6's gradient: the gradient is vanishing. */
export const VANISHING_RATIO = 0.1;
/** Layer 1 gets more than this multiple of Layer 6's gradient: the gradient is exploding. */
export const EXPLODING_RATIO = 3;

const SUPERSCRIPT = '⁰¹²³⁴⁵⁶⁷⁸⁹';

/** A size as a reader would say it: 0.0005, 0.21, 12.7, 247, 10,192, 4.9 million, 2.7 × 10¹⁹. */
export function size(v: number): string {
  if (!Number.isFinite(v)) return 'no longer a number';
  const a = Math.abs(v);
  if (a >= 1e15) {
    const exp = Math.floor(Math.log10(a));
    const power = [...String(exp)].map((d) => SUPERSCRIPT[Number(d)]).join('');
    return `${(v / 10 ** exp).toFixed(1)} × 10${power}`;
  }
  if (a >= 1e12) return `${(v / 1e12).toFixed(1)} trillion`;
  if (a >= 1e9) return `${(v / 1e9).toFixed(1)} billion`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(1)} million`;
  if (a >= 1000) return Math.round(v).toLocaleString('en-US');
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 0.01) return v.toFixed(2);
  if (a === 0) return '0';
  if (a < 1e-6) return 'under 0.000001';
  return v.toFixed(-Math.floor(Math.log10(a)));
}

/** A step count as the text writes it: 543, 1,332. */
const count = (n: number | null): string => (n ?? 0).toLocaleString('en-US');

/** A loss as the dock's LOSS readout shows it, until it is too large for three decimals to mean anything. */
export function lossText(v: number): string {
  return Number.isFinite(v) && Math.abs(v) < 100 ? v.toFixed(3) : size(v);
}

function shallowHint(beat: Chapter03BeatId, s: BackpropPayload): LiveHint | null {
  if (beat === '03-vanish' && s.h1Saturated) {
    return s.activation === 'tanh'
      ? {
          tone: 'warn',
          text: `h₁ is saturated: tanh′(z₁) = ${s.nodes.h1.localSlope.toFixed(3)}. Only that share of the blame passes back to w₁₁ and w₁₂.`,
        }
      : {
          tone: 'warn',
          text: 'h₁ is switched off for this input (z₁ ≤ 0): the ReLU slope is exactly 0, so no blame passes back to w₁₁ and w₁₂.',
        };
  }
  if (beat === '04-xor-backprop' && s.errorCount === 0) {
    return { tone: 'good', text: 'Backprop solved XOR (100%): look at the carved diagonal band on the 2D plate.' };
  }
  return null;
}

/**
 * Where every ReLU unit of a layer is off for all four inputs, the layer's weights get a gradient of
 * exactly zero. Names how many layers are in that state, or null when none is.
 */
function switchedOff(s: BackpropPayload): string | null {
  if (s.deepActivation !== 'relu') return null;
  const off = s.deepLayers.filter((l) => l.meanLocalSlope === 0).length;
  if (off === 0) return null;
  return off === DEEP_LAYER_COUNT ? 'all six layers' : `${off} of the six layers`;
}

/** How a finished deep run ended, or null while it still has steps to take. */
function deepOutcome(s: BackpropPayload): LiveHint | null {
  if (s.deepRanAway) {
    return {
      tone: 'warn',
      text: `The loss ran away: ${lossText(s.deepStartLoss)} at the start, ${lossText(s.deepLoss)} at step ${count(s.deepRanAwayStep)}.${
        s.clipGradients ? '' : ' CLIP ∇ is off, so each step used the whole gradient.'
      }`,
    };
  }
  if (s.deepConverged) {
    if (s.deepSolvedSince === null) return { tone: 'good', text: `The loss is under ${DEEP_SOLVED_LOSS}.` };
    const jumped = s.deepPeakStep > 0 && s.deepPeakLoss > 2 * s.deepStartLoss;
    return {
      tone: 'good',
      text: `Trained: the loss fell under ${DEEP_SOLVED_LOSS} at step ${count(s.deepSolvedSince)}${
        jumped ? `, after a jump to ${size(s.deepPeakLoss)} at step ${count(s.deepPeakStep)}` : ''
      }.`,
    };
  }
  if (s.deepNoGradient) {
    const off = switchedOff(s);
    return {
      tone: 'warn',
      text: `Stuck at loss ${lossText(s.deepLoss)}: the gradient at every weight is under a millionth.${
        off ? ` Every ReLU unit in ${off} is switched off.` : ''
      }`,
    };
  }
  if (s.step >= s.deepStepBudget) {
    return {
      tone: 'warn',
      text: `Out of steps: the loss is ${lossText(s.deepLoss)} after ${count(s.deepStepBudget)}. It started at ${lossText(s.deepStartLoss)}.`,
    };
  }
  return null;
}

function deepHint(beat: Chapter03BeatId, s: BackpropPayload): LiveHint | null {
  const outcome = deepOutcome(s);
  if (outcome) return outcome;

  const parts: string[] = [];
  let tone: LiveHint['tone'] = 'info';
  const atLayer6 = s.deepLayers[DEEP_LAYER_COUNT - 1].upstreamGradNorm;

  if (beat === '07-norm') {
    parts.push(
      `The forward signal is ${size(s.deepLayers[0].actNorm)} at Layer 1 and ${size(s.deepLayers[DEEP_LAYER_COUNT - 1].actNorm)} at Layer 6.`,
    );
    if (s.deepLayers.some((l) => l.actBlowup)) tone = 'warn';
  } else if (switchedOff(s)) {
    parts.push(`Every ReLU unit in ${switchedOff(s)} is switched off, so those layers cannot learn.`);
    tone = 'warn';
  } else if (atLayer6 > 1e-9) {
    const ratio = s.deepGradRatio;
    if (ratio < VANISHING_RATIO) {
      parts.push(`Vanishing gradient: Layer 1 gets ${size(ratio)}× the gradient Layer 6 gets.`);
      tone = 'warn';
    } else if (ratio > EXPLODING_RATIO) {
      parts.push(`Exploding gradient: Layer 1 gets ${size(ratio)}× the gradient Layer 6 gets.`);
      tone = 'warn';
    } else {
      parts.push(`Layer 1 gets ${size(ratio)}× the gradient Layer 6 gets.`);
    }
    if (s.skipConnections) {
      parts.push(`Without the +x rails, on these same weights: ${size(s.deepGradRatioNoSkip)}×.`);
      if (tone === 'info' && s.deepGradRatioNoSkip < VANISHING_RATIO) tone = 'good';
    }
  }

  const gradient = s.deepGlobalGradNorm;
  if (gradient > 1) {
    if (s.clipGradients) {
      parts.push(`CLIP ∇ divides this step by ${size(gradient)}.`);
    } else if (!(beat === '06-skip' && s.skipConnections)) {
      parts.push(`The whole gradient has size ${size(gradient)} and CLIP ∇ is off.`);
    }
  }
  return parts.length > 0 ? { text: parts.join(' '), tone } : null;
}

export function backpropHint(beat: Chapter03BeatId, s: BackpropPayload): LiveHint | null {
  return s.mode === 'deep-chain' ? deepHint(beat, s) : shallowHint(beat, s);
}

export type DeepBannerTone = 'trained' | 'alarm' | 'plain';

/** The line under the deep chain: the same ratio and gradient size the hint reads from. */
export function deepBanner(s: BackpropPayload): { readonly text: string; readonly tone: DeepBannerTone } {
  const click = `CLICK ANY TOWER${s.skipConnections ? ' OR SKIP ARCH' : ''}`;
  return {
    text: `L₁/L₆ BLAME RATIO: ${size(s.deepGradRatio)}× · GLOBAL ‖∇‖ ${size(s.deepGlobalGradNorm)} · ${click}`,
    tone: s.deepRanAway || s.deepNoGradient ? 'alarm' : s.deepConverged ? 'trained' : 'plain',
  };
}
