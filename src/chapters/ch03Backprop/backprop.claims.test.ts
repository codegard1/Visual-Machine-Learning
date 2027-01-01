import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { stripGlossaryMarkup } from '../glossary';
import type { Chapter03BeatId, DeepActivation, FoldActivation } from '../types';
import { CHAPTER_03_BEATS } from './backpropBeats';
import { DEEP_SCALES, DRIVE_PRESETS } from './backpropChapter';
import {
  BackpropEngine,
  DEEP_LAYER_COUNT,
  DEEP_NO_GRADIENT,
  DEEP_RUNAWAY_LOSS,
  DEEP_SOLVED_LOSS,
  DEEP_STEP_BUDGET,
  XOR_GRID_MAX,
  XOR_GRID_MIN,
  XOR_SAMPLES,
  type BackpropPayload,
} from './backpropEngine';
import { EXPLODING_RATIO, VANISHING_RATIO, backpropHint, deepBanner, lossText, size } from './backpropHints';
import { BackpropView } from './backpropView';

/**
 * Every number and every named behaviour in Chapter 03's text, its dock and its hints is measured
 * here from the engine. The deep chain has 96 settings (three units, four scales, rails, pre-norm,
 * clipping) and no randomness, so the hints are checked on all of them.
 */

interface DeepSetting {
  readonly act: DeepActivation;
  readonly scale: number;
  readonly skip: boolean;
  readonly norm: boolean;
  readonly clip: boolean;
}

const ACTS: readonly DeepActivation[] = ['sigmoid', 'tanh', 'relu'];
const SCALES = [0.55, 1.0, 1.12, 1.65];
const ALL_SETTINGS: readonly DeepSetting[] = ACTS.flatMap((act) =>
  SCALES.flatMap((scale) =>
    [false, true].flatMap((skip) =>
      [false, true].flatMap((norm) => [false, true].map((clip) => ({ act, scale, skip, norm, clip }))),
    ),
  ),
);
const DEEP_BEATS: readonly Chapter03BeatId[] = ['05-deep', '06-skip', '07-norm'];

/** Everything a beat says: lede, narrative, prompt and the glosses on its equation. */
function text(id: Chapter03BeatId): string {
  const beat = CHAPTER_03_BEATS.find((b) => b.id === id)!;
  const glosses = (beat.equationParts ?? []).map((part) => part.gloss ?? '');
  return stripGlossaryMarkup([beat.lede, ...beat.narrative, beat.prompt, ...glosses].join('\n'));
}

function deep(setting: Partial<DeepSetting>): BackpropEngine {
  const engine = new BackpropEngine();
  engine.configure({
    mode: 'deep-chain',
    deepActivation: setting.act ?? 'sigmoid',
    deepWeightScale: setting.scale ?? 1.0,
    skipConnections: setting.skip ?? false,
    layerNorm: setting.norm ?? false,
    clipGradients: setting.clip ?? false,
    resetWeights: true,
  });
  return engine;
}

/** Step until the run has nothing more to show, keeping every frame. */
function run(engine: BackpropEngine): { frames: BackpropPayload[]; end: BackpropPayload } {
  const frames = [engine.snapshot()];
  while (!frames[frames.length - 1].deepFinished) {
    engine.trainStep();
    frames.push(engine.snapshot());
  }
  return { frames, end: frames[frames.length - 1] };
}

const hint = (beat: Chapter03BeatId, s: BackpropPayload): string => backpropHint(beat, s)?.text ?? '';

/** One full run per setting, shared by the tests that sweep all 96. */
const sweep = new Map<DeepSetting, ReturnType<typeof run>>();
const runOf = (setting: DeepSetting): ReturnType<typeof run> => {
  let trace = sweep.get(setting);
  if (!trace) sweep.set(setting, (trace = run(deep(setting))));
  return trace;
};
/** The sweep steps the chain about 80,000 times. */
const SWEEP_TIMEOUT_MS = 60_000;

describe('Chapter 03 text states what the deep chain measures', () => {
  it('beat 05: the sigmoid chain loses the gradient by the factors the text gives, and RUN changes nothing', () => {
    const engine = deep({ act: 'sigmoid' });
    const start = engine.snapshot();
    const up = start.deepLayers.map((l) => l.upstreamGradNorm);
    const factors = up.slice(0, DEEP_LAYER_COUNT - 1).map((v, i) => v / up[i + 1]);
    expect(factors).toHaveLength(5);
    for (const factor of factors) expect(Math.abs(factor - 0.22)).toBeLessThan(0.015);
    expect(factors.reduce((a, b) => a * b, 1)).toBeCloseTo(start.deepGradRatio, 12);
    expect(size(start.deepGradRatio)).toBe('0.0005');
    expect(size(0.22 ** 5)).toBe('0.0005');
    expect(text('05-deep')).toContain('each is about 0.22, and 0.22⁵ ≈ 0.0005');
    expect(text('05-deep')).toContain(`Layer 1 gets about ${size(start.deepGradRatio)}× the gradient Layer 6 gets`);

    const { end } = run(engine);
    expect(end.step).toBe(DEEP_STEP_BUDGET);
    expect(lossText(end.deepLoss)).toBe(lossText(start.deepLoss));
    expect(text('05-deep')).toContain(`RUN leaves the loss at ${lossText(start.deepLoss)}`);
  });

  it('beat 05: the ratios named for WIDE RELU, UNIT RELU and WIDE TANH are the measured ones', () => {
    const wide = deep({ act: 'relu', scale: 1.65 }).snapshot();
    const up = wide.deepLayers.map((l) => l.upstreamGradNorm);
    for (let i = 0; i < DEEP_LAYER_COUNT - 1; i++) expect(up[i] / up[i + 1]).toBeGreaterThan(1);
    expect(wide.deepGradRatio).toBeGreaterThan(EXPLODING_RATIO);
    expect(text('05-deep')).toContain(`On WIDE RELU Layer 1 gets ${size(wide.deepGradRatio)}×: an exploding gradient`);

    const label = (scale: number): string => DEEP_SCALES.find((p) => p.scale === scale)!.label;
    expect(size(deep({ act: 'relu', scale: 1.0 }).snapshot().deepGradRatio)).toBe('1.00');
    expect(size(deep({ act: 'tanh', scale: 1.65 }).snapshot().deepGradRatio)).toBe('1.00');
    expect(text('05-deep')).toContain(
      `picks the scale that holds the gradient: ${label(1.0)} for ReLU, ${label(1.65)} for tanh`,
    );
    // The unit decides the scale: swap them and neither holds.
    expect(deep({ act: 'tanh', scale: 1.0 }).snapshot().deepGradRatio).toBeLessThan(0.5);
    expect(deep({ act: 'relu', scale: 1.65 }).snapshot().deepGradRatio).toBeGreaterThan(5);
  });

  it('beat 05: WIDE RELU switches itself off without clipping and trains with it', () => {
    const unclipped = run(deep({ act: 'relu', scale: 1.65 })).end;
    expect(unclipped.deepNoGradient).toBe(true);
    expect(unclipped.deepLayers.every((l) => l.meanLocalSlope === 0)).toBe(true);
    expect(hint('05-deep', unclipped)).toContain('Every ReLU unit in all six layers is switched off');
    expect(text('05-deep')).toContain(
      `RUN WIDE RELU with CLIP ∇ off: every unit switches off and the loss sticks at ${lossText(unclipped.deepLoss)}`,
    );

    const clipped = run(deep({ act: 'relu', scale: 1.65, clip: true })).end;
    expect(clipped.deepConverged).toBe(true);
    expect(text('05-deep')).toContain(`With CLIP ∇ on it trains in ${clipped.deepSolvedSince} steps`);
  });

  it('beat 06: RUN on the opening chain jumps before it trains, and the hint gives both', () => {
    const { frames, end } = run(deep({ act: 'sigmoid', skip: true }));
    const peak = Math.max(...frames.map((f) => f.deepLoss));
    expect(peak).toBeGreaterThan(100 * frames[0].deepLoss);
    expect(hint('06-skip', end)).toBe(
      `Trained: the loss fell under ${DEEP_SOLVED_LOSS} at step ${end.step.toLocaleString('en-US')}, after a jump to ${size(peak)} at step ${frames.findIndex((f) => f.deepLoss === peak)}.`,
    );
  });

  it('beat 06: the rails lift Layer 1 from the ratio beat 05 showed to the one the text gives', () => {
    const railed = deep({ act: 'sigmoid', skip: true }).snapshot();
    const plain = deep({ act: 'sigmoid' }).snapshot();
    expect(railed.deepGradRatioNoSkip).toBeCloseTo(plain.deepGradRatio, 12);
    expect(text('06-skip')).toContain(
      `it now gets ${size(railed.deepGradRatio)}× the gradient Layer 6 gets, where it got ${size(plain.deepGradRatio)}×`,
    );
  });

  it('beat 07: each block multiplies without pre-norm and adds with it, by the amounts the text gives', () => {
    const raw = deep({ act: 'relu', scale: 1.65, skip: true }).snapshot();
    const normed = deep({ act: 'relu', scale: 1.65, skip: true, norm: true }).snapshot();
    const acts = (s: BackpropPayload): number[] => s.deepLayers.map((l) => l.actNorm);
    for (let i = 1; i < DEEP_LAYER_COUNT; i++) {
      expect(Math.abs(acts(raw)[i] / acts(raw)[i - 1] - 2.5)).toBeLessThan(0.15);
      expect(Math.abs(acts(normed)[i] - acts(normed)[i - 1] - 2)).toBeLessThan(0.2);
    }
    const said = text('07-norm');
    expect(said).toContain('each block multiplies its input by about 2.5');
    expect(said).toContain(
      `by Layer 6 the signal is ${size(acts(raw)[5])} and the gradient ${size(raw.deepGlobalGradNorm)}`,
    );
    expect(raw.deepGradRatio).toBeGreaterThan(EXPLODING_RATIO);
    expect(said).toContain('so each block adds about 2 instead');
    expect(said).toContain(
      `Layer 6 reads ${size(acts(normed)[5])} and the gradient ${normed.deepGlobalGradNorm.toFixed(0)}`,
    );
    expect(said).toContain(
      `read Layer 6: ${size(acts(raw)[5])} where it was ${size(acts(normed)[5])}`,
    );
  });

  it('beat 07: the runs end as the text says', () => {
    const said = text('07-norm');
    const opening = deep({ act: 'relu', scale: 1.65, skip: true, norm: true, clip: true });
    const trained = run(opening).end;
    expect(trained.deepConverged).toBe(true);
    expect(said).toContain(
      `Turn it back ON and RUN: the loss falls under ${DEEP_SOLVED_LOSS} at step ${trained.deepSolvedSince!.toLocaleString('en-US')}`,
    );

    const unclipped = run(deep({ act: 'relu', scale: 1.65, skip: true, norm: true })).end;
    expect(unclipped.deepRanAway).toBe(true);
    expect(said).toContain(`With CLIP ∇ off it runs away by step ${unclipped.deepRanAwayStep}`);

    // The text says pre-norm holds the size of the signal, not of the step, and stops there. It must
    // not say pre-norm makes this chain train sooner: with clipping alone it trains in fewer steps.
    const clipOnly = run(deep({ act: 'relu', scale: 1.65, skip: true, clip: true })).end;
    expect(clipOnly.deepConverged).toBe(true);
    expect(clipOnly.deepSolvedSince!).toBeLessThan(trained.deepSolvedSince!);
    expect(said).toContain('It holds the size of the signal, not of the step');
    expect(said).not.toMatch(/faster|sooner|stabili/i);
  });
});

describe('Chapter 03 shallow beats', () => {
  const single = (activation: FoldActivation, sample: number, drive: number): BackpropPayload => {
    const engine = new BackpropEngine();
    engine.configure({
      mode: 'single-sample',
      activation,
      selectedSample: sample,
      saturationDrive: drive,
      resetWeights: true,
    });
    return engine.snapshot();
  };
  const preset = (activation: FoldActivation, word: string): number =>
    DRIVE_PRESETS[activation].find((p) => p.label.startsWith(word))!.drive;

  it('beat 03: each drive button names the state of h₁ at every corner', () => {
    for (const corner of XOR_SAMPLES) {
      const active = single('tanh', corner.index, preset('tanh', 'ACTIVE'));
      expect(active.h1Saturated).toBe(false);
      expect(active.nodes.h1.localSlope).toBeGreaterThan(0.5);

      const saturated = single('tanh', corner.index, preset('tanh', 'SATURATED'));
      expect(saturated.h1Saturated).toBe(true);
      expect(saturated.nodes.h1.localSlope).toBeLessThan(0.02);
      expect(hint('03-vanish', saturated)).toContain(`tanh′(z₁) = ${saturated.nodes.h1.localSlope.toFixed(3)}`);

      const on = single('relu', corner.index, preset('relu', 'ON'));
      expect(on.nodes.h1.localSlope).toBe(1);
      expect(hint('03-vanish', on)).toBe('');

      const off = single('relu', corner.index, preset('relu', 'OFF'));
      expect(off.nodes.h1.localSlope).toBe(0);
      expect(Math.abs(off.edges.w11.grad)).toBe(0);
      expect(Math.abs(off.edges.w12.grad)).toBe(0);
      expect(hint('03-vanish', off)).toContain('no blame passes back to w₁₁ and w₁₂');
    }
    // No button calls a tanh unit dead: at −1.4 its slope is between 0.15 and 0.67.
    expect(DRIVE_PRESETS.tanh.some((p) => /DEAD|OFF/.test(p.label))).toBe(false);
    for (const corner of XOR_SAMPLES) {
      expect(single('tanh', corner.index, -1.4).h1Saturated).toBe(false);
    }
    expect(stripGlossaryMarkup(CHAPTER_03_BEATS.find((b) => b.id === '03-vanish')!.prompt)).toContain(
      'between ACTIVE (0.0) and SATURATED (+3.1). Then switch to RELU, press OFF (−1.4)',
    );
  });

  it('beat 03: the saturation hint appears exactly when the engine calls h₁ saturated', () => {
    for (const activation of ['tanh', 'relu'] as const) {
      for (const corner of XOR_SAMPLES) {
        for (let drive = -2.5; drive <= 3.5; drive += 0.25) {
          const s = single(activation, corner.index, drive);
          const said = hint('03-vanish', s);
          expect(said !== '').toBe(s.h1Saturated);
          if (activation === 'relu' && said) expect(s.nodes.h1.localSlope).toBe(0);
          if (activation === 'tanh' && said) expect(s.nodes.h1.localSlope).toBeLessThan(0.08);
        }
      }
    }
  });

  it('beat 04: once XOR is solved the plate shows a band along the diagonal, as the hint says', () => {
    for (const activation of ['tanh', 'relu'] as const) {
      const engine = new BackpropEngine();
      engine.configure({ mode: 'xor-batch', activation, resetWeights: true });
      let solvedFrames = 0;
      for (let step = 0; step <= 80; step++) {
        const s = engine.snapshot();
        const said = hint('04-xor-backprop', s);
        expect(said !== '').toBe(s.errorCount === 0);
        if (s.errorCount === 0) {
          solvedFrames++;
          const res = s.xorGridRes;
          const cell = (v: number): number => Math.round(((v - XOR_GRID_MIN) / (XOR_GRID_MAX - XOR_GRID_MIN)) * (res - 1));
          const one = (x: number, y: number): boolean => s.xorGridProbs[cell(y) * res + cell(x)] > 0.5;
          const flips = (line: boolean[]): number => line.filter((v, i) => i > 0 && v !== line[i - 1]).length;
          const ticks = Array.from({ length: res }, (_, k) => XOR_GRID_MIN + (k / (res - 1)) * (XOR_GRID_MAX - XOR_GRID_MIN));
          // Along the diagonal through (0,0) and (1,1): class 0 from end to end.
          expect(ticks.every((t) => !one(t, t))).toBe(true);
          // Across it: class 1, the band of 0, class 1 again.
          const across = ticks.map((t) => one(t, XOR_GRID_MIN + XOR_GRID_MAX - t));
          expect(across[0]).toBe(true);
          expect(across[res - 1]).toBe(true);
          expect(flips(across)).toBe(2);
        }
        if (s.converged) break;
        engine.trainStep();
      }
      expect(solvedFrames).toBeGreaterThan(10);
    }
  });
});

describe('Chapter 03 deep hints say only what the run shows', () => {
  it('every sentence of every hint is true of the state it is shown on, in all 96 settings', () => {
    const outcomes = { ranAway: 0, trained: 0, stuck: 0, outOfSteps: 0 };
    for (const setting of ALL_SETTINGS) {
      const { frames, end } = runOf(setting);
      // First step of the stay under the line that the run ends on, and the highest loss so far at each step.
      let firstUnder = frames.length;
      while (firstUnder > 0 && frames[firstUnder - 1].deepLoss < DEEP_SOLVED_LOSS) firstUnder--;
      const peakSoFar: number[] = [];
      for (const f of frames) peakSoFar.push(Math.max(peakSoFar[peakSoFar.length - 1] ?? -Infinity, f.deepLoss));
      const sampled = [...frames.slice(0, 12), ...frames.filter((_, i) => i % 97 === 0), end];
      for (const s of sampled) {
        // The run's record is the run: its start, its highest loss so far and the step that set it.
        expect(s.deepStartLoss).toBe(frames[0].deepLoss);
        if (Number.isFinite(s.deepLoss)) {
          expect(s.deepPeakLoss).toBe(peakSoFar[s.step]);
          expect(frames[s.deepPeakStep].deepLoss).toBe(s.deepPeakLoss);
        }
        for (const beat of DEEP_BEATS) {
          const said = hint(beat, s);
          const unfinished = !s.deepFinished;

          expect(said.includes('ran away')).toBe(s.deepRanAway);
          if (s.deepRanAway) {
            expect(!(s.deepLoss <= DEEP_RUNAWAY_LOSS)).toBe(true);
            expect(said).toContain(`${lossText(s.deepStartLoss)} at the start, ${lossText(s.deepLoss)} at step ${s.step}`);
            expect(setting.clip).toBe(false);
          }
          expect(said.includes('Trained')).toBe(s.deepConverged && s.step > 0);
          if (said.includes('Trained')) {
            expect(s.deepLoss).toBeLessThan(DEEP_SOLVED_LOSS);
            expect(said).toContain(`at step ${s.deepSolvedSince!.toLocaleString('en-US')}`);
            if (s === end) expect(s.deepSolvedSince).toBe(firstUnder);
            expect(frames[s.deepSolvedSince!].deepLoss).toBeLessThan(DEEP_SOLVED_LOSS);
            expect(frames[s.deepSolvedSince! - 1].deepLoss).toBeGreaterThanOrEqual(DEEP_SOLVED_LOSS);
            if (said.includes('after a jump')) {
              expect(said).toContain(`a jump to ${size(s.deepPeakLoss)} at step ${s.deepPeakStep}`);
              expect(frames[s.deepPeakStep].deepLoss).toBe(s.deepPeakLoss);
              expect(peakSoFar[s.step]).toBe(s.deepPeakLoss);
            }
          }
          const offLayers = setting.act === 'relu' ? s.deepLayers.filter((l) => l.meanLocalSlope === 0) : [];
          expect(said.includes('Stuck')).toBe(s.deepNoGradient && !s.deepConverged);
          if (said.includes('Stuck')) {
            expect(s.deepGlobalGradNorm).toBeLessThan(DEEP_NO_GRADIENT);
            expect(said.includes('all six layers')).toBe(offLayers.length === DEEP_LAYER_COUNT);
            expect(said.includes('switched off')).toBe(offLayers.length > 0);
          }
          expect(said.includes('Out of steps')).toBe(
            s.step >= DEEP_STEP_BUDGET && !s.deepConverged && !s.deepRanAway && !s.deepNoGradient,
          );

          const ratio = s.deepGradRatio;
          expect(said.includes('cannot learn')).toBe(unfinished && beat !== '07-norm' && offLayers.length > 0);
          if (said.includes('cannot learn')) {
            expect(said).toContain(offLayers.length === 6 ? 'all six layers' : `${offLayers.length} of the six layers`);
            for (const layer of offLayers) expect(layer.weightGradNorm).toBe(0);
          }
          const reads = unfinished && beat !== '07-norm' && offLayers.length === 0;
          expect(said.includes('Vanishing gradient')).toBe(reads && ratio < VANISHING_RATIO);
          expect(said.includes('Exploding gradient')).toBe(reads && ratio > EXPLODING_RATIO);
          if (reads) expect(said).toContain(`Layer 1 gets ${size(ratio)}× the gradient Layer 6 gets`);
          expect(said.includes('+x')).toBe(reads && setting.skip);
          if (said.includes('+x')) expect(said).toContain(`on these same weights: ${size(s.deepGradRatioNoSkip)}×`);

          expect(said.includes('forward signal')).toBe(unfinished && beat === '07-norm');
          if (said.includes('forward signal')) {
            expect(said).toContain(
              `${size(s.deepLayers[0].actNorm)} at Layer 1 and ${size(s.deepLayers[5].actNorm)} at Layer 6`,
            );
          }

          if (said.includes('CLIP ∇ divides')) {
            expect(setting.clip).toBe(true);
            expect(1 / s.deepClipScale).toBeCloseTo(s.deepGlobalGradNorm, 6);
            expect(said).toContain(`divides this step by ${size(s.deepGlobalGradNorm)}`);
          }
          if (unfinished && setting.clip) {
            expect(said.includes('CLIP ∇ divides')).toBe(s.deepClipScale < 1);
          }
          if (said.includes('CLIP ∇ is off')) expect(setting.clip).toBe(false);
          if (said.includes('whole gradient has size')) {
            expect(said).toContain(`has size ${size(s.deepGlobalGradNorm)} and CLIP ∇ is off`);
          }
        }
        const banner = deepBanner(s);
        expect(banner.text.includes('SKIP ARCH')).toBe(setting.skip);
        expect(banner.text).toContain(`RATIO: ${size(s.deepGradRatio)}×`);
        expect(banner.tone === 'trained').toBe(s.deepConverged);
      }
      if (end.deepRanAway) outcomes.ranAway++;
      else if (end.deepConverged) outcomes.trained++;
      else if (end.deepNoGradient) outcomes.stuck++;
      else outcomes.outOfSteps++;
    }
    // Every way a run can end is reached by some setting, so each branch above has been exercised.
    expect(outcomes.ranAway).toBe(4);
    expect(outcomes.trained).toBeGreaterThan(10);
    expect(outcomes.stuck).toBeGreaterThan(5);
    expect(outcomes.outOfSteps).toBeGreaterThan(10);
    expect(outcomes.ranAway + outcomes.trained + outcomes.stuck + outcomes.outOfSteps).toBe(96);
  }, SWEEP_TIMEOUT_MS);

  it('the +x comparison is the ratio of the same weights with the rails off', () => {
    for (const setting of ALL_SETTINGS.filter((s) => s.skip && !s.clip)) {
      const railed = deep(setting).snapshot();
      const plain = deep({ ...setting, skip: false }).snapshot();
      expect(railed.deepGradRatioNoSkip).toBeCloseTo(plain.deepGradRatio, 12);
    }
  });

  it('no run with clipping on runs away, and a run that has ended takes no more steps', () => {
    for (const setting of ALL_SETTINGS.filter((s) => s.clip)) {
      expect(runOf(setting).end.deepRanAway).toBe(false);
    }
    for (const setting of [
      { act: 'relu', scale: 1.65, skip: true, norm: true },
      { act: 'relu', scale: 1.65, skip: true, norm: true, clip: true },
      { act: 'sigmoid', scale: 1.0 },
    ] as const) {
      const engine = deep(setting);
      const { end } = run(engine);
      expect(end.deepRanAway || end.deepConverged || end.step === DEEP_STEP_BUDGET).toBe(true);
      if (end.deepConverged) expect(end.deepSolvedSince).toBe(end.step);
      for (let i = 0; i < 5; i++) engine.trainStep();
      const after = engine.snapshot();
      expect(after.step).toBe(end.step);
      expect(after.deepLoss).toBe(end.deepLoss);
    }
  }, SWEEP_TIMEOUT_MS);

  it('a change to the wiring starts a new run; the clip switch does not', () => {
    const engine = deep({ act: 'relu', scale: 1.65, skip: true, norm: true, clip: true });
    const start = engine.snapshot().deepStartLoss;
    for (let i = 0; i < 20; i++) engine.trainStep();
    engine.setClipGradients(false);
    expect(engine.snapshot().step).toBe(20);
    expect(engine.snapshot().deepStartLoss).toBe(start);
    engine.configure({ layerNorm: false });
    const restarted = engine.snapshot();
    expect(restarted.step).toBe(0);
    expect(restarted.deepStartLoss).toBe(restarted.deepLoss);
    expect(restarted.deepStartLoss).not.toBe(start);
    expect(restarted.deepPeakStep).toBe(0);
  });
});

describe('Chapter 03 stage', () => {
  it('the backward pulse on each link is sized by the blame arriving at the layer it enters', () => {
    const view = new BackpropView({});
    const engine = deep({ act: 'sigmoid' });
    const s = engine.snapshot();
    view.apply(s);
    const links = (view as unknown as { deepLinks: { targetBwdMag: number }[] }).deepLinks;
    expect(links).toHaveLength(DEEP_LAYER_COUNT - 1);
    links.forEach((link, l) => {
      expect(link.targetBwdMag).toBeCloseTo(Math.min(1, Math.log10(1 + s.deepLayers[l].upstreamGradNorm * 10) * 0.85), 12);
    });
    // On the sigmoid chain the blame shrinks toward Layer 1, and so do the pulses.
    for (let l = 1; l < links.length; l++) expect(links[l].targetBwdMag).toBeGreaterThan(links[l - 1].targetBwdMag);
    view.dispose();
  });

  it('a floor pad picks the same corner as its place on the plate, as the beat 04 prompt says', () => {
    const view = new BackpropView({});
    const engine = new BackpropEngine();
    engine.configure({ mode: 'xor-batch', activation: 'tanh', resetWeights: true });
    view.apply(engine.snapshot());
    for (let i = 0; i < 4; i++) {
      const down = new THREE.Ray(new THREE.Vector3(-3.45 + i * 2.3, 5, 3.05), new THREE.Vector3(0, -1, 0));
      expect(view.pickInspectable(down)).toBe(`corner:${i}`);
    }
    expect(view.pickInspectable(new THREE.Ray(new THREE.Vector3(-3.45, 5, 3.9), new THREE.Vector3(0, -1, 0)))).toBeNull();
    expect(stripGlossaryMarkup(CHAPTER_03_BEATS.find((b) => b.id === '04-xor-backprop')!.prompt)).toContain(
      'on the 2D XOR plate (or floor pads)',
    );
    view.dispose();
  });
});
