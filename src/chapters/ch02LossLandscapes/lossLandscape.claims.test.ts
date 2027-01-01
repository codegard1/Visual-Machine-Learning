import { describe, expect, it } from 'vitest';
import { stripGlossaryMarkup } from '../glossary';
import type { Chapter02BeatId, LandscapeKind, OptimizerRacerId } from '../types';
import { landscapeBanner, landscapeHint } from './landscapeHints';
import { ALL_RACERS, BEAT_SETUPS, BOWL_STEP_SIZES, RAVINE_STEP_SIZES } from './landscapeSetups';
import {
  ARRIVAL_RADIUS,
  LossLandscapeEngine,
  SETTLE_STEPS,
  STEP_BUDGET,
  curvatureAt,
  defaultLrForLandscape,
  defaultStartForLandscape,
  evaluateGradient,
  evaluateLoss,
  minimaForLandscape,
  type LossLandscapePayload,
  type RacerStateSnapshot,
} from './lossLandscapeEngine';
import { CHAPTER_02_BEATS } from './lossLandscapesBeats';

/**
 * Every number and every named behaviour in Chapter 02's text, its dock and its hints is
 * measured here from the engine. Change the surface, a step size or a start and the matching
 * sentence has to change with it, or this file fails.
 */

const SMOOTH: readonly LandscapeKind[] = ['smooth-bowl', 'ravine', 'saddle', 'banana', 'dual-minima'];

/** Everything a beat says: lede, narrative, prompt and the glosses on its equation. */
function text(id: Chapter02BeatId): string {
  const beat = CHAPTER_02_BEATS.find((b) => b.id === id)!;
  const glosses = (beat.equationParts ?? []).map((part) => part.gloss ?? '');
  return stripGlossaryMarkup([beat.lede, beat.equation, ...beat.narrative, beat.prompt, ...glosses].join(' '));
}

interface Trace {
  readonly end: LossLandscapePayload;
  /** One snapshot per step, the start included. */
  readonly frames: readonly LossLandscapePayload[];
}

/** Runs a setup until the engine says nothing more will happen. */
function run(setup: ConstructorParameters<typeof LossLandscapeEngine>[0]): Trace {
  const engine = new LossLandscapeEngine(setup);
  const frames = [engine.snapshot()];
  while (!frames[frames.length - 1].finished) {
    engine.trainStep();
    frames.push(engine.snapshot());
  }
  return { end: frames[frames.length - 1], frames };
}

const racer = (s: LossLandscapePayload, id: OptimizerRacerId): RacerStateSnapshot =>
  s.racers.find((r) => r.id === id)!;

/** How many steps raised the first racer's loss, counted while it was still on the map. */
function stepsThatRose(trace: Trace): number {
  let rose = 0;
  for (let i = 1; i < trace.frames.length; i++) {
    const now = trace.frames[i].racers[0];
    if (now.diverged) break;
    if (now.loss > trace.frames[i - 1].racers[0].loss) rose++;
  }
  return rose;
}

/** How many steps took the first racer to the other side of the minimum along w₂. */
function crossings(trace: Trace): number {
  const bottom = trace.end.minima[0].w2;
  let count = 0;
  for (let i = 1; i < trace.frames.length; i++) {
    const before = trace.frames[i - 1].racers[0].w2 - bottom;
    const after = trace.frames[i].racers[0].w2 - bottom;
    if (before * after < 0) count++;
  }
  return count;
}

describe('Chapter 02: the surfaces', () => {
  it('marks every minimum where the slope is zero and the surface curves up', () => {
    for (const kind of SMOOTH) {
      const minima = minimaForLandscape(kind);
      expect(minima.length).toBeGreaterThan(0);
      for (const m of minima) {
        const [g1, g2] = evaluateGradient(kind, m.w1, m.w2);
        expect(Math.hypot(g1, g2)).toBeLessThan(1e-8);
        expect(curvatureAt(kind, m.w1, m.w2)[0]).toBeGreaterThan(0);
        expect(m.loss).toBeCloseTo(evaluateLoss(kind, m.w1, m.w2), 12);
      }
      // Lowest first, and only the lowest (or its equals) carry the flag.
      expect(minima[0].lowest).toBe(true);
      for (const m of minima) expect(m.lowest).toBe(m.loss - minima[0].loss < 1e-9);
    }
    expect(minimaForLandscape('step-staircase')).toEqual([]);
    expect(minimaForLandscape('saddle').map((m) => m.lowest)).toEqual([true, true]);
    expect(minimaForLandscape('dual-minima').map((m) => m.lowest)).toEqual([true, false]);
  });

  it('has no minimum the markers leave out: every descent that stays on the map ends on one', () => {
    for (const kind of SMOOTH) {
      const minima = minimaForLandscape(kind);
      // A step small enough for the steepest part of each surface.
      const lr = 0.02;
      let ended = 0;
      for (let i = 0; i < 9; i++) {
        for (let j = 0; j < 9; j++) {
          let w1 = -1.83 + i * 0.457;
          let w2 = -1.79 + j * 0.449;
          let onMap = true;
          for (let step = 0; step < 40000 && onMap; step++) {
            const [g1, g2] = evaluateGradient(kind, w1, w2);
            w1 -= lr * g1;
            w2 -= lr * g2;
            onMap = Math.abs(w1) < 3 && Math.abs(w2) < 3;
          }
          if (!onMap) continue;
          ended++;
          const nearest = Math.min(...minima.map((m) => Math.hypot(w1 - m.w1, w2 - m.w2)));
          expect(nearest, `${kind} from grid point ${i},${j}`).toBeLessThan(1e-3);
        }
      }
      expect(ended, kind).toBeGreaterThan(40);
    }
  });

  it('computes the bowl as the mean squared error its name and equation state', () => {
    // Six points; the beat's equation reads (1/n)·∑(w₁xᵢ + w₂ − yᵢ)².
    const sample = new LossLandscapeEngine({ landscape: 'smooth-bowl', startW1: 0.3, startW2: -0.2 }).snapshot();
    const residuals = sample.coupledSamples.map((p) => p.predictedY - p.targetY);
    const mean = residuals.reduce((sum, e) => sum + e * e, 0) / residuals.length;
    expect(evaluateLoss('smooth-bowl', 0.3, -0.2)).toBeCloseTo(mean, 12);
    expect(residuals.length).toBe(6);
    expect(text('01-staircase')).toContain('L_MSE(w) = (1/n)·∑(w₁xᵢ + w₂ − yᵢ)²');
  });
});

describe('Chapter 02: what the text says, measured', () => {
  it('beat 02: each step size does what its name says, at the step the prompt gives', () => {
    const setup = BEAT_SETUPS['02-bowl'];
    const traces = new Map(BOWL_STEP_SIZES.map((size) => [size.label, run({ ...setup, learningRate: size.lr })]));
    const creep = traces.get('CREEP')!;
    const steady = traces.get('STEADY')!;
    const zigzag = traces.get('ZIG-ZAG')!;
    const explode = traces.get('EXPLODE')!;

    // CREEP and STEADY go straight down and arrive; STEADY gets there sooner.
    for (const trace of [creep, steady]) {
      expect(trace.end.racers[0].settled).toBe(true);
      expect(stepsThatRose(trace)).toBe(0);
      expect(crossings(trace)).toBe(0);
    }
    expect(steady.end.racers[0].insideSince!).toBeLessThan(creep.end.racers[0].insideSince!);

    // ZIG-ZAG lands on the far side of the bottom on every step until it is there, and still never climbs.
    const zigArrival = zigzag.end.racers[0].insideSince!;
    expect(zigzag.end.racers[0].settled).toBe(true);
    expect(crossings(zigzag)).toBeGreaterThanOrEqual(zigArrival);
    expect(stepsThatRose(zigzag)).toBe(0);

    // EXPLODE lands higher on every step it is still on the map, and then leaves it.
    const left = explode.end.racers[0].divergedStep!;
    expect(explode.end.racers[0].diverged).toBe(true);
    expect(stepsThatRose(explode)).toBe(left - 1);
    expect(left).toBeGreaterThanOrEqual(5);

    const prompt = text('02-bowl');
    expect(prompt).toContain(
      `CREEP (0.08) arrives at step ${creep.end.racers[0].insideSince} and STEADY (0.32) at step ${steady.end.racers[0].insideSince}`,
    );
    expect(prompt).toContain(`ZIG-ZAG (0.94) crosses the bottom on every step and still arrives at step ${zigArrival}`);
    expect(prompt).toContain(`EXPLODE (1.12) lands higher each time and leaves the map at step ${left}`);

    // The dock's buttons carry the same four sizes.
    expect(BOWL_STEP_SIZES.map((s) => `${s.label} (${s.lr.toFixed(2)})`)).toEqual([
      'CREEP (0.08)',
      'STEADY (0.32)',
      'ZIG-ZAG (0.94)',
      'EXPLODE (1.12)',
    ]);
  });

  it('beat 02: the largest safe step size is 2 ÷ the steepest curvature, as stated', () => {
    const bottom = minimaForLandscape('smooth-bowl')[0];
    const steepest = curvatureAt('smooth-bowl', bottom.w1, bottom.w2)[1];
    const limit = 2 / steepest;
    expect(text('02-bowl')).toContain(`under ${limit.toFixed(2)}, which is 2 divided by the bowl’s steepest curvature, ${steepest.toFixed(2)}`);
    expect(text('02-bowl')).toContain(`Past η = ${limit.toFixed(2)} on this bowl`);

    const setup = BEAT_SETUPS['02-bowl'];
    const under = run({ ...setup, learningRate: limit - 0.02 });
    const over = run({ ...setup, learningRate: limit + 0.02 });
    expect(under.end.racers[0].settled).toBe(true);
    expect(stepsThatRose(under)).toBe(0);
    expect(over.end.racers[0].settled).toBe(false);
    expect(stepsThatRose(over)).toBeGreaterThan(0);
    // Every size on the slider below the limit arrives; the old rule finished them all at step 18.
    const arrivals = [0.2, 0.5, 0.8].map((lr) => run({ ...setup, learningRate: lr }).end.racers[0].insideSince);
    expect(new Set(arrivals).size).toBe(3);
  });

  it('beat 03: the ravine is as steep as the equation says, and its three step sizes end where the prompt says', () => {
    const [gentle, steep] = curvatureAt('ravine', 0, 0);
    expect(steep).toBeCloseTo(12.8, 6);
    expect(gentle).toBeCloseTo(0.12, 6);
    expect(text('03-ravine')).toContain(`κ = λ_max / λ_min = 12.8 / 0.12 ≈ ${Math.round(steep / gentle)}`);
    expect(text('03-ravine')).toContain(`${Math.round(steep / gentle)} times steeper across than along`);
    expect(text('03-ravine')).toContain(`no step size above ${(2 / steep).toFixed(3)} (2 ÷ 12.8)`);

    const setup = BEAT_SETUPS['03-ravine'];
    const traces = new Map(RAVINE_STEP_SIZES.map((size) => [size.label, run({ ...setup, learningRate: size.lr })]));
    const crawl = traces.get('CRAWL')!;
    const bounce = traces.get('WALL BOUNCE')!;
    const diverge = traces.get('DIVERGE')!;

    // CRAWL never crosses the floor after its first approach; WALL BOUNCE crosses it on every step.
    expect(crossings(crawl)).toBeLessThanOrEqual(1);
    expect(crossings(bounce)).toBe(STEP_BUDGET);
    // Neither arrives in the budget, and the bounce gets closer than the crawl.
    for (const trace of [crawl, bounce]) {
      expect(trace.end.step).toBe(STEP_BUDGET);
      expect(trace.end.converged).toBe(false);
      expect(stepsThatRose(trace)).toBe(0);
    }
    expect(bounce.end.racers[0].distance).toBeLessThan(crawl.end.racers[0].distance);
    // Just under the limit, a step closes under 2% of what is left along the floor.
    const bounceRate = RAVINE_STEP_SIZES[1].lr;
    expect(bounceRate).toBeLessThan(2 / steep);
    expect(bounceRate * gentle).toBeLessThan(0.02);
    expect(bounceRate * gentle).toBeGreaterThan(0.015);
    // DIVERGE is over the limit and climbs out.
    expect(RAVINE_STEP_SIZES[2].lr).toBeGreaterThan(2 / steep);
    expect(diverge.end.racers[0].diverged).toBe(true);

    const prompt = text('03-ravine');
    expect(prompt).toContain(
      `After ${STEP_BUDGET} steps CRAWL (0.04) is still ${crawl.end.racers[0].distance.toFixed(2)} from the minimum and WALL BOUNCE (0.148) is ${bounce.end.racers[0].distance.toFixed(2)} from it`,
    );
    expect(prompt).toContain(`DIVERGE (0.162) leaves the map at step ${diverge.end.racers[0].divergedStep}`);
    expect(prompt).toContain('each step closes under 2% of the distance left along the floor');
  });

  it('beat 04: in the ravine the three newer optimizers arrive and plain descent does not, as the lede says', () => {
    const { end } = run(BEAT_SETUPS['04-optimizers']);
    for (const id of ['momentum', 'rmsprop', 'adam'] as const) expect(racer(end, id).settled).toBe(true);
    expect(racer(end, 'sgd').settled).toBe(false);
    expect(end.step).toBe(STEP_BUDGET);
    // The prompt points at the computed hint and states no step counts of its own.
    expect(text('04-optimizers')).toContain('RUN THE RAVINE and read the order of arrival below');
    expect(CHAPTER_02_BEATS.find((b) => b.id === '04-optimizers')!.prompt).not.toMatch(/\d/);
  });

  it('beat 04: on the saddle, who leaves the ridge first and who settles first are the two orders the text gives', () => {
    const kind = 'saddle';
    const [startW1, startW2] = defaultStartForLandscape(kind);
    const trace = run({
      landscape: kind,
      learningRate: defaultLrForLandscape(kind),
      activeRacers: ALL_RACERS,
      startW1,
      startW2,
    });
    // Clear of the ridge: half a unit to either side of it.
    const clear = (id: OptimizerRacerId) => trace.frames.findIndex((f) => Math.abs(racer(f, id).w1) > 0.5);
    const settledAt = (id: OptimizerRacerId) => racer(trace.end, id).insideSince;
    expect(racer(trace.end, 'sgd').settled).toBe(true);
    expect(racer(trace.end, 'adam').settled).toBe(true);
    expect(text('04-optimizers')).toContain(
      `RMSProp is clear after ${clear('rmsprop')} step and Adam after ${clear('adam')}; SGD needs ${clear('sgd')}`,
    );
    expect(text('04-optimizers')).toContain(
      `Yet SGD settles first, at step ${settledAt('sgd')}, and Adam at ${settledAt('adam')}`,
    );
    for (const id of ['momentum', 'rmsprop'] as const) {
      const other = racer(trace.end, id);
      if (other.settled) expect(settledAt('sgd')!).toBeLessThan(other.insideSince!);
    }
    expect(clear('rmsprop')).toBeLessThan(clear('adam'));
    expect(clear('adam')).toBeLessThan(clear('sgd'));
    expect(settledAt('sgd')!).toBeLessThan(settledAt('adam')!);
  });
});

describe('Chapter 02: hints and banners say only what the run shows', () => {
  it('reports the staircase as stuck, and says nothing about terraces on any other surface', () => {
    const stairs = new LossLandscapeEngine(BEAT_SETUPS['01-staircase']);
    const before = stairs.snapshot();
    expect(landscapeHint(before)).toEqual({
      text: 'Stuck. Every terrace is flat, so the slope is zero and a step moves nothing.',
      tone: 'warn',
    });
    expect(landscapeBanner(before).text).toBe('FLAT TERRACE · SLOPE 0 · A STEP MOVES NOTHING');
    // The sentence is true: a step moves nothing.
    stairs.trainStep();
    expect(stairs.snapshot().primaryW1).toBe(before.primaryW1);
    expect(stairs.snapshot().primaryW2).toBe(before.primaryW2);
    // Put on the terrace with no mistakes, there is nothing to be stuck short of.
    stairs.setStartWeights(before.minW1, before.minW2);
    expect(stairs.snapshot().primaryLoss).toBe(0);
    expect(landscapeHint(stairs.snapshot())).toBeNull();

    for (const kind of SMOOTH) {
      for (const racers of [['sgd'] as const, ALL_RACERS]) {
        for (const [w1, w2] of [defaultStartForLandscape(kind), [-0.9, 0.6], [1.2, -1.1], [0.3, 1.6]] as const) {
          const trace = run({ landscape: kind, activeRacers: racers, startW1: w1, startW2: w2 });
          for (const frame of trace.frames) {
            const said = `${landscapeHint(frame)?.text ?? ''} ${landscapeBanner(frame).text}`;
            expect(said.toLowerCase(), `${kind} from ${w1},${w2}`).not.toContain('terrace');
          }
        }
      }
    }
  });

  it('never says "reached", "left the map" or "out of steps" unless the racer named has done so', () => {
    const starts: readonly (readonly [number, number])[] = [
      [-1.4, 1.3],
      [-0.4, 0.5],
      [1.5, 1.5],
      [0.2, -1.6],
      [-1.7, -0.3],
    ];
    let checked = 0;
    for (const kind of SMOOTH) {
      for (const lr of [0.05, defaultLrForLandscape(kind), 0.6, 1.1]) {
        for (const [w1, w2] of starts) {
          const trace = run({ landscape: kind, learningRate: lr, activeRacers: ['sgd'], startW1: w1, startW2: w2 });
          for (const frame of trace.frames) {
            const r = frame.racers[0];
            const hint = landscapeHint(frame)?.text ?? '';
            const banner = landscapeBanner(frame).text;
            const where = `${kind} η=${lr} from ${w1},${w2} at step ${frame.step}: "${hint}"`;
            expect(/Reached|Settled/.test(hint), where).toBe(r.settled);
            expect(hint.includes('Left the map'), where).toBe(r.diverged);
            expect(hint.includes('Out of steps'), where).toBe(
              !r.settled && !r.diverged && !r.stalled && frame.step === STEP_BUDGET,
            );
            expect(banner.includes('SINCE STEP'), where).toBe(r.settled);
            expect(banner.includes('LEFT THE MAP'), where).toBe(r.diverged);
            if (r.settled) {
              // "At a minimum" means within the radius, and has for the last few steps.
              expect(r.distance).toBeLessThan(ARRIVAL_RADIUS);
              expect(frame.step - r.insideSince! + 1).toBeGreaterThanOrEqual(SETTLE_STEPS);
              expect(hint).toContain(`at step ${r.insideSince}`);
            }
            if (r.diverged) expect(hint).toContain(`Left the map at step ${r.divergedStep}.`);
            checked++;
          }
        }
      }
    }
    expect(checked).toBeGreaterThan(2000);
  });

  it('is not "at a minimum" half a unit away from it, and has no earliest step for getting there', () => {
    // The old rule called the ravine converged 0.5 from its minimum, and never before step 18.
    const ravine = run({ ...BEAT_SETUPS['03-ravine'] });
    for (const frame of ravine.frames) {
      if (frame.converged) expect(frame.racers[0].distance).toBeLessThan(ARRIVAL_RADIUS);
    }
    expect(ravine.frames.some((f) => f.racers[0].distance < 0.5 && !f.converged)).toBe(true);

    const quick = run({ ...BEAT_SETUPS['02-bowl'], learningRate: 0.5 });
    expect(quick.end.converged).toBe(true);
    expect(quick.end.step).toBeLessThan(18);
    expect(landscapeHint(quick.end)).toEqual({
      text: `Reached the minimum at step ${quick.end.racers[0].insideSince}.`,
      tone: 'good',
    });
  });

  it('names the basin a racer settled in, with both losses, on the surface that has two', () => {
    const kind = 'dual-minima';
    const [deeper, shallower] = minimaForLandscape(kind);
    const [startW1, startW2] = defaultStartForLandscape(kind);
    const lr = defaultLrForLandscape(kind);

    const shallow = run({ landscape: kind, learningRate: lr, activeRacers: ['sgd'], startW1, startW2 }).end;
    expect(shallow.racers[0].minimumIndex).toBe(1);
    expect(landscapeHint(shallow)).toEqual({
      text: `Settled in the shallower basin at step ${shallow.racers[0].insideSince}: loss ${shallower.loss.toFixed(2)} there, ${deeper.loss.toFixed(2)} in the deeper one.`,
      tone: 'warn',
    });
    expect(landscapeBanner(shallow).text).toContain('IN THE SHALLOWER BASIN SINCE STEP');

    const deep = run({ landscape: kind, learningRate: lr, activeRacers: ['sgd'], startW1: 0.4, startW2: -1.2 }).end;
    expect(deep.racers[0].minimumIndex).toBe(0);
    expect(landscapeHint(deep)).toEqual({
      text: `Reached the deeper basin at step ${deep.racers[0].insideSince}.`,
      tone: 'good',
    });

    // The saddle's two minima are equal, so neither is "the" minimum and neither is shallower.
    const [sw1, sw2] = defaultStartForLandscape('saddle');
    const saddle = run({ landscape: 'saddle', activeRacers: ['sgd'], startW1: sw1, startW2: sw2 }).end;
    expect(landscapeHint(saddle)?.text).toBe(`Reached a minimum at step ${saddle.racers[0].insideSince}.`);
  });

  it('calls a saddle point a flat spot that is not a minimum', () => {
    // Exactly on the ridge the slope along w₁ is zero, so plain descent slides to the saddle point and stops.
    const { end } = run({ landscape: 'saddle', learningRate: 0.24, activeRacers: ['sgd'], startW1: 0, startW2: 1 });
    expect(end.racers[0].stalled).toBe(true);
    expect(end.racers[0].settled).toBe(false);
    expect(Math.hypot(end.racers[0].w1, end.racers[0].w2)).toBeLessThan(1e-3);
    expect(landscapeHint(end)).toEqual({
      text: 'Resting on a flat spot that is not a minimum. The slope here is zero, so no step moves it.',
      tone: 'warn',
    });
    expect(landscapeBanner(end).text).toBe('FLAT SPOT · SLOPE 0 · NOT A MINIMUM');
  });

  it('names each racer in a race: who arrived and when, who left the map, who is still short', () => {
    const ravine = run(BEAT_SETUPS['04-optimizers']);
    const r = (id: OptimizerRacerId) => racer(ravine.end, id);
    expect(landscapeHint(ravine.end)).toEqual({
      text:
        `RMSPROP reached the minimum at step ${r('rmsprop').insideSince}, ADAM at ${r('adam').insideSince}, MOMENTUM at ${r('momentum').insideSince}. ` +
        `After ${STEP_BUDGET} steps SGD is ${r('sgd').distance.toFixed(2)} from the minimum.`,
      tone: 'good',
    });
    expect(landscapeBanner(ravine.end).text).toBe(`STEP ${STEP_BUDGET} · 3 OF 4 AT A MINIMUM`);
    // While it runs, the hint lists only arrivals so far, and is silent before the first.
    const firstArrival = ravine.frames.findIndex((f) => f.racers.some((x) => x.settled));
    expect(landscapeHint(ravine.frames[firstArrival - 1])).toBeNull();
    expect(landscapeHint(ravine.frames[firstArrival])?.text).toBe(
      `RMSPROP reached the minimum at step ${r('rmsprop').insideSince}.`,
    );

    // Over the ravine's limit SGD leaves the map while the others arrive. The old hint said only "Overshot".
    const fast = run({ ...BEAT_SETUPS['04-optimizers'], learningRate: 0.2 });
    const hint = landscapeHint(fast.end)!;
    expect(racer(fast.end, 'sgd').diverged).toBe(true);
    expect(hint.text).toContain(`SGD left the map at step ${racer(fast.end, 'sgd').divergedStep}.`);
    expect(hint.tone).toBe('warn');
    for (const x of fast.end.racers) {
      expect(hint.text.includes(`${x.label} left the map`), x.label).toBe(x.diverged);
    }
    expect(landscapeBanner(fast.end).text).toContain('1 LEFT THE MAP');

    // On the two-basin surface every racer's basin is named.
    const kind = 'dual-minima';
    const [startW1, startW2] = defaultStartForLandscape(kind);
    const dual = run({ landscape: kind, activeRacers: ALL_RACERS, startW1, startW2 }).end;
    const dualHint = landscapeHint(dual)!;
    expect(dual.racers.filter((x) => x.settled).every((x) => x.minimumIndex === 1)).toBe(true);
    expect(dualHint.text).toContain('settled in the shallower basin at step');
    expect(dualHint.text).not.toContain('reached');
    expect(dualHint.tone).toBe('warn');
  });

  it('does not call a racer arrived while it is only passing through', () => {
    // RMSProp's step never shrinks, so on the saddle it passes within reach of a minimum and goes on by.
    const [startW1, startW2] = defaultStartForLandscape('saddle');
    const trace = run({ landscape: 'saddle', activeRacers: ALL_RACERS, startW1, startW2 });
    const passing = trace.frames.filter((f) => {
      const r = racer(f, 'rmsprop');
      return r.insideSince !== null && f.step - r.insideSince + 1 < SETTLE_STEPS;
    });
    expect(passing.length).toBeGreaterThan(0);
    for (const frame of passing) {
      expect(racer(frame, 'rmsprop').settled).toBe(false);
      expect(landscapeHint(frame)?.text ?? '').not.toContain('RMSPROP reached');
    }
    const last = racer(trace.end, 'rmsprop');
    expect(last.settled).toBe(false);
    expect(landscapeHint(trace.end)!.text).toContain(`RMSPROP is ${last.distance.toFixed(2)} from a minimum`);
    expect(SETTLE_STEPS).toBeGreaterThanOrEqual(5);
  });

  it('stops every run at the step budget, and a step after that changes nothing', () => {
    const engine = new LossLandscapeEngine(BEAT_SETUPS['03-ravine']);
    for (let i = 0; i < STEP_BUDGET + 10; i++) engine.trainStep();
    const end = engine.snapshot();
    expect(end.step).toBe(STEP_BUDGET);
    expect(end.finished).toBe(true);
    expect(end.stepBudget).toBe(STEP_BUDGET);
    const [w1, w2] = [end.primaryW1, end.primaryW2];
    engine.trainStep();
    expect(engine.snapshot().primaryW1).toBe(w1);
    expect(engine.snapshot().primaryW2).toBe(w2);
    // The whole path is still there to draw.
    expect(end.racers[0].trail3D.length).toBe((STEP_BUDGET + 1) * 3);
  });
});
