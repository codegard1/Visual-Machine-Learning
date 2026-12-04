import { findSpeedStopIndex, formatSpeedLabel, SPEED_STOPS, speedStopAt } from '../model/speedScale';
import type { ViewPreset } from '../scene/cameraRig';
import type { ViewOptions } from '../scene/sceneController';
import type { TelemetryEvent, TelemetryState, TokenProbability } from '../telemetry/types';
import { Sparkline } from './sparkline';

/** Commands the HUD can issue. Implemented by `main.ts`. */
export interface HudActions {
  togglePlay(): void;
  step(): void;
  reset(): void;
  setLearningRate(lr: number): void;
  setSpeed(stepsPerTick: number, stepIntervalSec: number): void;
  setView(preset: ViewPreset): void;
  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void;
}

export interface HudLimits {
  readonly minLearningRate: number;
  readonly maxLearningRate: number;
  readonly maxStepsPerTick: number;
}

type BooleanViewOption = 'grid' | 'links' | 'pulses' | 'orbit' | 'bloom' | 'manifold';

const VIEWS: readonly ViewPreset[] = ['iso', 'top', 'front', 'side', 'embed'];
const TOGGLES: readonly BooleanViewOption[] = ['grid', 'links', 'pulses', 'orbit', 'bloom', 'manifold'];
const TOGGLE_KEYS: Record<string, BooleanViewOption> = {
  g: 'grid',
  l: 'links',
  p: 'pulses',
  o: 'orbit',
  b: 'bloom',
  m: 'manifold',
};

// Static markup only: all dynamic values are written via `textContent`.
const TEMPLATE = /* html */ `
  <header class="panel title-block">
    <div class="title">VML<span class="sep">//</span>CAD-1</div>
    <div class="subtitle">CHAR-LEVEL LM · TRAINING TELEMETRY</div>
    <div class="meta"><span>DWG VML-001</span><span>REV A</span><span>SHT 1/1</span></div>
  </header>

  <section class="panel metrics">
    <h2>TELEMETRY</h2>
    <dl>
      <dt>STATE</dt><dd data-field="state">--</dd>
      <dt>STEP</dt><dd data-field="step">0</dd>
      <dt>LOSS&nbsp;CE</dt><dd data-field="loss">--</dd>
      <dt>LOSS&nbsp;EMA</dt><dd data-field="ema">--</dd>
      <dt>PERPLEXITY</dt><dd data-field="ppl">--</dd>
      <dt>LR</dt><dd data-field="lr">--</dd>
      <dt>BATCH</dt><dd data-field="batch">--</dd>
      <dt>STEPS/S</dt><dd data-field="sps">0</dd>
      <dt>|W1|&nbsp;|W2|</dt><dd data-field="wmag">--</dd>
    </dl>
    <h3>CROSS-ENTROPY TRACE</h3>
    <canvas class="sparkline"></canvas>
  </section>

  <section class="panel softmax">
    <h2>SOFTMAX<span class="sep">//</span>NEXT TOKEN</h2>
    <div class="probe">
      <span>CTX</span><code data-field="context"></code>
      <span>TGT</span><code data-field="target"></code>
      <span>P</span><code data-field="targetP"></code>
    </div>
    <ol class="topk"></ol>
    <h3>MODEL SAMPLE</h3>
    <pre class="sample" data-field="sample"></pre>
  </section>

  <section class="panel controls">
    <h2>CONTROL</h2>
    <div class="row">
      <button type="button" data-action="play" class="primary">RUN</button>
      <button type="button" data-action="step">STEP</button>
      <button type="button" data-action="reset">RESET</button>
    </div>
    <label class="slider">
      <span>LR</span>
      <input type="range" data-input="lr" step="0.01" />
      <output data-field="lrOut"></output>
    </label>
    <label class="slider">
      <span>SPD</span>
      <input type="range" data-input="speed" step="1" min="0" />
      <output data-field="speedOut"></output>
    </label>
    <div class="row views">
      ${VIEWS.map((v) => `<button type="button" data-view="${v}">${v.toUpperCase()}</button>`).join('')}
    </div>
    <div class="row toggles">
      ${TOGGLES.map((t) => `<button type="button" data-toggle="${t}">${t.toUpperCase()}</button>`).join('')}
    </div>
    <div class="keys">SPACE run/halt · . step · R reset · 1-5 view · G L P O B M toggles · drag/wheel camera</div>
  </section>
`;

/**
 * Retro CAD-style DOM overlay. Purely a view: it renders `TelemetryState` and
 * translates user input into `HudActions`.
 *
 * EXTENSION POINT (Antigravity): panels are independent `<section>`s; add new
 * ones to TEMPLATE and update them in `render()`.
 */
export class Hud {
  private readonly root: HTMLElement;
  private readonly actions: HudActions;
  private readonly options: ViewOptions;
  private readonly fields = new Map<string, HTMLElement>();
  private readonly topkList: HTMLOListElement;
  private readonly lrInput: HTMLInputElement;
  private readonly speedInput: HTMLInputElement;
  private readonly playButton: HTMLButtonElement;
  private readonly sparkline: Sparkline;
  private topkRows: { label: HTMLElement; bar: HTMLElement; value: HTMLElement }[] = [];
  private view: ViewPreset = 'iso';
  private rateSample: { step: number; time: number } | null = null;
  private stepsPerSecond = 0;

  constructor(root: HTMLElement, actions: HudActions, limits: HudLimits, options: ViewOptions) {
    this.root = root;
    this.actions = actions;
    this.options = { ...options };
    root.classList.add('hud');
    root.innerHTML = TEMPLATE;

    root.querySelectorAll<HTMLElement>('[data-field]').forEach((el) => {
      this.fields.set(el.dataset.field ?? '', el);
    });
    this.topkList = this.query<HTMLOListElement>('.topk');
    this.lrInput = this.query<HTMLInputElement>('[data-input="lr"]');
    this.speedInput = this.query<HTMLInputElement>('[data-input="speed"]');
    this.playButton = this.query<HTMLButtonElement>('[data-action="play"]');
    this.sparkline = new Sparkline(this.query<HTMLCanvasElement>('canvas.sparkline'));

    this.lrInput.min = Math.log10(limits.minLearningRate).toFixed(2);
    this.lrInput.max = Math.log10(limits.maxLearningRate).toFixed(2);
    this.speedInput.min = '0';
    this.speedInput.max = String(SPEED_STOPS.length - 1);

    root.addEventListener('click', this.onClick);
    root.addEventListener('input', this.onInput);
    window.addEventListener('keydown', this.onKey);
    this.syncButtons();
  }

  /** Render the latest state. Called for every store event. */
  render(event: TelemetryEvent, state: TelemetryState): void {
    const { status, latest } = state;
    if (event.type === 'status' || event.type === 'reset') {
      const interval = status.stepIntervalSec ?? 0;
      this.playButton.textContent = status.running ? 'HALT' : 'RUN';
      this.playButton.classList.toggle('active', status.running);
      this.set('state', status.running ? 'RUNNING' : 'HALTED');
      this.fields.get('state')?.classList.toggle('live', status.running);
      if (document.activeElement !== this.lrInput) {
        this.lrInput.value = Math.log10(status.learningRate).toFixed(2);
      }
      if (document.activeElement !== this.speedInput) {
        this.speedInput.value = String(findSpeedStopIndex(status.stepsPerTick, interval));
      }
      this.set('lrOut', status.learningRate.toFixed(3));
      this.set('speedOut', formatSpeedLabel(status.stepsPerTick, interval));
      if (!status.running) {
        this.stepsPerSecond = 0;
        this.rateSample = null;
        this.set('sps', '0');
      } else if (interval > 0) {
        const targetSps = 1 / interval;
        this.stepsPerSecond = targetSps;
        this.set('sps', targetSps < 10 ? targetSps.toFixed(2) : targetSps.toFixed(0));
      }
    }
    if (event.type === 'reset') this.rateSample = null;
    if (event.type !== 'snapshot' || !latest) return;

    this.measureRate(latest.step, status.running, status.stepIntervalSec ?? 0);
    this.set('step', latest.step.toString().padStart(6, '0'));
    this.set('loss', latest.loss.toFixed(4));
    this.set('ema', latest.smoothedLoss.toFixed(4));
    this.set('ppl', Math.exp(latest.smoothedLoss).toFixed(2));
    this.set('lr', latest.learningRate.toFixed(4));
    this.set('batch', String(latest.batchSize));
    this.set('wmag', latest.weights.map((w) => w.meanAbs.toFixed(3)).join('  '));

    const p = latest.prediction;
    this.set('context', `"${visible(p.context)}"`);
    this.set('target', `"${visible(p.target)}"`);
    this.set('targetP', p.targetProbability.toFixed(3));
    this.renderTopK(p.topK, p.target);
    this.set('sample', latest.sample);
    this.sparkline.draw(state.lossHistory);
  }

  dispose(): void {
    this.root.removeEventListener('click', this.onClick);
    this.root.removeEventListener('input', this.onInput);
    window.removeEventListener('keydown', this.onKey);
    this.root.replaceChildren();
    this.root.classList.remove('hud');
  }

  private renderTopK(topK: readonly TokenProbability[], target: string): void {
    if (this.topkRows.length !== topK.length) {
      this.topkList.replaceChildren();
      this.topkRows = topK.map(() => {
        const li = document.createElement('li');
        const label = document.createElement('code');
        const track = document.createElement('span');
        track.className = 'track';
        const bar = document.createElement('span');
        bar.className = 'bar';
        track.appendChild(bar);
        const value = document.createElement('span');
        value.className = 'value';
        li.append(label, track, value);
        this.topkList.appendChild(li);
        return { label, bar, value };
      });
    }
    topK.forEach((t, i) => {
      const row = this.topkRows[i];
      row.label.textContent = visible(t.token);
      row.bar.style.width = `${(t.probability * 100).toFixed(1)}%`;
      row.value.textContent = t.probability.toFixed(3);
      row.label.parentElement?.classList.toggle('is-target', t.token === target);
    });
  }

  private measureRate(step: number, running: boolean, stepIntervalSec: number): void {
    const now = performance.now();
    if (!running) return;
    if (stepIntervalSec > 0) {
      const targetSps = 1 / stepIntervalSec;
      this.stepsPerSecond = targetSps;
      this.set('sps', targetSps < 10 ? targetSps.toFixed(2) : targetSps.toFixed(0));
      this.rateSample = { step, time: now };
      return;
    }
    if (this.rateSample && now > this.rateSample.time) {
      const inst = ((step - this.rateSample.step) * 1000) / (now - this.rateSample.time);
      this.stepsPerSecond += (inst - this.stepsPerSecond) * 0.1;
      this.set('sps', this.stepsPerSecond < 10 ? this.stepsPerSecond.toFixed(2) : this.stepsPerSecond.toFixed(0));
    }
    this.rateSample = { step, time: now };
  }

  private syncButtons(): void {
    this.root.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((b) => {
      b.classList.toggle('active', b.dataset.view === this.view);
    });
    this.root.querySelectorAll<HTMLButtonElement>('[data-toggle]').forEach((b) => {
      const key = b.dataset.toggle as BooleanViewOption;
      b.classList.toggle('active', this.options[key]);
    });
  }

  private selectView(view: ViewPreset): void {
    this.view = view;
    this.actions.setView(view);
    this.syncButtons();
  }

  private toggleOption(key: BooleanViewOption): void {
    this.options[key] = !this.options[key];
    this.actions.setOption(key, this.options[key]);
    this.syncButtons();
  }

  private set(field: string, text: string): void {
    const el = this.fields.get(field);
    if (el && el.textContent !== text) el.textContent = text;
  }

  private query<T extends Element>(selector: string): T {
    const el = this.root.querySelector<T>(selector);
    if (!el) throw new Error(`HUD element not found: ${selector}`);
    return el;
  }

  private readonly onClick = (e: MouseEvent): void => {
    const button = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!button) return;
    // Drop focus so SPACE keeps controlling playback rather than re-clicking.
    button.blur();
    const { action, view, toggle } = button.dataset;
    if (action === 'play') this.actions.togglePlay();
    else if (action === 'step') this.actions.step();
    else if (action === 'reset') this.actions.reset();
    else if (view && (VIEWS as readonly string[]).includes(view)) this.selectView(view as ViewPreset);
    else if (toggle && (TOGGLES as readonly string[]).includes(toggle)) this.toggleOption(toggle as BooleanViewOption);
  };

  private readonly onInput = (e: Event): void => {
    if (e.target === this.lrInput) this.actions.setLearningRate(10 ** Number(this.lrInput.value));
    else if (e.target === this.speedInput) {
      const stop = speedStopAt(Number(this.speedInput.value));
      this.actions.setSpeed(stop.stepsPerTick, stop.stepIntervalSec);
    }
  };

  private readonly onKey = (e: KeyboardEvent): void => {
    if (
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLSelectElement ||
      e.target instanceof HTMLTextAreaElement ||
      e.ctrlKey ||
      e.metaKey ||
      e.altKey
    ) {
      return;
    }
    const key = e.key.toLowerCase();
    if (key === ' ') {
      e.preventDefault();
      this.actions.togglePlay();
    } else if (key === '.' || key === 's') {
      this.actions.step();
    } else if (key === 'r') {
      this.actions.reset();
    } else if (/^[1-5]$/.test(key)) {
      this.selectView(VIEWS[Number(key) - 1]);
    } else if (Object.hasOwn(TOGGLE_KEYS, key)) {
      this.toggleOption(TOGGLE_KEYS[key]);
    }
  };
}

/** Make whitespace visible in token readouts. */
function visible(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '⏎');
}
