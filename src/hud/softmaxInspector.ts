import type { TelemetryState } from '../telemetry/types';

export interface SoftmaxInspectorActions {
  onSelectToken(tokenIndex: number | null): void;
  onSelectHiddenUnit?(unit: number): void;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
const DIST_LEFT = 8;
const DIST_RIGHT = 252;
const DIST_TOP = 10;
const DIST_BOTTOM = 54;

const TEMPLATE = /* html */ `
  <div class="embed-header">
    <h2 data-field="title">SOFTMAX<span class="sep">//</span>TOKEN</h2>
    <button type="button" class="embed-close" data-action="close" aria-label="Close">×</button>
  </div>
  <div class="probe embed-meta">
    <span>TOKEN</span><code data-field="token"></code>
    <span>RANK</span><code data-field="rank"></code>
    <span>ROLE</span><code data-field="role"></code>
    <span>P</span><code data-field="prob"></code>
  </div>
  <div class="math-steps">
    <div class="math-step">
      <div class="math-step-head">
        <span>1. LOGIT z = h·W2 + b2</span>
        <code data-field="logit"></code>
      </div>
      <div class="math-step-sub">
        <span class="step-track"><span class="step-fill is-cyan" data-bar="logit"></span></span>
        <span data-field="logitDelta"></span>
      </div>
    </div>
    <div class="math-step">
      <div class="math-step-head">
        <span>2. EXP e^(z−max) / Z</span>
        <code data-field="expRatio"></code>
      </div>
      <div class="math-step-sub">
        <span class="step-track"><span class="step-fill is-amber" data-bar="prob"></span></span>
        <span data-field="probPct"></span>
      </div>
    </div>
    <div class="math-step">
      <div class="math-step-head">
        <span>3. GRAD ∂L/∂z = p−y</span>
        <code data-field="grad"></code>
      </div>
      <div class="math-step-sub">
        <span data-field="gradDir"></span>
        <span data-field="surprisal"></span>
      </div>
    </div>
  </div>
  <h3>PROBABILITY MASS (ALL TOKENS)</h3>
  <svg class="math-plot softmax-dist" viewBox="0 0 260 62" aria-label="Softmax distribution">
    <line class="plot-axis" x1="${DIST_LEFT}" y1="${DIST_BOTTOM}" x2="${DIST_RIGHT}" y2="${DIST_BOTTOM}" />
    <g data-svg="bars"></g>
    <polygon class="dist-caret" data-svg="caret" />
  </svg>
  <h3>TOP h·W2 DRIVERS</h3>
  <ol class="math-bars" data-list="drivers"></ol>
  <div class="embed-nav">
    <button type="button" data-step="-1">◀ PREV</button>
    <button type="button" data-step="1">NEXT ▶</button>
  </div>
`;

interface DriverRowRefs {
  readonly rowEl: HTMLElement;
  readonly buttonEl: HTMLButtonElement | null;
  readonly labelEl: HTMLElement;
  readonly barEl: HTMLElement;
  readonly valueEl: HTMLElement;
}

/**
 * Floating retro-CAD inspector explaining the `SOFTMAX` output stage for a
 * selected vocabulary token: raw logit `z`, shifted exponential `e^(z-max)/Z`,
 * cross-entropy gradient `p - y`, full-vocab probability distribution, and
 * top `TANH` hidden-unit drivers.
 */
export class SoftmaxInspector {
  private readonly root: HTMLElement;
  private readonly actions: SoftmaxInspectorActions;
  private readonly fields = new Map<string, HTMLElement>();
  private readonly bars = new Map<string, HTMLElement>();
  private readonly barsGroup: SVGGElement;
  private readonly caret: SVGPolygonElement;
  private readonly driversList: HTMLOListElement;
  private distBars: SVGRectElement[] = [];
  private driverRows: DriverRowRefs[] = [];
  private selectedToken: number | null = null;
  private latestState: TelemetryState | null = null;

  constructor(root: HTMLElement, actions: SoftmaxInspectorActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'fixture-inspector', 'softmax-inspector');
    root.hidden = true;
    root.innerHTML = TEMPLATE;

    root.querySelectorAll<HTMLElement>('[data-field]').forEach((el) => {
      this.fields.set(el.dataset.field ?? '', el);
    });
    root.querySelectorAll<HTMLElement>('[data-bar]').forEach((el) => {
      this.bars.set(el.dataset.bar ?? '', el);
    });
    this.barsGroup = this.query<SVGGElement>('[data-svg="bars"]');
    this.caret = this.query<SVGPolygonElement>('[data-svg="caret"]');
    this.driversList = this.query<HTMLOListElement>('[data-list="drivers"]');

    root.addEventListener('click', this.onClick);
    window.addEventListener('keydown', this.onKey);
  }

  setSelectedToken(tokenIndex: number | null): void {
    this.selectedToken = tokenIndex;
    this.sync();
  }

  render(state: TelemetryState): void {
    this.latestState = state;
    this.sync();
  }

  dispose(): void {
    this.root.removeEventListener('click', this.onClick);
    window.removeEventListener('keydown', this.onKey);
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'fixture-inspector', 'softmax-inspector');
    this.root.hidden = false;
  }

  private sync(): void {
    const state = this.latestState;
    const token = this.selectedToken;
    const outputLayer = state?.topology?.layers.find((l) => l.kind === 'output');
    const probs = state?.latest?.layers.find((l) => l.id === outputLayer?.id)?.activations;

    if (
      token === null ||
      !state?.topology ||
      !state?.latest ||
      !outputLayer ||
      !probs ||
      token < 0 ||
      token >= outputLayer.size
    ) {
      this.root.hidden = true;
      return;
    }

    this.root.hidden = false;
    const V = outputLayer.size;
    const vocab = state.topology.vocab;
    const tokLabel = vocab[token] ?? '?';
    const prob = probs[token] ?? 0;

    let rank = 1;
    let maxProb = 1e-6;
    for (let k = 0; k < V; k++) {
      if (probs[k] > prob) rank++;
      if (probs[k] > maxProb) maxProb = probs[k];
    }

    const math = state.latest.layerMath;
    const logits = math?.logits;
    let zMin = Infinity;
    let zMax = -Infinity;
    let z = 0;
    if (logits && logits.length === V) {
      for (let k = 0; k < V; k++) {
        if (logits[k] < zMin) zMin = logits[k];
        if (logits[k] > zMax) zMax = logits[k];
      }
      z = logits[token];
    } else {
      for (let k = 0; k < V; k++) {
        const lz = Math.log(Math.max(probs[k], 1e-12));
        if (lz < zMin) zMin = lz;
        if (lz > zMax) zMax = lz;
      }
      z = Math.log(Math.max(prob, 1e-12));
    }
    const logitMax = math?.logitMax ?? zMax;
    const deltaMax = z - logitMax;
    const expVal = Math.exp(deltaMax);
    const expSum = math?.expSum ?? (prob > 0 ? expVal / prob : 1);

    const targetIndex = math?.targetIndex ?? vocab.indexOf(state.latest.prediction.target);
    const isTarget = token === targetIndex;
    const grad = isTarget ? prob - 1 : prob;
    const surprisal = -Math.log(Math.max(prob, 1e-12));

    this.set('token', `"${visible(tokLabel)}"`);
    this.set('rank', `#${rank} / ${V}`);
    this.set('role', isTarget ? 'TARGET' : 'OTHER');
    this.fields.get('role')?.classList.toggle('is-active', isTarget);
    this.set('prob', `${(prob * 100).toFixed(1)}%`);

    this.set('logit', formatSigned(z));
    this.set('logitDelta', `Δmax ${formatSigned(deltaMax)}`);
    const zSpan = Math.max(1e-6, zMax - zMin);
    const logitFill = this.bars.get('logit');
    if (logitFill) {
      logitFill.style.width = `${(((z - zMin) / zSpan) * 100).toFixed(1)}%`;
    }

    this.set('expRatio', `${expVal.toFixed(3)} / ${expSum.toFixed(2)}`);
    this.set('probPct', `${(prob * 100).toFixed(1)}% mass`);
    const probFill = this.bars.get('prob');
    if (probFill) {
      probFill.style.width = `${Math.min(100, prob * 100).toFixed(1)}%`;
    }

    this.set('grad', formatSigned(grad));
    const gradEl = this.fields.get('grad');
    gradEl?.classList.toggle('is-pos', isTarget);
    gradEl?.classList.toggle('is-neg', !isTarget);
    this.set('gradDir', isTarget ? 'PUSH ▲ (TARGET)' : 'SUPPRESS ▼');
    this.set('surprisal', `${isTarget ? 'LOSS' : '−ln p'} ${surprisal.toFixed(2)} nats`);

    this.syncDistribution(probs, vocab, token, targetIndex, maxProb);

    const hiddenLayer = state.topology.layers.find((l) => l.kind === 'hidden');
    const hiddenAct = hiddenLayer
      ? state.latest.layers.find((l) => l.id === hiddenLayer.id)?.activations
      : undefined;
    const w2 = state.latest.weights.find((w) => w.id === 'W2')?.values;
    const b2 = math?.outputBias[token] ?? 0;

    const H = hiddenAct?.length ?? 0;
    const drivers: { label: string; value: number; unit: number | null; title: string }[] = [];
    if (hiddenAct && w2 && w2.length >= H * V) {
      for (let j = 0; j < H; j++) {
        drivers.push({
          label: `h${String(j).padStart(2, '0')}`,
          value: hiddenAct[j] * w2[j * V + token],
          unit: j,
          title: `Click to inspect h${String(j).padStart(2, '0')} (${hiddenAct[j].toFixed(3)} × ${w2[j * V + token].toFixed(3)})`,
        });
      }
      drivers.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    }
    const items = drivers.slice(0, 5);
    items.push({
      label: 'bias b2',
      value: b2,
      unit: null,
      title: `Learned output bias b2[${token}]`,
    });
    this.renderDrivers(items);
  }

  private syncDistribution(
    probs: Float32Array,
    vocab: readonly string[],
    selectedToken: number,
    targetIndex: number,
    maxProb: number,
  ): void {
    const V = probs.length;
    if (this.distBars.length !== V) {
      this.barsGroup.replaceChildren();
      this.distBars = Array.from({ length: V }, (_, k) => {
        const rect = document.createElementNS(SVG_NS, 'rect');
        rect.dataset.tokenIdx = String(k);
        rect.classList.add('dist-bar');
        const title = document.createElementNS(SVG_NS, 'title');
        rect.appendChild(title);
        this.barsGroup.appendChild(rect);
        return rect;
      });
    }

    const totalW = DIST_RIGHT - DIST_LEFT;
    const step = totalW / Math.max(1, V);
    const barW = Math.max(2, step - 1.4);
    const scaleMax = Math.max(maxProb, 0.05);
    const plotH = DIST_BOTTOM - DIST_TOP;

    for (let k = 0; k < V; k++) {
      const rect = this.distBars[k];
      const p = probs[k] ?? 0;
      const h = Math.max(1.5, (p / scaleMax) * plotH);
      const x = DIST_LEFT + k * step + (step - barW) * 0.5;
      const y = DIST_BOTTOM - h;
      rect.setAttribute('x', x.toFixed(1));
      rect.setAttribute('y', y.toFixed(1));
      rect.setAttribute('width', barW.toFixed(1));
      rect.setAttribute('height', h.toFixed(1));
      rect.classList.toggle('is-selected', k === selectedToken);
      rect.classList.toggle('is-target', k === targetIndex);
      const title = rect.querySelector('title');
      if (title) {
        title.textContent = `"${visible(vocab[k] ?? '?')}" ${(p * 100).toFixed(1)}%`;
      }
    }

    const cx = DIST_LEFT + selectedToken * step + step * 0.5;
    this.caret.setAttribute(
      'points',
      `${(cx - 3).toFixed(1)},2 ${(cx + 3).toFixed(1)},2 ${cx.toFixed(1)},7`,
    );
  }

  private renderDrivers(
    items: readonly { label: string; value: number; unit: number | null; title: string }[],
  ): void {
    if (this.driverRows.length !== items.length) {
      this.driversList.replaceChildren();
      this.driverRows = items.map((item) => {
        const li = document.createElement('li');
        let buttonEl: HTMLButtonElement | null = null;
        let host: HTMLElement = li;
        if (item.unit !== null) {
          buttonEl = document.createElement('button');
          buttonEl.type = 'button';
          buttonEl.className = 'math-row-btn';
          li.appendChild(buttonEl);
          host = buttonEl;
        }
        const labelEl = document.createElement('code');
        const track = document.createElement('span');
        track.className = 'track';
        const tick = document.createElement('span');
        tick.className = 'center-tick';
        const barEl = document.createElement('span');
        barEl.className = 'bar';
        track.append(tick, barEl);
        const valueEl = document.createElement('span');
        valueEl.className = 'value';
        host.append(labelEl, track, valueEl);
        this.driversList.appendChild(li);
        return { rowEl: li, buttonEl, labelEl, barEl, valueEl };
      });
    }

    let maxAbs = 1e-4;
    for (const item of items) {
      maxAbs = Math.max(maxAbs, Math.abs(item.value));
    }

    items.forEach((item, i) => {
      const refs = this.driverRows[i];
      refs.labelEl.textContent = item.label;
      refs.rowEl.title = item.title;
      if (refs.buttonEl) {
        if (item.unit !== null) {
          refs.buttonEl.dataset.hiddenUnit = String(item.unit);
          refs.buttonEl.disabled = false;
        } else {
          delete refs.buttonEl.dataset.hiddenUnit;
          refs.buttonEl.disabled = true;
        }
      }
      const pct = Math.min(50, (Math.abs(item.value) / maxAbs) * 50);
      refs.barEl.style.width = `${pct.toFixed(1)}%`;
      refs.barEl.classList.toggle('is-pos', item.value >= 0);
      refs.barEl.classList.toggle('is-neg', item.value < 0);
      refs.valueEl.textContent = formatSigned(item.value);
      refs.valueEl.classList.toggle('is-pos', item.value >= 0);
      refs.valueEl.classList.toggle('is-neg', item.value < 0);
    });
  }

  private set(field: string, text: string): void {
    const el = this.fields.get(field);
    if (el && el.textContent !== text) el.textContent = text;
  }

  private query<T extends Element>(selector: string): T {
    const el = this.root.querySelector<T>(selector);
    if (!el) throw new Error(`SoftmaxInspector element missing: ${selector}`);
    return el;
  }

  private readonly onClick = (e: MouseEvent): void => {
    const target = e.target as Element | null;
    const barRect = target?.closest<SVGRectElement>('[data-token-idx]');
    if (barRect) {
      const idx = Number(barRect.dataset.tokenIdx);
      if (Number.isInteger(idx) && idx >= 0) {
        this.actions.onSelectToken(idx);
      }
      return;
    }

    const button = target?.closest<HTMLButtonElement>('button');
    if (!button) return;
    button.blur();
    if (button.dataset.action === 'close') {
      this.actions.onSelectToken(null);
      return;
    }
    if (button.dataset.hiddenUnit !== undefined) {
      const unit = Number(button.dataset.hiddenUnit);
      if (Number.isInteger(unit) && unit >= 0) {
        this.actions.onSelectHiddenUnit?.(unit);
      }
      return;
    }
    if (button.dataset.step) {
      const V = this.latestState?.topology?.layers.find((l) => l.kind === 'output')?.size ?? 0;
      if (V <= 0 || this.selectedToken === null) return;
      const step = Number(button.dataset.step);
      const next = (((this.selectedToken + step) % V) + V) % V;
      this.actions.onSelectToken(next);
    }
  };

  private readonly onKey = (e: KeyboardEvent): void => {
    if (e.key === 'Escape' && !this.root.hidden) {
      this.actions.onSelectToken(null);
    }
  };
}

function formatSigned(v: number): string {
  return `${v >= 0 ? '+' : ''}${v.toFixed(3)}`;
}

function visible(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '⏎');
}
