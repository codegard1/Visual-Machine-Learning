import type { TelemetryState } from '../telemetry/types';

export interface TanhInspectorActions {
  onSelectUnit(unit: number | null): void;
  onSelectEmbeddingRow?(row: number): void;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
const PLOT_LEFT = 16;
const PLOT_RIGHT = 244;
const PLOT_TOP = 8;
const PLOT_BOTTOM = 80;
const X_MIN = -4;
const X_MAX = 4;
const Y_MIN = -1.15;
const Y_MAX = 1.15;

function toSvgX(x: number): number {
  const clamped = Math.max(X_MIN, Math.min(X_MAX, x));
  return PLOT_LEFT + ((clamped - X_MIN) / (X_MAX - X_MIN)) * (PLOT_RIGHT - PLOT_LEFT);
}

function toSvgY(y: number): number {
  const clamped = Math.max(Y_MIN, Math.min(Y_MAX, y));
  return PLOT_BOTTOM - ((clamped - Y_MIN) / (Y_MAX - Y_MIN)) * (PLOT_BOTTOM - PLOT_TOP);
}

const TANH_CURVE_POINTS = Array.from({ length: 65 }, (_, i) => {
  const x = X_MIN + ((X_MAX - X_MIN) * i) / 64;
  return `${toSvgX(x).toFixed(1)},${toSvgY(Math.tanh(x)).toFixed(1)}`;
}).join(' ');

const TEMPLATE = /* html */ `
  <div class="embed-header">
    <h2 data-field="title">TANH<span class="sep">//</span>UNIT</h2>
    <button type="button" class="embed-close" data-action="close" aria-label="Close">×</button>
  </div>
  <div class="probe embed-meta">
    <span>UNIT</span><code data-field="unit"></code>
    <span>z</span><code data-field="preAct"></code>
    <span>tanh(z)</span><code data-field="act"></code>
    <span>1−h²</span><code data-field="deriv"></code>
  </div>
  <svg class="math-plot tanh-curve" viewBox="0 0 260 88" aria-label="tanh activation curve">
    <line class="plot-asymptote" x1="${PLOT_LEFT}" y1="${toSvgY(1).toFixed(1)}" x2="${PLOT_RIGHT}" y2="${toSvgY(1).toFixed(1)}" />
    <line class="plot-asymptote" x1="${PLOT_LEFT}" y1="${toSvgY(-1).toFixed(1)}" x2="${PLOT_RIGHT}" y2="${PLOT_BOTTOM - ((0.15) / 2.3) * (PLOT_BOTTOM - PLOT_TOP)}" />
    <line class="plot-axis" x1="${PLOT_LEFT}" y1="${toSvgY(0).toFixed(1)}" x2="${PLOT_RIGHT}" y2="${toSvgY(0).toFixed(1)}" />
    <line class="plot-axis" x1="${toSvgX(0).toFixed(1)}" y1="${PLOT_TOP}" x2="${toSvgX(0).toFixed(1)}" y2="${PLOT_BOTTOM}" />
    <polyline class="plot-curve" points="${TANH_CURVE_POINTS}" />
    <line class="plot-guide" data-svg="vguide" />
    <line class="plot-guide" data-svg="hguide" />
    <line class="plot-tangent" data-svg="tangent" />
    <circle class="plot-dot" data-svg="dot" r="3.6" />
    <text class="plot-label" x="${PLOT_LEFT + 2}" y="${toSvgY(1) - 1}">+1</text>
    <text class="plot-label" x="${PLOT_LEFT + 2}" y="${toSvgY(-1) + 7}">−1</text>
    <text class="plot-regime" data-svg="regime" x="${PLOT_RIGHT - 2}" y="${PLOT_TOP + 8}" text-anchor="end"></text>
  </svg>
  <div class="math-eq" data-field="equation"></div>
  <h3>CONTEXT SLOTS + BIAS</h3>
  <ol class="math-bars" data-list="slots"></ol>
  <h3>TOP x·W1 DRIVERS</h3>
  <ol class="math-bars" data-list="drivers"></ol>
  <div class="embed-nav">
    <button type="button" data-step="-1">◀ PREV</button>
    <button type="button" data-step="1">NEXT ▶</button>
  </div>
`;

interface BarRowRefs {
  readonly rowEl: HTMLElement;
  readonly buttonEl: HTMLButtonElement | null;
  readonly labelEl: HTMLElement;
  readonly barEl: HTMLElement;
  readonly valueEl: HTMLElement;
}

/**
 * Floating retro-CAD inspector explaining what happens inside a single `TANH`
 * hidden unit: `z = Σ(x·W1) + b1`, `h = tanh(z)`, local derivative `1 - h²`,
 * context slot contributions, and top input dimension drivers.
 */
export class TanhInspector {
  private readonly root: HTMLElement;
  private readonly actions: TanhInspectorActions;
  private readonly fields = new Map<string, HTMLElement>();
  private readonly slotsList: HTMLOListElement;
  private readonly driversList: HTMLOListElement;
  private readonly vguide: SVGLineElement;
  private readonly hguide: SVGLineElement;
  private readonly tangentLine: SVGLineElement;
  private readonly dot: SVGCircleElement;
  private readonly regimeText: SVGTextElement;
  private slotRows: BarRowRefs[] = [];
  private driverRows: BarRowRefs[] = [];
  private selectedUnit: number | null = null;
  private latestState: TelemetryState | null = null;

  constructor(root: HTMLElement, actions: TanhInspectorActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'fixture-inspector', 'tanh-inspector');
    root.hidden = true;
    root.innerHTML = TEMPLATE;

    // Fix -1 asymptote y coordinate cleanly via DOM attribute (avoid expression drift in template).
    const asymptotes = root.querySelectorAll<SVGLineElement>('.plot-asymptote');
    if (asymptotes[1]) {
      const yNeg1 = toSvgY(-1).toFixed(1);
      asymptotes[1].setAttribute('y1', yNeg1);
      asymptotes[1].setAttribute('y2', yNeg1);
    }

    root.querySelectorAll<HTMLElement>('[data-field]').forEach((el) => {
      this.fields.set(el.dataset.field ?? '', el);
    });
    this.slotsList = this.query<HTMLOListElement>('[data-list="slots"]');
    this.driversList = this.query<HTMLOListElement>('[data-list="drivers"]');
    this.vguide = this.query<SVGLineElement>('[data-svg="vguide"]');
    this.hguide = this.query<SVGLineElement>('[data-svg="hguide"]');
    this.tangentLine = this.query<SVGLineElement>('[data-svg="tangent"]');
    this.dot = this.query<SVGCircleElement>('[data-svg="dot"]');
    this.regimeText = this.query<SVGTextElement>('[data-svg="regime"]');

    root.addEventListener('click', this.onClick);
    window.addEventListener('keydown', this.onKey);
  }

  setSelectedUnit(unit: number | null): void {
    this.selectedUnit = unit;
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
    this.root.classList.remove('panel', 'fixture-inspector', 'tanh-inspector');
    this.root.hidden = false;
  }

  private sync(): void {
    const state = this.latestState;
    const unit = this.selectedUnit;
    const hiddenLayer = state?.topology?.layers.find((l) => l.kind === 'hidden');
    const hiddenAct = state?.latest?.layers.find((l) => l.id === hiddenLayer?.id)?.activations;

    if (
      unit === null ||
      !state?.topology ||
      !state?.latest ||
      !hiddenLayer ||
      !hiddenAct ||
      unit < 0 ||
      unit >= hiddenLayer.size
    ) {
      this.root.hidden = true;
      return;
    }

    this.root.hidden = false;
    const H = hiddenLayer.size;
    const h = hiddenAct[unit] ?? 0;
    const clampedH = Math.max(-0.9999, Math.min(0.9999, h));
    const z = state.latest.layerMath?.hiddenPreAct[unit] ?? Math.atanh(clampedH);
    const b1 = state.latest.layerMath?.hiddenBias[unit] ?? 0;
    const deriv = Math.max(0, 1 - h * h);

    const w1 = state.latest.weights.find((w) => w.id === 'W1')?.values;
    const embedLayer = state.topology.layers.find((l) => l.kind === 'input');
    const embedAct = embedLayer
      ? state.latest.layers.find((l) => l.id === embedLayer.id)?.activations
      : undefined;

    const N = state.topology.embedding?.contextSize ?? embedLayer?.rows ?? 0;
    const E = state.topology.embedding?.embedDim ?? embedLayer?.cols ?? 0;
    const D = embedAct?.length ?? 0;

    let dotSum = z - b1;
    const slotItems: { label: string; value: number; embedRow: number | null; title: string }[] = [];
    const driverItems: { label: string; value: number; title: string }[] = [];

    if (w1 && embedAct && w1.length >= D * H) {
      dotSum = 0;
      for (let i = 0; i < D; i++) {
        const contrib = embedAct[i] * w1[i * H + unit];
        dotSum += contrib;
        const n = E > 0 ? Math.floor(i / E) : 0;
        const d = E > 0 ? i - n * E : i;
        const slotName = N > 0 ? `t-${N - n}` : `x${n}`;
        driverItems.push({
          label: `${slotName}:d${d}`,
          value: contrib,
          title: `x=${embedAct[i].toFixed(3)} × W1=${w1[i * H + unit].toFixed(3)}`,
        });
      }

      if (N > 0 && E > 0) {
        const ctxIndices = state.latest.embedding?.contextIndices;
        for (let n = 0; n < N; n++) {
          let sum = 0;
          for (let d = 0; d < E; d++) {
            const idx = n * E + d;
            sum += embedAct[idx] * w1[idx * H + unit];
          }
          const tokIdx = ctxIndices?.[n] ?? null;
          const tok = tokIdx !== null ? state.topology.vocab[tokIdx] ?? '?' : '?';
          slotItems.push({
            label: `t-${N - n} "${visible(tok)}"`,
            value: sum,
            embedRow: tokIdx,
            title: `Click to inspect "${visible(tok)}" in TABLE C`,
          });
        }
      }
    }

    slotItems.push({
      label: 'bias b1',
      value: b1,
      embedRow: null,
      title: `Learned bias b1[${unit}]`,
    });

    driverItems.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    const topDrivers = driverItems.slice(0, 5);

    this.set('unit', `h${String(unit).padStart(2, '0')} · ${unit + 1}/${H}`);
    this.set('preAct', formatSigned(z));
    this.set('act', formatSigned(h));
    this.fields.get('act')?.classList.toggle('is-pos', h >= 0);
    this.fields.get('act')?.classList.toggle('is-neg', h < 0);
    this.set('deriv', deriv.toFixed(3));
    this.fields.get('deriv')?.classList.toggle('is-sat', deriv < 0.15);

    this.set(
      'equation',
      `z = ${formatSigned(dotSum)} ${b1 >= 0 ? '+' : '−'} ${Math.abs(b1).toFixed(3)} → tanh = ${formatSigned(h)}`,
    );

    this.syncPlot(z, h, deriv);
    this.renderBarList(this.slotsList, this.slotRows, slotItems, 'slot');
    this.renderBarList(this.driversList, this.driverRows, topDrivers, 'driver');
  }

  private syncPlot(z: number, h: number, deriv: number): void {
    const cx = toSvgX(z);
    const cy = toSvgY(h);
    const zx = toSvgX(0);
    const zy = toSvgY(0);

    this.vguide.setAttribute('x1', cx.toFixed(1));
    this.vguide.setAttribute('x2', cx.toFixed(1));
    this.vguide.setAttribute('y1', zy.toFixed(1));
    this.vguide.setAttribute('y2', cy.toFixed(1));

    this.hguide.setAttribute('x1', zx.toFixed(1));
    this.hguide.setAttribute('x2', cx.toFixed(1));
    this.hguide.setAttribute('y1', cy.toFixed(1));
    this.hguide.setAttribute('y2', cy.toFixed(1));

    const clampedZ = Math.max(X_MIN, Math.min(X_MAX, z));
    const dz = 0.85;
    const z1 = Math.max(X_MIN, clampedZ - dz);
    const z2 = Math.min(X_MAX, clampedZ + dz);
    const y1 = Math.max(Y_MIN, Math.min(Y_MAX, h + deriv * (z1 - clampedZ)));
    const y2 = Math.max(Y_MIN, Math.min(Y_MAX, h + deriv * (z2 - clampedZ)));
    this.tangentLine.setAttribute('x1', toSvgX(z1).toFixed(1));
    this.tangentLine.setAttribute('y1', toSvgY(y1).toFixed(1));
    this.tangentLine.setAttribute('x2', toSvgX(z2).toFixed(1));
    this.tangentLine.setAttribute('y2', toSvgY(y2).toFixed(1));

    this.dot.setAttribute('cx', cx.toFixed(1));
    this.dot.setAttribute('cy', cy.toFixed(1));
    this.dot.classList.toggle('is-pos', h >= 0);
    this.dot.classList.toggle('is-neg', h < 0);

    const regime = Math.abs(h) >= 0.92 ? 'SATURATED' : Math.abs(h) <= 0.15 ? 'LINEAR' : 'ACTIVE';
    this.regimeText.textContent = `${regime} · SLOPE ${deriv.toFixed(2)}`;
    this.regimeText.classList.toggle('is-sat', regime === 'SATURATED');
  }

  private renderBarList(
    container: HTMLOListElement,
    cache: BarRowRefs[],
    items: readonly { label: string; value: number; embedRow?: number | null; title: string }[],
    kind: 'slot' | 'driver',
  ): void {
    const clickable = kind === 'slot';
    if (cache.length !== items.length) {
      container.replaceChildren();
      cache.length = 0;
      for (let i = 0; i < items.length; i++) {
        const li = document.createElement('li');
        let buttonEl: HTMLButtonElement | null = null;
        let host: HTMLElement = li;
        if (clickable) {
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
        container.appendChild(li);
        cache.push({ rowEl: li, buttonEl, labelEl, barEl, valueEl });
      }
    }

    let maxAbs = 1e-4;
    for (const item of items) {
      maxAbs = Math.max(maxAbs, Math.abs(item.value));
    }

    items.forEach((item, i) => {
      const refs = cache[i];
      refs.labelEl.textContent = item.label;
      refs.rowEl.title = item.title;
      if (refs.buttonEl) {
        if (item.embedRow !== null && item.embedRow !== undefined) {
          refs.buttonEl.dataset.embedRow = String(item.embedRow);
          refs.buttonEl.disabled = false;
        } else {
          delete refs.buttonEl.dataset.embedRow;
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
    if (!el) throw new Error(`TanhInspector element missing: ${selector}`);
    return el;
  }

  private readonly onClick = (e: MouseEvent): void => {
    const button = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!button) return;
    button.blur();
    if (button.dataset.action === 'close') {
      this.actions.onSelectUnit(null);
      return;
    }
    if (button.dataset.embedRow !== undefined) {
      const row = Number(button.dataset.embedRow);
      if (Number.isInteger(row) && row >= 0) {
        this.actions.onSelectEmbeddingRow?.(row);
      }
      return;
    }
    if (button.dataset.step) {
      const H = this.latestState?.topology?.layers.find((l) => l.kind === 'hidden')?.size ?? 0;
      if (H <= 0 || this.selectedUnit === null) return;
      const step = Number(button.dataset.step);
      const next = (((this.selectedUnit + step) % H) + H) % H;
      this.actions.onSelectUnit(next);
    }
  };

  private readonly onKey = (e: KeyboardEvent): void => {
    if (e.key === 'Escape' && !this.root.hidden) {
      this.actions.onSelectUnit(null);
    }
  };
}

void SVG_NS;

function formatSigned(v: number): string {
  return `${v >= 0 ? '+' : ''}${v.toFixed(3)}`;
}

function visible(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '⏎');
}
