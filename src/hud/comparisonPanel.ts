import type { AlgorithmWeights } from '../model/engine';
import { WEIGHT_META_PREFIX } from '../model/stageRecord';
import type { PaletteColorKey } from '../telemetry/types';
import { Sparkline } from './sparkline';

export interface ComparisonSeriesEntry {
  readonly id: string;
  readonly label: string;
  readonly colorKey: PaletteColorKey;
  readonly value: number;
  readonly extra?: string;
  readonly history: readonly number[];
  readonly enabled: boolean;
}

export interface ComparisonEndpoint {
  readonly label: string;
  readonly step: number;
  readonly loss: number;
  readonly weights: AlgorithmWeights;
}

export interface ComparisonCheckpointOption {
  readonly index: number;
  readonly step: number;
  readonly loss: number;
}

export interface ComparisonPanelState {
  readonly visible: boolean;
  readonly compareMode: boolean;
  readonly series: readonly ComparisonSeriesEntry[];
  readonly baseline: ComparisonEndpoint | null;
  readonly current: ComparisonEndpoint | null;
  readonly checkpoints: readonly ComparisonCheckpointOption[];
  readonly selectedCheckpointA: number | null;
  readonly selectedCheckpointB: number | null;
}

export interface ComparisonPanelActions {
  onToggleSeries(seriesId: string): void;
  onPinBaseline(): void;
  onClearBaseline(): void;
  onSelectCheckpointPair?(indexA: number | null, indexB: number | null): void;
}

const COLOR_HEX: Record<PaletteColorKey, string> = {
  phosphor: '#39ff9c',
  amber: '#ffb02e',
  cyan: '#3ce6ff',
  magenta: '#ff4fd8',
  frame: '#2f8f6a',
  dim: '#1b3b30',
};

interface SeriesCardRefs {
  readonly card: HTMLElement;
  readonly toggleBtn: HTMLButtonElement;
  readonly valueEl: HTMLElement;
  readonly extraEl: HTMLElement;
  readonly sparkline: Sparkline;
}

/**
 * Computes exact L2 distance across matching weight tensors between two
 * checkpoints or snapshots.
 */
export function computeWeightDistance(a: AlgorithmWeights, b: AlgorithmWeights): number {
  let sumSq = 0;
  for (const key of Object.keys(a)) {
    if (key.startsWith(WEIGHT_META_PREFIX)) continue;
    const wa = a[key];
    const wb = b[key];
    if (!wa || !wb || wa.length !== wb.length) continue;
    for (let i = 0; i < wa.length; i++) {
      const diff = wb[i] - wa[i];
      sumSq += diff * diff;
    }
  }
  return Math.sqrt(sumSq);
}

/**
 * Side-by-side comparison HUD panel supporting multi-optimizer sparklines
 * (with interactive trajectory toggles) and Step A vs Step B checkpoint diff.
 */
export class ComparisonPanel {
  private readonly root: HTMLElement;
  private readonly actions: ComparisonPanelActions;
  private readonly gridEl: HTMLElement;
  private readonly diffEl: HTMLElement;
  private readonly stepDiffEl: HTMLElement;
  private readonly lossDiffEl: HTMLElement;
  private readonly deltaDiffEl: HTMLElement;
  private readonly weightDistEl: HTMLElement;
  private readonly ckptRowEl: HTMLElement;
  private readonly selectAEl: HTMLSelectElement;
  private readonly selectBEl: HTMLSelectElement;
  private readonly clearBtn: HTMLButtonElement;
  private readonly cards = new Map<string, SeriesCardRefs>();
  private seriesSignature = '';
  private checkpointSignature = '';

  constructor(root: HTMLElement, actions: ComparisonPanelActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'compare-panel');
    root.hidden = true;

    const header = document.createElement('div');
    header.className = 'widget-header';
    const title = document.createElement('h2');
    title.textContent = 'COMPARE // SIDE-BY-SIDE';
    header.appendChild(title);

    this.gridEl = document.createElement('div');
    this.gridEl.className = 'compare-grid';

    this.diffEl = document.createElement('div');
    this.diffEl.className = 'compare-diff';

    const diffActions = document.createElement('div');
    diffActions.className = 'widget-actions';
    const pinBtn = document.createElement('button');
    pinBtn.type = 'button';
    pinBtn.dataset.compareAction = 'pin';
    pinBtn.textContent = 'PIN A';
    this.clearBtn = document.createElement('button');
    this.clearBtn.type = 'button';
    this.clearBtn.dataset.compareAction = 'clear';
    this.clearBtn.textContent = 'CLR A';
    diffActions.append(pinBtn, this.clearBtn);

    this.ckptRowEl = document.createElement('div');
    this.ckptRowEl.className = 'compare-ckpt-row';
    this.selectAEl = document.createElement('select');
    this.selectAEl.className = 'widget-select';
    this.selectAEl.dataset.compareSelect = 'a';
    this.selectBEl = document.createElement('select');
    this.selectBEl.className = 'widget-select';
    this.selectBEl.dataset.compareSelect = 'b';
    this.ckptRowEl.append(this.selectAEl, this.selectBEl);
    this.ckptRowEl.hidden = true;

    const dl = document.createElement('dl');
    dl.className = 'compare-dl';
    const addRow = (label: string): HTMLElement => {
      const dt = document.createElement('dt');
      dt.textContent = label;
      const dd = document.createElement('dd');
      dd.textContent = '--';
      dl.append(dt, dd);
      return dd;
    };
    this.stepDiffEl = addRow('STEP A→B');
    this.lossDiffEl = addRow('LOSS A→B');
    this.deltaDiffEl = addRow('ΔLOSS');
    this.weightDistEl = addRow('‖ΔW‖₂');

    this.diffEl.append(diffActions, this.ckptRowEl, dl);
    root.replaceChildren(header, this.gridEl, this.diffEl);

    root.addEventListener('click', this.onClick);
    root.addEventListener('change', this.onChange);
  }

  render(state: ComparisonPanelState): void {
    this.root.hidden = !state.visible;
    if (!state.visible) return;

    // Multi-series sparkline cards
    if (state.series.length > 1) {
      this.gridEl.hidden = false;
      const sig = state.series.map((s) => `${s.id}:${s.colorKey}`).join('|');
      if (sig !== this.seriesSignature) {
        this.seriesSignature = sig;
        this.rebuildSeriesCards(state.series);
      }
      for (const entry of state.series) {
        const ref = this.cards.get(entry.id);
        if (!ref) continue;
        ref.card.classList.toggle('is-muted', !entry.enabled);
        ref.toggleBtn.classList.toggle('active', entry.enabled);
        ref.valueEl.textContent = Number.isFinite(entry.value) ? entry.value.toFixed(3) : '--';
        ref.extraEl.textContent = entry.extra ?? '';
        ref.sparkline.draw(entry.history, COLOR_HEX[entry.colorKey]);
      }
    } else {
      this.gridEl.hidden = true;
    }

    // Checkpoint / baseline diff section
    this.diffEl.hidden = !state.compareMode && state.baseline === null;
    if (!this.diffEl.hidden) {
      this.clearBtn.disabled = state.baseline === null && state.selectedCheckpointA === null;
      const hasCkpts = state.checkpoints.length >= 2;
      this.ckptRowEl.hidden = !hasCkpts;
      if (hasCkpts) {
        const ckptSig = state.checkpoints.map((c) => `${c.index}:${c.step}`).join('|');
        if (ckptSig !== this.checkpointSignature) {
          this.checkpointSignature = ckptSig;
          this.populateCheckpointSelect(this.selectAEl, 'A', state.checkpoints);
          this.populateCheckpointSelect(this.selectBEl, 'B', state.checkpoints);
        }
        this.selectAEl.value =
          state.selectedCheckpointA !== null ? String(state.selectedCheckpointA) : '';
        this.selectBEl.value =
          state.selectedCheckpointB !== null ? String(state.selectedCheckpointB) : '';
      }

      if (state.baseline && state.current) {
        const dLoss = state.current.loss - state.baseline.loss;
        const pct =
          Math.abs(state.baseline.loss) > 1e-6
            ? (dLoss / Math.abs(state.baseline.loss)) * 100
            : 0;
        const dist = computeWeightDistance(state.baseline.weights, state.current.weights);
        this.stepDiffEl.textContent = `${state.baseline.step} → ${state.current.step}`;
        this.lossDiffEl.textContent = `${state.baseline.loss.toFixed(3)} → ${state.current.loss.toFixed(3)}`;
        this.deltaDiffEl.textContent = `${dLoss >= 0 ? '+' : ''}${dLoss.toFixed(4)} (${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%)`;
        this.deltaDiffEl.classList.toggle('is-better', dLoss <= 0);
        this.deltaDiffEl.classList.toggle('is-worse', dLoss > 0);
        this.weightDistEl.textContent = dist.toFixed(4);
      } else {
        this.stepDiffEl.textContent = state.current ? `-- → ${state.current.step}` : '--';
        this.lossDiffEl.textContent = state.current ? `-- → ${state.current.loss.toFixed(3)}` : '--';
        this.deltaDiffEl.textContent = 'PIN A TO COMPARE';
        this.deltaDiffEl.classList.remove('is-better', 'is-worse');
        this.weightDistEl.textContent = '--';
      }
    }
  }

  dispose(): void {
    this.root.removeEventListener('click', this.onClick);
    this.root.removeEventListener('change', this.onChange);
    this.cards.clear();
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'compare-panel');
    this.root.hidden = false;
  }

  private rebuildSeriesCards(series: readonly ComparisonSeriesEntry[]): void {
    this.cards.clear();
    this.gridEl.replaceChildren();
    for (const entry of series) {
      const card = document.createElement('div');
      card.className = `compare-card is-${entry.colorKey}`;

      const top = document.createElement('div');
      top.className = 'compare-card-top';
      const toggleBtn = document.createElement('button');
      toggleBtn.type = 'button';
      toggleBtn.dataset.seriesToggle = entry.id;
      toggleBtn.textContent = entry.label;
      const valueEl = document.createElement('span');
      valueEl.className = 'compare-val';
      top.append(toggleBtn, valueEl);

      const canvas = document.createElement('canvas');
      canvas.className = 'sparkline compare-sparkline';
      const extraEl = document.createElement('div');
      extraEl.className = 'compare-extra';

      card.append(top, canvas, extraEl);
      this.gridEl.appendChild(card);

      this.cards.set(entry.id, {
        card,
        toggleBtn,
        valueEl,
        extraEl,
        sparkline: new Sparkline(canvas),
      });
    }
  }

  private populateCheckpointSelect(
    select: HTMLSelectElement,
    prefix: string,
    options: readonly ComparisonCheckpointOption[],
  ): void {
    select.replaceChildren();
    const liveOpt = document.createElement('option');
    liveOpt.value = '';
    liveOpt.textContent = prefix === 'A' ? 'PIN A / LIVE' : 'LIVE';
    select.appendChild(liveOpt);
    for (const opt of options) {
      const el = document.createElement('option');
      el.value = String(opt.index);
      el.textContent = `${prefix}: STEP ${opt.step} (${opt.loss.toFixed(2)})`;
      select.appendChild(el);
    }
  }

  private readonly onClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!btn) return;
    btn.blur();
    if (btn.dataset.seriesToggle) {
      this.actions.onToggleSeries(btn.dataset.seriesToggle);
    } else if (btn.dataset.compareAction === 'pin') {
      this.actions.onPinBaseline();
    } else if (btn.dataset.compareAction === 'clear') {
      this.actions.onClearBaseline();
    }
  };

  private readonly onChange = (e: Event): void => {
    const sel = e.target;
    if (!(sel instanceof HTMLSelectElement) || !sel.dataset.compareSelect) return;
    const idxA = this.selectAEl.value === '' ? null : Number(this.selectAEl.value);
    const idxB = this.selectBEl.value === '' ? null : Number(this.selectBEl.value);
    this.actions.onSelectCheckpointPair?.(idxA, idxB);
  };
}
