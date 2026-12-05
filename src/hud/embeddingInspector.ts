import { classifyToken, computeNearestNeighbors6D } from '../model/embeddingProjection';
import type { TelemetryState } from '../telemetry/types';

export interface EmbeddingInspectorActions {
  onSelectRow(row: number | null): void;
}

const TEMPLATE = /* html */ `
  <div class="embed-header">
    <h2>TABLE C<span class="sep">//</span>VECTOR</h2>
    <button type="button" class="embed-close" data-action="close" aria-label="Close">×</button>
  </div>
  <div class="probe embed-meta">
    <span>TOKEN</span><code data-field="token"></code>
    <span>ROW</span><code data-field="row"></code>
    <span>STATE</span><code data-field="ctxState"></code>
    <span>‖v‖₂</span><code data-field="norm"></code>
  </div>
  <ol class="embed-dims"></ol>
  <div class="embed-manifold-meta">
    <div class="embed-manifold-row">
      <span>CLUSTER</span><code data-field="cluster"></code>
      <span>‖−η∇C‖₂</span><code data-field="velocity"></code>
    </div>
    <div class="embed-manifold-neighbors">
      <span>NEAREST</span>
      <span class="embed-neighbor-list" data-field="neighbors"></span>
    </div>
  </div>
  <div class="embed-nav">
    <button type="button" data-step="-1">◀ PREV</button>
    <button type="button" data-step="1">NEXT ▶</button>
  </div>
`;

interface DimRowRefs {
  readonly label: HTMLElement;
  readonly bar: HTMLElement;
  readonly value: HTMLElement;
  readonly delta: HTMLElement;
}

/**
 * Floating retro-CAD inspector panel displaying the exact signed `d0..d{E-1}`
 * embedding vector and last-step gradient nudge for a selected row of `TABLE C`.
 */
export class EmbeddingInspector {
  private readonly root: HTMLElement;
  private readonly actions: EmbeddingInspectorActions;
  private readonly fields = new Map<string, HTMLElement>();
  private readonly dimsList: HTMLOListElement;
  private readonly neighborsList: HTMLElement;
  private dimRows: DimRowRefs[] = [];
  private selectedRow: number | null = null;
  private latestState: TelemetryState | null = null;

  constructor(root: HTMLElement, actions: EmbeddingInspectorActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'embed-inspector');
    root.hidden = true;
    root.innerHTML = TEMPLATE;

    root.querySelectorAll<HTMLElement>('[data-field]').forEach((el) => {
      this.fields.set(el.dataset.field ?? '', el);
    });
    const list = root.querySelector<HTMLOListElement>('.embed-dims');
    if (!list) throw new Error('EmbeddingInspector .embed-dims missing');
    this.dimsList = list;
    const neighborsEl = this.fields.get('neighbors');
    if (!neighborsEl) throw new Error('EmbeddingInspector neighbors missing');
    this.neighborsList = neighborsEl;

    root.addEventListener('click', this.onClick);
    window.addEventListener('keydown', this.onKey);
  }

  setSelectedRow(row: number | null): void {
    this.selectedRow = row;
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
    this.root.classList.remove('panel', 'embed-inspector');
    this.root.hidden = false;
  }

  private sync(): void {
    const state = this.latestState;
    const row = this.selectedRow;
    const topoEmbed = state?.topology?.embedding;
    const snapEmbed = state?.latest?.embedding;

    if (
      row === null ||
      !state?.topology ||
      !topoEmbed ||
      !snapEmbed ||
      row < 0 ||
      row >= topoEmbed.vocabSize
    ) {
      this.root.hidden = true;
      return;
    }

    this.root.hidden = false;
    const V = topoEmbed.vocabSize;
    const E = topoEmbed.embedDim;
    const tok = state.topology.vocab[row] ?? '?';
    const inCtx = snapEmbed.contextIndices.includes(row);
    const offset = row * E;
    const maxAbs = Math.max(snapEmbed.maxAbs, 1e-6);

    let normSq = 0;
    for (let c = 0; c < E; c++) {
      const v = snapEmbed.table[offset + c] ?? 0;
      normSq += v * v;
    }

    this.set('token', `"${visible(tok)}"`);
    this.set('row', `${row + 1} / ${V}`);
    this.set('ctxState', inCtx ? 'IN CTX' : 'IDLE');
    this.fields.get('ctxState')?.classList.toggle('is-active', inCtx);
    this.set('norm', Math.sqrt(normSq).toFixed(3));

    if (this.dimRows.length !== E) {
      this.dimsList.replaceChildren();
      this.dimRows = Array.from({ length: E }, (_, c) => {
        const li = document.createElement('li');
        const label = document.createElement('code');
        label.textContent = `d${c}`;
        const track = document.createElement('span');
        track.className = 'track';
        const tick = document.createElement('span');
        tick.className = 'center-tick';
        const bar = document.createElement('span');
        bar.className = 'bar';
        track.append(tick, bar);
        const value = document.createElement('span');
        value.className = 'value';
        const delta = document.createElement('span');
        delta.className = 'delta';
        li.append(label, track, value, delta);
        this.dimsList.appendChild(li);
        return { label, bar, value, delta };
      });
    }

    for (let c = 0; c < E; c++) {
      const dim = this.dimRows[c];
      const v = snapEmbed.table[offset + c] ?? 0;
      const pct = Math.min(50, (Math.abs(v) / maxAbs) * 50);
      dim.bar.style.width = `${pct.toFixed(1)}%`;
      dim.bar.classList.toggle('is-pos', v >= 0);
      dim.bar.classList.toggle('is-neg', v < 0);

      dim.value.textContent = `${v >= 0 ? '+' : ''}${v.toFixed(3)}`;
      dim.value.classList.toggle('is-pos', v >= 0);
      dim.value.classList.toggle('is-neg', v < 0);

      if (snapEmbed.tableDelta) {
        const d = snapEmbed.tableDelta[offset + c] ?? 0;
        const significant = Math.abs(d) > 5e-4;
        dim.delta.textContent = significant ? `${d >= 0 ? '+' : ''}${d.toFixed(3)}` : '0.000';
        dim.delta.classList.toggle('is-pos', significant && d >= 0);
        dim.delta.classList.toggle('is-neg', significant && d < 0);
        dim.delta.classList.toggle('is-zero', !significant);
      } else {
        dim.delta.textContent = '—';
        dim.delta.classList.remove('is-pos', 'is-neg');
        dim.delta.classList.add('is-zero');
      }
    }

    const clusterKind = classifyToken(tok);
    const clusterLabel =
      clusterKind === 'vowels' ? 'VOWELS' : clusterKind === 'consonants' ? 'CONSONANTS' : 'DELIM';
    this.set('cluster', clusterLabel);
    const clusterEl = this.fields.get('cluster');
    clusterEl?.classList.toggle('is-vowels', clusterKind === 'vowels');
    clusterEl?.classList.toggle('is-consonants', clusterKind === 'consonants');
    clusterEl?.classList.toggle('is-delim', clusterKind === 'delim');

    if (snapEmbed.tableDelta) {
      let dSq = 0;
      for (let c = 0; c < E; c++) {
        const d = snapEmbed.tableDelta[offset + c] ?? 0;
        dSq += d * d;
      }
      this.set('velocity', Math.sqrt(dSq).toFixed(4));
    } else {
      this.set('velocity', '—');
    }

    const neighbors = computeNearestNeighbors6D(snapEmbed.table, V, E, row, 3);
    this.neighborsList.replaceChildren();
    for (const nb of neighbors) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'embed-neighbor-btn';
      btn.dataset.neighborRow = String(nb.index);
      btn.textContent = `"${visible(state.topology.vocab[nb.index] ?? '?')}"`;
      btn.title = `6D dist ${nb.distance.toFixed(3)}`;
      this.neighborsList.appendChild(btn);
    }
  }

  private set(field: string, text: string): void {
    const el = this.fields.get(field);
    if (el && el.textContent !== text) el.textContent = text;
  }

  private readonly onClick = (e: MouseEvent): void => {
    const button = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!button) return;
    button.blur();
    if (button.dataset.action === 'close') {
      this.actions.onSelectRow(null);
      return;
    }
    if (button.dataset.neighborRow !== undefined) {
      const nb = Number(button.dataset.neighborRow);
      if (Number.isInteger(nb) && nb >= 0) {
        this.actions.onSelectRow(nb);
      }
      return;
    }
    if (button.dataset.step) {
      const V = this.latestState?.topology?.embedding?.vocabSize ?? 0;
      if (V <= 0 || this.selectedRow === null) return;
      const step = Number(button.dataset.step);
      const next = (((this.selectedRow + step) % V) + V) % V;
      this.actions.onSelectRow(next);
    }
  };

  private readonly onKey = (e: KeyboardEvent): void => {
    if (e.key === 'Escape' && !this.root.hidden) {
      this.actions.onSelectRow(null);
    }
  };
}

function visible(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '⏎');
}
