import type { StageSlotId, StageSlotState } from '../model/pipelineStage';
import type { AlgorithmDescriptor } from '../telemetry/types';

export type ConfiguratorMode = 'pipeline' | 'sandbox';

export interface PipelineConfiguratorState {
  /** Resolved stage slots for the active (or last active) pipeline core. */
  readonly slots: readonly StageSlotState[];
  /** Standalone environments that do not plug into the pipeline. */
  readonly sandbox: readonly AlgorithmDescriptor[];
  readonly activeId: string;
  readonly activeIsPipeline: boolean;
  readonly description: string;
  /** Slots that cannot be swapped right now (e.g. structural slots during a saved run). */
  readonly lockedSlots?: ReadonlySet<StageSlotId>;
  /** Slots whose component currently has a 3D fixture the camera can focus on. */
  readonly focusableSlots?: ReadonlySet<StageSlotId>;
}

export interface PipelineConfiguratorActions {
  /** A different component was chosen for a slot (`model` carries an algorithm id). */
  onSwap(slotId: StageSlotId, value: string): void;
  /** The slot's label was clicked: frame its fixture in the viewport. */
  onFocus(slotId: StageSlotId): void;
  onSelectSandbox(algorithmId: string): void;
  /** Leaving sandbox mode: remount the pipeline. */
  onEnterPipeline(): void;
  /** Copy a link that reproduces the current stage. */
  onShare?(): void;
}

interface SlotRow {
  readonly row: HTMLElement;
  readonly focusBtn: HTMLButtonElement;
  readonly select: HTMLSelectElement;
  optionsSignature: string;
}

const RAIL_TITLES = {
  forward: 'FORWARD PASS  ▸',
  feedback: '◂  BACKWARD PASS',
} as const;

/**
 * Stage configurator: one selector per pipeline slot, laid out in data-flow
 * order (forward rail, then the feedback rail), plus a compact sandbox list
 * for environments that do not plug into the pipeline.
 *
 * Slots are data-driven from `StageSlotState[]`, so a core that exposes fewer
 * swappable components simply renders those positions as fixed.
 */
export class PipelineConfigurator {
  private readonly root: HTMLElement;
  private readonly actions: PipelineConfiguratorActions;
  private readonly pipelineBtn: HTMLButtonElement;
  private readonly sandboxBtn: HTMLButtonElement;
  private readonly stageEl: HTMLElement;
  private readonly sandboxEl: HTMLElement;
  private readonly sandboxGrid: HTMLElement;
  private readonly descriptionEl: HTMLElement;
  private readonly rows = new Map<StageSlotId, SlotRow>();
  private mode: ConfiguratorMode = 'pipeline';
  private slotSignature = '';
  private sandboxSignature = '';
  private lastActiveId = '';
  private activeIsPipeline = true;

  constructor(root: HTMLElement, actions: PipelineConfiguratorActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'stage-config');

    const header = document.createElement('div');
    header.className = 'widget-header';
    const title = document.createElement('h2');
    title.textContent = 'STAGE // PIPELINE';
    const tabs = document.createElement('div');
    tabs.className = 'picker-mode-tabs';
    this.pipelineBtn = makeTab('PIPELINE', 'pipeline');
    this.sandboxBtn = makeTab('SANDBOX', 'sandbox');
    tabs.append(this.pipelineBtn, this.sandboxBtn);
    header.append(title, tabs);

    this.stageEl = document.createElement('div');
    this.stageEl.className = 'stage-rails';
    this.sandboxEl = document.createElement('div');
    this.sandboxEl.className = 'stage-sandbox';
    const sandboxHeading = document.createElement('h3');
    sandboxHeading.textContent = 'STANDALONE TOYS & RL';
    this.sandboxGrid = document.createElement('div');
    this.sandboxGrid.className = 'algo-grid';
    this.sandboxEl.append(sandboxHeading, this.sandboxGrid);
    this.descriptionEl = document.createElement('div');
    this.descriptionEl.className = 'algo-desc';

    const shareBtn = document.createElement('button');
    shareBtn.type = 'button';
    shareBtn.className = 'stage-share';
    shareBtn.dataset.stageShare = 'true';
    shareBtn.textContent = 'COPY STAGE LINK';
    shareBtn.title = 'Copy a link that reopens the app with these components mounted';
    shareBtn.hidden = !actions.onShare;

    root.replaceChildren(header, this.stageEl, this.sandboxEl, this.descriptionEl, shareBtn);
    root.addEventListener('click', this.onClick);
    root.addEventListener('change', this.onChange);
    this.syncMode();
  }

  render(state: PipelineConfiguratorState): void {
    const slotSig = state.slots.map((s) => s.id).join('|');
    if (slotSig !== this.slotSignature) {
      this.slotSignature = slotSig;
      this.rebuildRows(state.slots);
    }
    const sandboxSig = state.sandbox.map((a) => `${a.id}:${a.shortName}`).join('|');
    if (sandboxSig !== this.sandboxSignature) {
      this.sandboxSignature = sandboxSig;
      this.sandboxGrid.replaceChildren(...state.sandbox.map(makeSandboxButton));
    }

    if (state.activeId !== this.lastActiveId) {
      this.lastActiveId = state.activeId;
      this.mode = state.activeIsPipeline ? 'pipeline' : 'sandbox';
    }
    this.activeIsPipeline = state.activeIsPipeline;

    for (const slot of state.slots) {
      const binding = this.rows.get(slot.id);
      if (!binding) continue;
      const optionsSig = slot.supported
        ? slot.options.map((o) => `${o.value}=${o.label}${o.locked ? '!' : ''}`).join('|')
        : '';
      if (optionsSig !== binding.optionsSignature) {
        binding.optionsSignature = optionsSig;
        binding.select.replaceChildren(
          ...(slot.supported
            ? slot.options.map((o) => makeOption(o.value, o.label, o.locked))
            : [makeOption('', 'FIXED IN THIS MODEL')]),
        );
      }
      const locked = state.lockedSlots?.has(slot.id) ?? false;
      binding.select.disabled = !slot.supported || locked || !state.activeIsPipeline;
      if (slot.supported && document.activeElement !== binding.select) {
        binding.select.value = slot.value;
      }
      binding.row.classList.toggle('is-swapped', slot.supported && slot.swapped);
      binding.row.classList.toggle('is-fixed', !slot.supported);
      binding.row.classList.toggle('is-locked', slot.supported && locked);
      const focusable = state.activeIsPipeline && (state.focusableSlots?.has(slot.id) ?? false);
      binding.focusBtn.disabled = !focusable;
      binding.focusBtn.title = !slot.supported
        ? `${slot.label}: fixed in this model`
        : locked
          ? `${slot.label}: locked for the saved run (RESET for a new run)`
          : focusable
            ? `Focus camera on ${slot.label}`
            : slot.label;
    }

    this.sandboxGrid.querySelectorAll<HTMLButtonElement>('button[data-algo-id]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.algoId === state.activeId);
    });
    this.descriptionEl.textContent = state.description;
    this.syncMode();
  }

  dispose(): void {
    this.root.removeEventListener('click', this.onClick);
    this.root.removeEventListener('change', this.onChange);
    this.rows.clear();
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'stage-config');
  }

  private rebuildRows(slots: readonly StageSlotState[]): void {
    this.rows.clear();
    this.stageEl.replaceChildren();
    for (const rail of ['forward', 'feedback'] as const) {
      const railSlots = slots.filter((s) => s.rail === rail);
      if (railSlots.length === 0) continue;
      const group = document.createElement('div');
      group.className = 'stage-rail';
      group.dataset.stageRail = rail;
      const heading = document.createElement('h3');
      heading.textContent = RAIL_TITLES[rail];
      group.appendChild(heading);
      for (const slot of railSlots) {
        const row = document.createElement('div');
        row.className = 'stage-slot';
        row.dataset.stageSlotRow = slot.id;
        const focusBtn = document.createElement('button');
        focusBtn.type = 'button';
        focusBtn.className = 'stage-slot-label';
        focusBtn.dataset.stageFocus = slot.id;
        focusBtn.textContent = slot.label;
        const select = document.createElement('select');
        select.className = 'widget-select';
        select.dataset.stageSlot = slot.id;
        select.setAttribute('aria-label', slot.label);
        row.append(focusBtn, select);
        group.appendChild(row);
        this.rows.set(slot.id, { row, focusBtn, select, optionsSignature: '\u0000' });
      }
      this.stageEl.appendChild(group);
    }
  }

  private syncMode(): void {
    this.pipelineBtn.classList.toggle('active', this.mode === 'pipeline');
    this.sandboxBtn.classList.toggle('active', this.mode === 'sandbox');
    this.stageEl.hidden = this.mode !== 'pipeline';
    this.sandboxEl.hidden = this.mode !== 'sandbox';
  }

  private readonly onClick = (e: MouseEvent): void => {
    const target = e.target as Element | null;
    const tab = target?.closest<HTMLButtonElement>('button[data-configurator-mode]');
    if (tab) {
      tab.blur();
      const next = tab.dataset.configuratorMode === 'sandbox' ? 'sandbox' : 'pipeline';
      this.mode = next;
      this.syncMode();
      if (next === 'pipeline' && !this.activeIsPipeline) this.actions.onEnterPipeline();
      return;
    }
    const share = target?.closest<HTMLButtonElement>('button[data-stage-share]');
    if (share) {
      share.blur();
      this.actions.onShare?.();
      return;
    }
    const focus = target?.closest<HTMLButtonElement>('button[data-stage-focus]');
    if (focus?.dataset.stageFocus) {
      focus.blur();
      this.actions.onFocus(focus.dataset.stageFocus as StageSlotId);
      return;
    }
    const sandbox = target?.closest<HTMLButtonElement>('button[data-algo-id]');
    if (sandbox?.dataset.algoId) {
      sandbox.blur();
      this.actions.onSelectSandbox(sandbox.dataset.algoId);
    }
  };

  private readonly onChange = (e: Event): void => {
    const select = e.target;
    if (!(select instanceof HTMLSelectElement) || !select.dataset.stageSlot) return;
    select.blur();
    this.actions.onSwap(select.dataset.stageSlot as StageSlotId, select.value);
  };
}

function makeTab(label: string, mode: ConfiguratorMode): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = label;
  btn.dataset.configuratorMode = mode;
  return btn;
}

function makeOption(value: string, label: string, locked = false): HTMLOptionElement {
  const opt = document.createElement('option');
  opt.value = value;
  opt.textContent = locked ? `${label} [LOCKED]` : label;
  opt.disabled = locked;
  return opt;
}

function makeSandboxButton(algo: AlgorithmDescriptor): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.dataset.algoId = algo.id;
  btn.title = algo.name;
  btn.textContent = algo.shortName;
  return btn;
}
