import type { AlgorithmDescriptor } from '../telemetry/types';

export interface AlgorithmPickerState {
  readonly algorithms: readonly AlgorithmDescriptor[];
  readonly activeId: string;
}

export interface AlgorithmPickerActions {
  onSelect(algorithmId: string): void;
}

export type PickerMode = 'pipeline' | 'sandbox';

const PIPELINE_IDS: ReadonlySet<string> = new Set([
  'char-mlp',
  'mlp-space-folding',
  'tiny-cnn-2d',
  'tiny-transformer',
  'autoencoder-vae',
]);

/**
 * Unified CAD HUD panel separating integrated `PIPELINE` models (Wave 0 + Wave 3
 * architectures with composable fixture slots) from standalone `SANDBOX` toys & RL
 * environments (Wave 1, Wave 2, Wave 4).
 */
export class AlgorithmPicker {
  private readonly root: HTMLElement;
  private readonly actions: AlgorithmPickerActions;
  private readonly modeBarEl: HTMLElement;
  private readonly pipelineBtn: HTMLButtonElement;
  private readonly sandboxBtn: HTMLButtonElement;
  private readonly groupsContainer: HTMLElement;
  private readonly descriptionEl: HTMLElement;
  private activeMode: PickerMode = 'pipeline';
  private structureSignature = '';

  constructor(root: HTMLElement, actions: AlgorithmPickerActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'algo-picker');

    const header = document.createElement('div');
    header.className = 'widget-header';
    const title = document.createElement('h2');
    title.textContent = 'PIPELINE // WORKBENCH';
    this.modeBarEl = document.createElement('div');
    this.modeBarEl.className = 'picker-mode-tabs';
    this.pipelineBtn = makeTabButton('PIPELINE', 'pipeline');
    this.sandboxBtn = makeTabButton('SANDBOX', 'sandbox');
    this.modeBarEl.append(this.pipelineBtn, this.sandboxBtn);
    header.append(title, this.modeBarEl);

    this.groupsContainer = document.createElement('div');
    this.groupsContainer.className = 'algo-groups';
    this.descriptionEl = document.createElement('div');
    this.descriptionEl.className = 'algo-desc';
    root.replaceChildren(header, this.groupsContainer, this.descriptionEl);

    root.addEventListener('click', this.onClick);
  }

  render(state: AlgorithmPickerState): void {
    const activeIsPipeline = PIPELINE_IDS.has(state.activeId);
    const sig = state.algorithms.map((a) => `${a.wave}:${a.id}:${a.shortName}`).join('|');
    if (sig !== this.structureSignature) {
      this.structureSignature = sig;
      this.rebuildGroups(state.algorithms);
      this.activeMode = activeIsPipeline ? 'pipeline' : 'sandbox';
    } else if (!activeIsPipeline && this.activeMode === 'pipeline') {
      this.activeMode = 'sandbox';
    } else if (activeIsPipeline && this.activeMode === 'sandbox' && state.activeId !== '') {
      // Only auto-switch back when an active pipeline model was explicitly selected
      this.activeMode = 'pipeline';
    }

    this.syncModeVisibility();

    this.groupsContainer.querySelectorAll<HTMLButtonElement>('button[data-algo-id]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.algoId === state.activeId);
    });

    const active = state.algorithms.find((a) => a.id === state.activeId);
    this.descriptionEl.textContent = active ? active.description : 'Select a model to inspect.';
  }

  dispose(): void {
    this.root.removeEventListener('click', this.onClick);
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'algo-picker');
  }

  private syncModeVisibility(): void {
    this.pipelineBtn.classList.toggle('active', this.activeMode === 'pipeline');
    this.sandboxBtn.classList.toggle('active', this.activeMode === 'sandbox');
    this.groupsContainer.querySelectorAll<HTMLElement>('[data-picker-section]').forEach((el) => {
      el.hidden = el.dataset.pickerSection !== this.activeMode;
    });
  }

  private rebuildGroups(algorithms: readonly AlgorithmDescriptor[]): void {
    this.groupsContainer.replaceChildren();

    const pipelineItems = algorithms.filter((a) => PIPELINE_IDS.has(a.id));
    const sandboxItems = algorithms.filter((a) => !PIPELINE_IDS.has(a.id));

    if (pipelineItems.length > 0) {
      const section = document.createElement('div');
      section.className = 'algo-wave-group';
      section.dataset.pickerSection = 'pipeline';
      const heading = document.createElement('h3');
      heading.textContent = 'CORE ARCHITECTURE';
      const grid = document.createElement('div');
      grid.className = 'algo-grid';
      for (const algo of pipelineItems) {
        grid.appendChild(makeAlgoButton(algo));
      }
      section.append(heading, grid);
      this.groupsContainer.appendChild(section);
    }

    if (sandboxItems.length > 0) {
      const section = document.createElement('div');
      section.className = 'algo-wave-group';
      section.dataset.pickerSection = 'sandbox';
      const heading = document.createElement('h3');
      heading.textContent = 'STANDALONE TOYS & RL';
      const grid = document.createElement('div');
      grid.className = 'algo-grid';
      for (const algo of sandboxItems) {
        grid.appendChild(makeAlgoButton(algo));
      }
      section.append(heading, grid);
      this.groupsContainer.appendChild(section);
    }
  }

  private readonly onClick = (e: MouseEvent): void => {
    const modeBtn = (e.target as Element | null)?.closest<HTMLButtonElement>('button[data-picker-mode]');
    if (modeBtn && (modeBtn.dataset.pickerMode === 'pipeline' || modeBtn.dataset.pickerMode === 'sandbox')) {
      modeBtn.blur();
      this.activeMode = modeBtn.dataset.pickerMode;
      this.syncModeVisibility();
      return;
    }

    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button[data-algo-id]');
    if (!btn || !btn.dataset.algoId) return;
    btn.blur();
    this.actions.onSelect(btn.dataset.algoId);
  };
}

function makeTabButton(label: string, mode: PickerMode): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = label;
  btn.dataset.pickerMode = mode;
  return btn;
}

function makeAlgoButton(algo: AlgorithmDescriptor): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.dataset.algoId = algo.id;
  btn.title = algo.name;
  btn.textContent = algo.shortName;
  return btn;
}
