import type { AlgorithmDescriptor, AlgorithmWave } from '../telemetry/types';

export interface AlgorithmPickerState {
  readonly algorithms: readonly AlgorithmDescriptor[];
  readonly activeId: string;
}

export interface AlgorithmPickerActions {
  onSelect(algorithmId: string): void;
}

const WAVE_LABELS: Record<AlgorithmWave, string> = {
  0: 'WAVE 0 · BASELINE',
  1: 'WAVE 1 · OPTIMIZATION & GEOMETRY',
  2: 'WAVE 2 · CLASSICAL MODELS',
  3: 'WAVE 3 · DEEP ARCHITECTURES',
  4: 'WAVE 4 · REINFORCEMENT LEARNING',
};

/**
 * Isolated CAD HUD panel grouping available ML algorithms by Wave `0..4`
 * and emitting `onSelect(id)` when the user selects an algorithm card.
 */
export class AlgorithmPicker {
  private readonly root: HTMLElement;
  private readonly actions: AlgorithmPickerActions;
  private readonly groupsContainer: HTMLElement;
  private readonly descriptionEl: HTMLElement;
  private structureSignature = '';

  constructor(root: HTMLElement, actions: AlgorithmPickerActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'algo-picker');

    const title = document.createElement('h2');
    title.textContent = 'ALGORITHM // REGISTRY';
    this.groupsContainer = document.createElement('div');
    this.groupsContainer.className = 'algo-groups';
    this.descriptionEl = document.createElement('div');
    this.descriptionEl.className = 'algo-desc';
    root.replaceChildren(title, this.groupsContainer, this.descriptionEl);

    root.addEventListener('click', this.onClick);
  }

  render(state: AlgorithmPickerState): void {
    const sig = state.algorithms.map((a) => `${a.wave}:${a.id}:${a.shortName}`).join('|');
    if (sig !== this.structureSignature) {
      this.structureSignature = sig;
      this.rebuildGroups(state.algorithms);
    }

    this.groupsContainer.querySelectorAll<HTMLButtonElement>('button[data-algo-id]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.algoId === state.activeId);
    });

    const active = state.algorithms.find((a) => a.id === state.activeId);
    this.descriptionEl.textContent = active ? active.description : 'Select an algorithm to inspect.';
  }

  dispose(): void {
    this.root.removeEventListener('click', this.onClick);
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'algo-picker');
  }

  private rebuildGroups(algorithms: readonly AlgorithmDescriptor[]): void {
    this.groupsContainer.replaceChildren();
    const waves: AlgorithmWave[] = [0, 1, 2, 3, 4];

    for (const wave of waves) {
      const items = algorithms.filter((a) => a.wave === wave);
      if (items.length === 0) continue;

      const group = document.createElement('div');
      group.className = 'algo-wave-group';
      const heading = document.createElement('h3');
      heading.textContent = WAVE_LABELS[wave];
      const grid = document.createElement('div');
      grid.className = 'algo-grid';

      for (const algo of items) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.dataset.algoId = algo.id;
        btn.title = algo.name;
        btn.textContent = algo.shortName;
        grid.appendChild(btn);
      }

      group.append(heading, grid);
      this.groupsContainer.appendChild(group);
    }
  }

  private readonly onClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button[data-algo-id]');
    if (!btn || !btn.dataset.algoId) return;
    btn.blur();
    this.actions.onSelect(btn.dataset.algoId);
  };
}
