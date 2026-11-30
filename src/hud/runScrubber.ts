export interface RunScrubberRunOption {
  readonly id: string;
  readonly name: string;
  readonly stepCount?: number;
}

export interface RunScrubberCheckpointSummary {
  readonly step: number;
  readonly loss: number;
}

export interface RunScrubberState {
  readonly runs: readonly RunScrubberRunOption[];
  readonly activeRunId: string | null;
  readonly checkpoints: readonly RunScrubberCheckpointSummary[];
  readonly activeIndex: number;
  readonly liveMode?: boolean;
}

export interface RunScrubberActions {
  onSelectRun(runId: string): void;
  onScrubIndex(index: number): void;
  onSaveCheckpoint(): void;
  onExportJson(): void;
  onImportJson(): void;
}

/**
 * Isolated CAD HUD panel for selecting saved runs, scrubbing across persisted
 * checkpoints, and triggering Save / Export / Import actions.
 */
export class RunScrubber {
  private readonly root: HTMLElement;
  private readonly actions: RunScrubberActions;
  private readonly runSelect: HTMLSelectElement;
  private readonly prevButton: HTMLButtonElement;
  private readonly slider: HTMLInputElement;
  private readonly nextButton: HTMLButtonElement;
  private readonly readout: HTMLElement;
  private readonly modeBadge: HTMLElement;
  private state: RunScrubberState = {
    runs: [],
    activeRunId: null,
    checkpoints: [],
    activeIndex: 0,
    liveMode: true,
  };

  constructor(root: HTMLElement, actions: RunScrubberActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'run-scrubber');

    const header = document.createElement('div');
    header.className = 'widget-header';
    const title = document.createElement('h2');
    title.textContent = 'RUN // CHECKPOINTS';
    this.modeBadge = document.createElement('span');
    this.modeBadge.className = 'widget-badge';
    this.modeBadge.textContent = 'LIVE';
    header.append(title, this.modeBadge);

    const runRow = document.createElement('label');
    runRow.className = 'widget-field';
    const runLbl = document.createElement('span');
    runLbl.textContent = 'RUN';
    this.runSelect = document.createElement('select');
    this.runSelect.className = 'widget-select';
    this.runSelect.dataset.scrubberRun = 'true';
    runRow.append(runLbl, this.runSelect);

    const scrubRow = document.createElement('div');
    scrubRow.className = 'scrubber-controls';
    this.prevButton = makeActionButton('PREV', 'prev');
    this.slider = document.createElement('input');
    this.slider.type = 'range';
    this.slider.min = '0';
    this.slider.max = '0';
    this.slider.value = '0';
    this.slider.dataset.scrubberRange = 'true';
    this.nextButton = makeActionButton('NEXT', 'next');
    scrubRow.append(this.prevButton, this.slider, this.nextButton);

    this.readout = document.createElement('div');
    this.readout.className = 'scrubber-readout';

    const actionRow = document.createElement('div');
    actionRow.className = 'widget-actions';
    actionRow.append(
      makeActionButton('SAVE CKPT', 'save'),
      makeActionButton('EXPORT', 'export'),
      makeActionButton('IMPORT', 'import'),
    );

    root.replaceChildren(header, runRow, scrubRow, this.readout, actionRow);

    this.runSelect.addEventListener('change', this.onRunChange);
    this.slider.addEventListener('input', this.onSliderInput);
    root.addEventListener('click', this.onClick);
    this.render(this.state);
  }

  render(nextState: RunScrubberState): void {
    this.state = nextState;
    const isLive = nextState.liveMode ?? false;
    this.modeBadge.textContent = isLive ? 'LIVE' : 'REPLAY';
    this.modeBadge.classList.toggle('is-replay', !isLive);

    this.runSelect.replaceChildren();
    if (nextState.runs.length === 0) {
      const emptyOpt = document.createElement('option');
      emptyOpt.value = '';
      emptyOpt.textContent = '(no saved runs)';
      this.runSelect.appendChild(emptyOpt);
      this.runSelect.disabled = true;
    } else {
      this.runSelect.disabled = false;
      for (const run of nextState.runs) {
        const opt = document.createElement('option');
        opt.value = run.id;
        opt.textContent = run.stepCount !== undefined ? `${run.name} (${run.stepCount})` : run.name;
        this.runSelect.appendChild(opt);
      }
      if (nextState.activeRunId) {
        this.runSelect.value = nextState.activeRunId;
      }
    }

    const total = nextState.checkpoints.length;
    const maxIdx = Math.max(0, total - 1);
    const clampedIdx = Math.max(0, Math.min(maxIdx, Math.trunc(nextState.activeIndex)));
    this.slider.max = String(maxIdx);
    this.slider.disabled = total <= 1;
    if (document.activeElement !== this.slider) {
      this.slider.value = String(clampedIdx);
    }
    this.prevButton.disabled = total === 0 || clampedIdx <= 0;
    this.nextButton.disabled = total === 0 || clampedIdx >= maxIdx;

    if (total === 0) {
      this.readout.textContent = 'CKPT 0/0 · STEP -- · LOSS --';
    } else {
      const cp = nextState.checkpoints[clampedIdx];
      this.readout.textContent = `CKPT ${clampedIdx + 1}/${total} · STEP ${String(cp.step).padStart(4, '0')} · LOSS ${cp.loss.toFixed(4)}`;
    }
  }

  dispose(): void {
    this.runSelect.removeEventListener('change', this.onRunChange);
    this.slider.removeEventListener('input', this.onSliderInput);
    this.root.removeEventListener('click', this.onClick);
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'run-scrubber');
  }

  private readonly onRunChange = (): void => {
    if (this.runSelect.value) {
      this.actions.onSelectRun(this.runSelect.value);
    }
  };

  private readonly onSliderInput = (): void => {
    this.actions.onScrubIndex(Number(this.slider.value));
  };

  private readonly onClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button[data-scrubber-action]');
    if (!btn || btn.disabled) return;
    btn.blur();
    const action = btn.dataset.scrubberAction;
    if (action === 'prev') {
      this.actions.onScrubIndex(Math.max(0, this.state.activeIndex - 1));
    } else if (action === 'next') {
      const maxIdx = Math.max(0, this.state.checkpoints.length - 1);
      this.actions.onScrubIndex(Math.min(maxIdx, this.state.activeIndex + 1));
    } else if (action === 'save') {
      this.actions.onSaveCheckpoint();
    } else if (action === 'export') {
      this.actions.onExportJson();
    } else if (action === 'import') {
      this.actions.onImportJson();
    }
  };
}

function makeActionButton(label: string, action: string): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = label;
  btn.dataset.scrubberAction = action;
  return btn;
}
