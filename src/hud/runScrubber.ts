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
  readonly storageLabel?: string;
  readonly autoSaveEvery?: number;
  readonly autoSaveMode?: 'steps' | 'seconds';
  readonly statusMessage?: string;
  readonly statusError?: boolean;
  readonly authMode?: 'disabled' | 'signed-out' | 'signed-in';
  readonly authUserLabel?: string;
}

export interface RunScrubberActions {
  onSelectRun(runId: string): void;
  onScrubIndex(index: number): void;
  onSaveCheckpoint(): void;
  onExportJson(): void;
  onImportJson(): void;
  onAutoSaveChange?(every: number): void;
  onImportFile?(file: File): void;
  onSignIn?(): void;
  onSignOut?(): void;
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
  private readonly actionRow: HTMLElement;
  private readonly autoSaveSelect: HTMLSelectElement | null;
  private readonly importInput: HTMLInputElement | null;
  private authRowEl: HTMLElement | null = null;
  private statusEl: HTMLElement | null = null;
  private readonly modeBadge: HTMLElement;
  private lastRunOptionsKey = '';
  private lastAutoSaveMode: 'steps' | 'seconds' = 'steps';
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

    const children: HTMLElement[] = [header, runRow, scrubRow];

    if (actions.onAutoSaveChange) {
      const autoRow = document.createElement('label');
      autoRow.className = 'widget-field';
      const autoLbl = document.createElement('span');
      autoLbl.textContent = 'AUTO';
      this.autoSaveSelect = document.createElement('select');
      this.autoSaveSelect.className = 'widget-select';
      this.autoSaveSelect.dataset.scrubberAutosave = 'true';
      populateAutoSaveOptions(this.autoSaveSelect, 'steps');
      autoRow.append(autoLbl, this.autoSaveSelect);
      children.push(autoRow);
    } else {
      this.autoSaveSelect = null;
    }

    this.readout = document.createElement('div');
    this.readout.className = 'scrubber-readout';

    this.actionRow = document.createElement('div');
    this.actionRow.className = 'widget-actions';
    this.actionRow.append(
      makeActionButton('SAVE CKPT', 'save'),
      makeActionButton('EXPORT', 'export'),
      makeActionButton('IMPORT', 'import'),
    );

    children.push(this.readout, this.actionRow);
    if (actions.onImportFile) {
      this.importInput = document.createElement('input');
      this.importInput.type = 'file';
      this.importInput.accept = '.json,application/json';
      this.importInput.hidden = true;
      this.importInput.dataset.scrubberImportInput = 'true';
      children.push(this.importInput);
    } else {
      this.importInput = null;
    }
    root.replaceChildren(...children);

    this.runSelect.addEventListener('change', this.onRunChange);
    this.autoSaveSelect?.addEventListener('change', this.onAutoSaveSelectChange);
    this.importInput?.addEventListener('change', this.onFileInputChange);
    if (actions.onImportFile) {
      root.addEventListener('dragover', this.onDragOver);
      root.addEventListener('dragleave', this.onDragLeave);
      root.addEventListener('drop', this.onDrop);
    }
    this.slider.addEventListener('input', this.onSliderInput);
    root.addEventListener('click', this.onClick);
    this.render(this.state);
  }

  render(nextState: RunScrubberState): void {
    this.state = nextState;
    const isLive = nextState.liveMode ?? false;
    this.modeBadge.textContent = isLive ? 'LIVE' : 'REPLAY';
    this.modeBadge.classList.toggle('is-replay', !isLive);

    const needsPlaceholder = nextState.runs.length > 0 && !nextState.activeRunId;
    const optionsKey =
      `${needsPlaceholder ? 'P|' : ''}` +
      nextState.runs.map((r) => `${r.id}:${r.name}:${r.stepCount ?? ''}`).join('|');

    if (optionsKey !== this.lastRunOptionsKey) {
      this.lastRunOptionsKey = optionsKey;
      this.runSelect.replaceChildren();
      if (nextState.runs.length === 0) {
        const emptyOpt = document.createElement('option');
        emptyOpt.value = '';
        emptyOpt.textContent = '(no saved runs)';
        this.runSelect.appendChild(emptyOpt);
        this.runSelect.disabled = true;
      } else {
        this.runSelect.disabled = false;
        if (needsPlaceholder) {
          const placeholderOpt = document.createElement('option');
          placeholderOpt.value = '';
          placeholderOpt.textContent = `— select run (${nextState.runs.length}) —`;
          this.runSelect.appendChild(placeholderOpt);
        }
        for (const run of nextState.runs) {
          const opt = document.createElement('option');
          opt.value = run.id;
          opt.textContent = run.stepCount !== undefined ? `${run.name} (${run.stepCount})` : run.name;
          this.runSelect.appendChild(opt);
        }
      }
    }

    if (nextState.runs.length > 0) {
      const targetVal = nextState.activeRunId ?? '';
      if (this.runSelect.value !== targetVal) {
        this.runSelect.value = targetVal;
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

    if (this.autoSaveSelect) {
      const nextMode = nextState.autoSaveMode ?? 'steps';
      if (nextMode !== this.lastAutoSaveMode) {
        this.lastAutoSaveMode = nextMode;
        populateAutoSaveOptions(this.autoSaveSelect, nextMode);
      }
      if (nextState.autoSaveEvery !== undefined) {
        this.autoSaveSelect.value = String(nextState.autoSaveEvery);
      }
    }

    if (nextState.authMode && nextState.authMode !== 'disabled') {
      if (!this.authRowEl) {
        this.authRowEl = document.createElement('div');
        this.authRowEl.className = 'widget-actions scrubber-auth';
        this.authRowEl.dataset.scrubberAuth = 'true';
        this.root.insertBefore(this.authRowEl, this.statusEl);
      }
      this.authRowEl.replaceChildren();
      if (nextState.authMode === 'signed-in') {
        const userSpan = document.createElement('span');
        userSpan.className = 'scrubber-auth-user';
        userSpan.textContent = nextState.authUserLabel ?? 'ACCOUNT';
        this.authRowEl.append(userSpan, makeActionButton('SIGN OUT', 'signout'));
      } else {
        this.authRowEl.append(makeActionButton('SIGN IN TO SYNC', 'signin'));
      }
    } else if (this.authRowEl) {
      this.authRowEl.remove();
      this.authRowEl = null;
    }

    if (nextState.storageLabel !== undefined || nextState.statusMessage !== undefined) {
      if (!this.statusEl) {
        this.statusEl = document.createElement('div');
        this.statusEl.className = 'scrubber-status';
        this.statusEl.dataset.scrubberStatus = 'true';
        this.root.appendChild(this.statusEl);
      }
      const prefix = nextState.storageLabel ? `[${nextState.storageLabel}] ` : '';
      this.statusEl.textContent = `${prefix}${nextState.statusMessage ?? ''}`.trim();
      this.statusEl.classList.toggle('is-error', Boolean(nextState.statusError));
    } else if (this.statusEl) {
      this.statusEl.remove();
      this.statusEl = null;
    }
  }

  dispose(): void {
    this.runSelect.removeEventListener('change', this.onRunChange);
    this.autoSaveSelect?.removeEventListener('change', this.onAutoSaveSelectChange);
    this.importInput?.removeEventListener('change', this.onFileInputChange);
    this.root.removeEventListener('dragover', this.onDragOver);
    this.root.removeEventListener('dragleave', this.onDragLeave);
    this.root.removeEventListener('drop', this.onDrop);
    this.slider.removeEventListener('input', this.onSliderInput);
    this.root.removeEventListener('click', this.onClick);
    this.authRowEl = null;
    this.statusEl = null;
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'run-scrubber', 'is-drag-over');
  }

  private readonly onFileInputChange = (): void => {
    const file = this.importInput?.files?.[0];
    if (file) {
      this.actions.onImportFile?.(file);
    }
    if (this.importInput) {
      this.importInput.value = '';
    }
  };

  private readonly onDragOver = (e: DragEvent): void => {
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    this.root.classList.add('is-drag-over');
  };

  private readonly onDragLeave = (e: DragEvent): void => {
    if (e.relatedTarget instanceof Node && this.root.contains(e.relatedTarget)) {
      return;
    }
    this.root.classList.remove('is-drag-over');
  };

  private readonly onDrop = (e: DragEvent): void => {
    e.preventDefault();
    this.root.classList.remove('is-drag-over');
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      this.actions.onImportFile?.(file);
    }
  };

  private readonly onAutoSaveSelectChange = (): void => {
    if (this.autoSaveSelect) {
      this.actions.onAutoSaveChange?.(Number(this.autoSaveSelect.value));
    }
  };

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
    } else if (action === 'signin') {
      this.actions.onSignIn?.();
    } else if (action === 'signout') {
      this.actions.onSignOut?.();
    } else if (action === 'import') {
      if (this.importInput) {
        this.importInput.click();
      } else {
        this.actions.onImportJson();
      }
    }
  };
}

const STEP_AUTOSAVE_OPTIONS: readonly (readonly [string, string])[] = [
  ['0', 'OFF'],
  ['25', 'EVERY 25 STEPS'],
  ['50', 'EVERY 50 STEPS'],
  ['100', 'EVERY 100 STEPS'],
];

const CLOUD_AUTOSAVE_OPTIONS: readonly (readonly [string, string])[] = [
  ['0', 'OFF'],
  ['30', 'EVERY 30S'],
  ['60', 'EVERY 1M'],
  ['300', 'EVERY 5M'],
  ['900', 'EVERY 15M'],
  ['1800', 'EVERY 30M'],
];

function populateAutoSaveOptions(
  select: HTMLSelectElement,
  mode: 'steps' | 'seconds',
): void {
  const options = mode === 'seconds' ? CLOUD_AUTOSAVE_OPTIONS : STEP_AUTOSAVE_OPTIONS;
  select.replaceChildren();
  for (const [val, text] of options) {
    const opt = document.createElement('option');
    opt.value = val;
    opt.textContent = text;
    select.appendChild(opt);
  }
}

function makeActionButton(label: string, action: string): HTMLButtonElement {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.textContent = label;
  btn.dataset.scrubberAction = action;
  return btn;
}
