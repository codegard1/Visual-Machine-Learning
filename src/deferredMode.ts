/**
 * A part of the app whose code is a chunk of its own, fetched the first time it is opened
 * rather than with the page: the CAD Lab, which most readers of the Monograph never open.
 */
export interface DeferredModeOptions<TModule> {
  /** The element the mode takes over. A notice is shown in it while the code is on its way. */
  readonly root: HTMLElement;
  /** What the notice calls the mode, e.g. `CAD LAB`. */
  readonly label: string;
  /** Fetches the code: a dynamic `import()`. */
  readonly load: () => Promise<TModule>;
  /** Leaves the mode when its code could not be fetched. */
  readonly onBack: () => void;
  readonly backLabel: string;
  /** Reloads the page; replaced in tests. */
  readonly reload?: () => void;
}

export class DeferredMode<TModule> {
  private readonly options: DeferredModeOptions<TModule>;
  /** The fetch in flight or already answered. Cleared when it fails, so the next try starts afresh. */
  private pending: Promise<TModule> | null = null;
  /** Counts calls to `open` and `cancel`, so a fetch that answers late can tell it is no longer wanted. */
  private ticket = 0;
  private noticeEl: HTMLElement | null = null;

  constructor(options: DeferredModeOptions<TModule>) {
    this.options = options;
  }

  /** Starts fetching the code without opening the mode. Safe to call any number of times. */
  warm(): void {
    void this.fetch().catch(() => {
      // Nothing is waiting on a warm-up; `open` will try again and report a failure then.
    });
  }

  /**
   * Fetches the code ahead of time when the reader shows they are about to open the mode:
   * the pointer reaches, a finger touches or the keyboard focuses an element matching
   * `selector`. Returns a function that stops listening.
   */
  warmOnIntent(selector: string): () => void {
    const onIntent = (event: Event): void => {
      if (event.target instanceof Element && event.target.closest(selector)) this.warm();
    };
    const { root } = this.options;
    const kinds = ['pointerover', 'touchstart', 'focusin'] as const;
    for (const kind of kinds) root.addEventListener(kind, onIntent, { passive: true });
    return () => {
      for (const kind of kinds) root.removeEventListener(kind, onIntent);
    };
  }

  /**
   * Opens the mode: `mount` is called with the code once it has arrived. Until then the root
   * shows a notice with the way back. If `cancel` or another `open` is called first, or the
   * reader takes the way back, `mount` is never called.
   */
  open(mount: (module: TModule) => void): void {
    const ticket = ++this.ticket;
    this.showNotice(`LOADING ${this.options.label}…`, false);
    this.fetch().then(
      (module) => {
        if (ticket !== this.ticket) return;
        this.clearNotice();
        mount(module);
      },
      (error: unknown) => {
        if (ticket !== this.ticket) return;
        console.error(`${this.options.label} failed to load`, error);
        this.showNotice(`${this.options.label} COULD NOT BE LOADED`, true);
      },
    );
  }

  /** Gives up on an `open` that has not mounted yet and takes its notice down. */
  cancel(): void {
    this.ticket++;
    this.clearNotice();
  }

  private fetch(): Promise<TModule> {
    if (!this.pending) {
      const attempt = this.options.load();
      this.pending = attempt;
      attempt.catch(() => {
        if (this.pending === attempt) this.pending = null;
      });
    }
    return this.pending;
  }

  private showNotice(text: string, failed: boolean): void {
    this.clearNotice();
    const notice = document.createElement('div');
    notice.className = `panel mode-notice${failed ? ' is-failed' : ''}`;
    notice.setAttribute('role', failed ? 'alert' : 'status');
    const heading = document.createElement('h2');
    heading.textContent = text;
    notice.append(heading);
    const actions = document.createElement('div');
    actions.className = 'mode-notice-actions';
    if (failed) {
      const detail = document.createElement('p');
      detail.textContent =
        'Its code did not arrive. The connection may have dropped, or the site may have been updated since this page was opened.';
      const reload = document.createElement('button');
      reload.type = 'button';
      reload.dataset.modeNotice = 'reload';
      reload.textContent = 'RELOAD THE PAGE';
      reload.addEventListener('click', () => (this.options.reload ?? (() => window.location.reload()))());
      actions.append(reload);
      notice.append(detail);
    }
    // The way back is offered while waiting too: on a slow connection the wait can be long.
    const back = document.createElement('button');
    back.type = 'button';
    back.dataset.modeNotice = 'back';
    back.textContent = this.options.backLabel;
    back.addEventListener('click', () => {
      this.cancel();
      this.options.onBack();
    });
    actions.append(back);
    notice.append(actions);
    this.options.root.append(notice);
    this.noticeEl = notice;
  }

  private clearNotice(): void {
    this.noticeEl?.remove();
    this.noticeEl = null;
  }
}
