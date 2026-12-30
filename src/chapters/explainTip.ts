/**
 * Detail-on-demand tooltip for Monograph reading cards (#45).
 *
 * Any element inside the bound container with `data-tip-heading` + `data-tip-body`
 * becomes a trigger:
 *   - mouse hover or keyboard focus shows the tip,
 *   - click / tap pins it open (click again to close),
 *   - `Escape` or a click elsewhere dismisses it.
 * An optional `data-tip-scene` key is forwarded to `onEmphasis` so the 3D stage can
 * highlight the matching object while the tip is open.
 */

export interface ExplainTipOptions {
  /** Called with the trigger's `data-tip-scene` key when shown, and `null` when hidden. */
  readonly onEmphasis?: (sceneKey: string | null) => void;
}

const TRIGGER_SELECTOR = '[data-tip-heading]';
let tipIdCounter = 0;

export class ExplainTip {
  readonly element: HTMLElement;
  private readonly headingEl: HTMLElement;
  private readonly bodyEl: HTMLElement;
  private readonly container: HTMLElement;
  private readonly onEmphasis: ((sceneKey: string | null) => void) | null;
  private activeTrigger: HTMLElement | null = null;
  private pinned = false;
  private disposed = false;

  constructor(host: HTMLElement, container: HTMLElement, options: ExplainTipOptions = {}) {
    this.container = container;
    this.onEmphasis = options.onEmphasis ?? null;

    this.element = document.createElement('div');
    this.element.className = 'explain-tip';
    this.element.id = `explain-tip-${++tipIdCounter}`;
    this.element.setAttribute('role', 'tooltip');
    this.element.hidden = true;
    this.headingEl = document.createElement('div');
    this.headingEl.className = 'explain-tip-heading';
    this.bodyEl = document.createElement('div');
    this.bodyEl.className = 'explain-tip-body';
    this.element.append(this.headingEl, this.bodyEl);
    host.appendChild(this.element);

    container.addEventListener('pointerover', this.onPointerOver);
    container.addEventListener('pointerout', this.onPointerOut);
    container.addEventListener('focusin', this.onFocusIn);
    container.addEventListener('focusout', this.onFocusOut);
    container.addEventListener('click', this.onClick);
    document.addEventListener('pointerdown', this.onDocumentPointerDown);
    window.addEventListener('keydown', this.onKeyDown);
  }

  get isOpen(): boolean {
    return this.activeTrigger !== null;
  }

  get isPinned(): boolean {
    return this.pinned;
  }

  show(trigger: HTMLElement, pinned = false): void {
    if (this.disposed) return;
    const heading = trigger.dataset.tipHeading ?? '';
    const body = trigger.dataset.tipBody ?? '';
    if (this.activeTrigger && this.activeTrigger !== trigger) {
      this.detachTrigger(this.activeTrigger);
    }
    this.activeTrigger = trigger;
    this.pinned = pinned;
    trigger.classList.add('is-tip-active');
    trigger.setAttribute('aria-describedby', this.element.id);
    if (trigger.hasAttribute('aria-expanded')) {
      trigger.setAttribute('aria-expanded', 'true');
    }
    this.headingEl.textContent = heading;
    this.headingEl.hidden = heading.length === 0;
    this.bodyEl.textContent = body;
    this.element.hidden = false;
    this.position(trigger);
    this.onEmphasis?.(trigger.dataset.tipScene ?? null);
  }

  hide(): void {
    if (!this.activeTrigger) return;
    this.detachTrigger(this.activeTrigger);
    this.activeTrigger = null;
    this.pinned = false;
    this.element.hidden = true;
    this.onEmphasis?.(null);
  }

  dispose(): void {
    if (this.disposed) return;
    this.hide();
    this.disposed = true;
    this.container.removeEventListener('pointerover', this.onPointerOver);
    this.container.removeEventListener('pointerout', this.onPointerOut);
    this.container.removeEventListener('focusin', this.onFocusIn);
    this.container.removeEventListener('focusout', this.onFocusOut);
    this.container.removeEventListener('click', this.onClick);
    document.removeEventListener('pointerdown', this.onDocumentPointerDown);
    window.removeEventListener('keydown', this.onKeyDown);
    this.element.remove();
  }

  private detachTrigger(trigger: HTMLElement): void {
    trigger.classList.remove('is-tip-active');
    trigger.removeAttribute('aria-describedby');
    if (trigger.hasAttribute('aria-expanded')) {
      trigger.setAttribute('aria-expanded', 'false');
    }
  }

  private position(trigger: HTMLElement): void {
    const rect = trigger.getBoundingClientRect();
    const vw = window.innerWidth || document.documentElement.clientWidth || 1024;
    const vh = window.innerHeight || document.documentElement.clientHeight || 768;
    const tipW = this.element.offsetWidth || 260;
    const tipH = this.element.offsetHeight || 80;
    const margin = 8;
    let left = rect.left;
    left = Math.max(margin, Math.min(left, vw - tipW - margin));
    let top = rect.bottom + 6;
    if (top + tipH > vh - margin) {
      top = Math.max(margin, rect.top - tipH - 6);
    }
    this.element.style.left = `${Math.round(left)}px`;
    this.element.style.top = `${Math.round(top)}px`;
  }

  private triggerFrom(target: EventTarget | null): HTMLElement | null {
    if (!(target instanceof Element)) return null;
    const trigger = target.closest<HTMLElement>(TRIGGER_SELECTOR);
    return trigger && this.container.contains(trigger) ? trigger : null;
  }

  private readonly onPointerOver = (e: PointerEvent): void => {
    if (e.pointerType && e.pointerType !== 'mouse') return;
    const trigger = this.triggerFrom(e.target);
    if (!trigger || this.pinned) return;
    this.show(trigger, false);
  };

  private readonly onPointerOut = (e: PointerEvent): void => {
    if (e.pointerType && e.pointerType !== 'mouse') return;
    const trigger = this.triggerFrom(e.target);
    if (!trigger || trigger !== this.activeTrigger || this.pinned) return;
    const next = e.relatedTarget;
    if (next instanceof Node && trigger.contains(next)) return;
    if (document.activeElement === trigger) return;
    this.hide();
  };

  private readonly onFocusIn = (e: FocusEvent): void => {
    const trigger = this.triggerFrom(e.target);
    if (!trigger) return;
    if (this.pinned && this.activeTrigger === trigger) return;
    this.show(trigger, false);
  };

  private readonly onFocusOut = (e: FocusEvent): void => {
    const trigger = this.triggerFrom(e.target);
    if (!trigger || trigger !== this.activeTrigger || this.pinned) return;
    this.hide();
  };

  private readonly onClick = (e: MouseEvent): void => {
    const trigger = this.triggerFrom(e.target);
    if (!trigger) return;
    e.preventDefault();
    if (this.activeTrigger === trigger && this.pinned) {
      this.hide();
      return;
    }
    this.show(trigger, true);
  };

  private readonly onDocumentPointerDown = (e: PointerEvent): void => {
    if (!this.activeTrigger) return;
    const target = e.target;
    if (target instanceof Node && (this.element.contains(target) || this.activeTrigger.contains(target))) {
      return;
    }
    if (this.triggerFrom(target)) return;
    this.hide();
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (e.key !== 'Escape' || !this.activeTrigger) return;
    const trigger = this.activeTrigger;
    this.hide();
    if (document.activeElement === trigger) trigger.blur();
  };
}
