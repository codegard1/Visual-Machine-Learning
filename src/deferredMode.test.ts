// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DeferredMode } from './deferredMode';

interface FakeModule {
  readonly name: string;
}

/** A fetch the test settles by hand, so "still on its way" can be observed. */
function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void; reject: (error: Error) => void } {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function setup(load: () => Promise<FakeModule>) {
  const root = document.createElement('div');
  document.body.append(root);
  const calls = { back: 0, reload: 0 };
  const mode = new DeferredMode<FakeModule>({
    root,
    label: 'THE CAD LAB',
    load,
    backLabel: 'BACK TO THE MONOGRAPH',
    onBack: () => {
      calls.back++;
    },
    reload: () => {
      calls.reload++;
    },
  });
  const notice = (): HTMLElement | null => root.querySelector<HTMLElement>('.mode-notice');
  return { root, mode, calls, notice };
}

/** Lets settled promises run their callbacks. */
const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

describe('DeferredMode', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.replaceChildren();
  });

  it('fetches nothing until it is opened or warmed', () => {
    const load = vi.fn(async () => ({ name: 'lab' }));
    const { notice } = setup(load);

    expect(load).not.toHaveBeenCalled();
    expect(notice()).toBeNull();
  });

  it('shows a notice while the code is on its way, then mounts and takes the notice down', async () => {
    const fetch = deferred<FakeModule>();
    const { mode, notice } = setup(() => fetch.promise);
    const mounted: string[] = [];

    mode.open((module) => mounted.push(module.name));
    expect(notice()?.querySelector('h2')?.textContent).toBe('LOADING THE CAD LAB…');
    expect(notice()?.getAttribute('role')).toBe('status');
    expect(notice()?.querySelector('[data-mode-notice="reload"]')).toBeNull();
    expect(mounted).toEqual([]);

    fetch.resolve({ name: 'lab' });
    await settle();
    expect(mounted).toEqual(['lab']);
    expect(notice()).toBeNull();
  });

  it('takes the notice down before mounting, so the mode finds the root as it expects', async () => {
    const { mode, root } = setup(async () => ({ name: 'lab' }));
    let childrenAtMount = -1;

    mode.open(() => {
      childrenAtMount = root.children.length;
    });
    await settle();

    expect(childrenAtMount).toBe(0);
  });

  it('fetches the code once, however often it is warmed and opened', async () => {
    const load = vi.fn(async () => ({ name: 'lab' }));
    const { mode } = setup(load);
    const mounted: string[] = [];

    mode.warm();
    mode.warm();
    mode.open((module) => mounted.push(module.name));
    await settle();
    mode.open((module) => mounted.push(module.name));
    await settle();

    expect(load).toHaveBeenCalledTimes(1);
    expect(mounted).toEqual(['lab', 'lab']);
  });

  it('never mounts an open that was cancelled before the code arrived', async () => {
    const fetch = deferred<FakeModule>();
    const { mode, notice } = setup(() => fetch.promise);
    const mount = vi.fn();

    mode.open(mount);
    mode.cancel();
    expect(notice()).toBeNull();
    fetch.resolve({ name: 'lab' });
    await settle();

    expect(mount).not.toHaveBeenCalled();
    expect(notice()).toBeNull();
  });

  it('offers the way back while waiting, and taking it gives up on the open', async () => {
    const fetch = deferred<FakeModule>();
    const { mode, notice, calls } = setup(() => fetch.promise);
    const mount = vi.fn();

    mode.open(mount);
    notice()!.querySelector<HTMLButtonElement>('[data-mode-notice="back"]')!.click();
    expect(calls).toEqual({ back: 1, reload: 0 });
    expect(notice()).toBeNull();

    fetch.resolve({ name: 'lab' });
    await settle();
    expect(mount).not.toHaveBeenCalled();
  });

  it('mounts only the latest of two opens', async () => {
    const fetch = deferred<FakeModule>();
    const { mode, root } = setup(() => fetch.promise);
    const first = vi.fn();
    const second = vi.fn();

    mode.open(first);
    mode.open(second);
    expect(root.querySelectorAll('.mode-notice')).toHaveLength(1);
    fetch.resolve({ name: 'lab' });
    await settle();

    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledTimes(1);
  });

  it('says so when the code does not arrive, and offers a reload and the way back', async () => {
    const logged = vi.spyOn(console, 'error').mockImplementation(() => {});
    const { mode, notice, calls } = setup(async () => {
      throw new Error('Failed to fetch dynamically imported module');
    });
    const mount = vi.fn();

    mode.open(mount);
    await settle();

    expect(mount).not.toHaveBeenCalled();
    expect(logged).toHaveBeenCalledTimes(1);
    expect(notice()?.querySelector('h2')?.textContent).toBe('THE CAD LAB COULD NOT BE LOADED');
    expect(notice()?.getAttribute('role')).toBe('alert');
    expect(notice()?.classList.contains('is-failed')).toBe(true);

    notice()!.querySelector<HTMLButtonElement>('[data-mode-notice="reload"]')!.click();
    expect(calls).toEqual({ back: 0, reload: 1 });

    const back = notice()!.querySelector<HTMLButtonElement>('[data-mode-notice="back"]')!;
    expect(back.textContent).toBe('BACK TO THE MONOGRAPH');
    back.click();
    expect(calls).toEqual({ back: 1, reload: 1 });
    expect(notice()).toBeNull();
  });

  it('does not report a failure for an open that was cancelled meanwhile', async () => {
    const logged = vi.spyOn(console, 'error').mockImplementation(() => {});
    const fetch = deferred<FakeModule>();
    const { mode, notice } = setup(() => fetch.promise);

    mode.open(vi.fn());
    mode.cancel();
    fetch.reject(new Error('offline'));
    await settle();

    expect(notice()).toBeNull();
    expect(logged).not.toHaveBeenCalled();
  });

  it('tries the fetch again after a failure', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    let attempts = 0;
    const { mode, notice } = setup(async () => {
      attempts++;
      if (attempts === 1) throw new Error('offline');
      return { name: 'lab' };
    });
    const mounted: string[] = [];

    mode.open((module) => mounted.push(module.name));
    await settle();
    expect(notice()?.classList.contains('is-failed')).toBe(true);

    mode.open((module) => mounted.push(module.name));
    expect(notice()?.querySelector('h2')?.textContent).toBe('LOADING THE CAD LAB…');
    expect(notice()?.classList.contains('is-failed')).toBe(false);
    await settle();

    expect(attempts).toBe(2);
    expect(mounted).toEqual(['lab']);
    expect(notice()).toBeNull();
  });

  it('keeps a failed warm-up to itself', async () => {
    const logged = vi.spyOn(console, 'error').mockImplementation(() => {});
    const { mode, notice } = setup(async () => {
      throw new Error('offline');
    });

    mode.warm();
    await settle();

    expect(notice()).toBeNull();
    expect(logged).not.toHaveBeenCalled();
  });

  it.each(['pointerover', 'touchstart', 'focusin'])(
    'warms up on %s over the matching control, and only there',
    async (kind) => {
      const load = vi.fn(async () => ({ name: 'lab' }));
      const { mode, root, notice } = setup(load);
      root.innerHTML =
        '<button data-open="other">GLOSSARY</button><button data-open="lab"><span>CAD LAB</span></button>';
      const other = root.querySelector<HTMLElement>('[data-open="other"]')!;
      const inner = root.querySelector<HTMLElement>('[data-open="lab"] span')!;
      const stop = mode.warmOnIntent('[data-open="lab"]');

      other.dispatchEvent(new Event(kind, { bubbles: true }));
      expect(load).not.toHaveBeenCalled();

      // The event lands on the label inside the button; the button is what has to match.
      inner.dispatchEvent(new Event(kind, { bubbles: true }));
      expect(load).toHaveBeenCalledTimes(1);
      inner.dispatchEvent(new Event(kind, { bubbles: true }));
      expect(load).toHaveBeenCalledTimes(1);
      // Warming shows nothing: the reader has not opened the mode.
      expect(notice()).toBeNull();
      await settle();

      stop();
    },
  );

  it('stops listening when asked', () => {
    const load = vi.fn(async () => ({ name: 'lab' }));
    const { mode, root } = setup(load);
    root.innerHTML = '<button data-open="lab">CAD LAB</button>';
    const stop = mode.warmOnIntent('[data-open="lab"]');

    stop();
    for (const kind of ['pointerover', 'touchstart', 'focusin']) {
      root.querySelector('button')!.dispatchEvent(new Event(kind, { bubbles: true }));
    }

    expect(load).not.toHaveBeenCalled();
  });
});
