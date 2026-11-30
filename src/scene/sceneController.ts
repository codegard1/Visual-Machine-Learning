import * as THREE from 'three';
import type { NetworkTopology, TrainingSnapshot } from '../telemetry/types';
import { CameraRig, type ViewPreset } from './cameraRig';
import { createCadGrid } from './cadGrid';
import { disposeObject } from './dispose';
import { NetworkView } from './networkView';
import { PALETTE } from './palette';

/** Toggleable scene layers / behaviours exposed to the HUD. */
export interface ViewOptions {
  grid: boolean;
  links: boolean;
  pulses: boolean;
  orbit: boolean;
}

export const DEFAULT_VIEW_OPTIONS: ViewOptions = { grid: true, links: true, pulses: true, orbit: false };

/**
 * Owns the WebGL renderer, the isometric camera rig, CAD reference geometry
 * and the current `NetworkView`. Driven entirely by telemetry: call
 * `setTopology` / `applySnapshot`, then `update` + `render` each frame.
 *
 * Resources: the network view is disposed and rebuilt on every topology
 * change (reset); resize only updates the camera frustum and drawing buffer;
 * `dispose()` releases everything including the canvas and listeners.
 *
 * EXTENSION POINT (Antigravity): add post-processing (phosphor bloom,
 * CRT scanlines) by swapping `render()` for an EffectComposer pass chain.
 */
export class SceneController {
  readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly rig = new CameraRig();
  private readonly grid: THREE.Group;
  private readonly container: HTMLElement;
  private readonly resizeObserver: ResizeObserver;
  private readonly options: ViewOptions = { ...DEFAULT_VIEW_OPTIONS };
  private network: NetworkView | null = null;
  private dragging: { x: number; y: number; id: number } | null = null;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(PALETTE.background);
    this.renderer.domElement.classList.add('viewport-canvas');
    container.appendChild(this.renderer.domElement);

    this.grid = createCadGrid();
    this.scene.add(this.grid);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();

    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointercancel', this.onPointerUp);
    canvas.addEventListener('wheel', this.onWheel, { passive: false });
  }

  /** (Re)build the network geometry, disposing the previous one. */
  setTopology(topology: NetworkTopology): void {
    this.network?.dispose();
    this.network = new NetworkView(topology);
    this.network.setLinksVisible(this.options.links);
    this.network.setPulsesVisible(this.options.pulses);
    this.scene.add(this.network.root);
  }

  applySnapshot(snapshot: TrainingSnapshot): void {
    this.network?.apply(snapshot);
  }

  /** Clear transient effects (pulses) after a reset. */
  clearTransient(): void {
    this.network?.clearPulses();
  }

  setView(preset: ViewPreset): void {
    this.rig.setPreset(preset);
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    this.options[key] = value;
    this.grid.visible = this.options.grid;
    this.rig.orbit = this.options.orbit;
    this.network?.setLinksVisible(this.options.links);
    this.network?.setPulsesVisible(this.options.pulses);
  }

  update(dt: number): void {
    this.rig.update(dt);
    this.network?.update(dt);
  }

  render(): void {
    this.renderer.render(this.scene, this.rig.camera);
  }

  dispose(): void {
    this.resizeObserver.disconnect();
    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointerdown', this.onPointerDown);
    canvas.removeEventListener('pointermove', this.onPointerMove);
    canvas.removeEventListener('pointerup', this.onPointerUp);
    canvas.removeEventListener('pointercancel', this.onPointerUp);
    canvas.removeEventListener('wheel', this.onWheel);
    this.network?.dispose();
    this.network = null;
    disposeObject(this.grid);
    this.renderer.dispose();
    canvas.remove();
  }

  private resize(): void {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.rig.setAspect(w / h);
  }

  private readonly onPointerDown = (e: PointerEvent): void => {
    this.dragging = { x: e.clientX, y: e.clientY, id: e.pointerId };
    this.renderer.domElement.setPointerCapture(e.pointerId);
  };

  private readonly onPointerMove = (e: PointerEvent): void => {
    if (!this.dragging || this.dragging.id !== e.pointerId) return;
    const dx = e.clientX - this.dragging.x;
    const dy = e.clientY - this.dragging.y;
    this.dragging.x = e.clientX;
    this.dragging.y = e.clientY;
    this.rig.rotate(-dx * 0.006, dy * 0.006);
  };

  private readonly onPointerUp = (e: PointerEvent): void => {
    if (this.dragging?.id === e.pointerId) this.dragging = null;
  };

  private readonly onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    this.rig.zoomBy(Math.exp(-e.deltaY * 0.001));
  };
}
