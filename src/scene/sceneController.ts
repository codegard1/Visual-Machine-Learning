import * as THREE from 'three';
import type { NetworkTopology, TrainingSnapshot } from '../telemetry/types';
import { CameraRig, type ViewPreset } from './cameraRig';
import { createCadGrid } from './cadGrid';
import { disposeObject } from './dispose';
import { NetworkView } from './networkView';
import { PALETTE } from './palette';
import { CadPostProcessor } from './postProcessing';
import {
  DEFAULT_VIEW_OPTIONS,
  type RendererStats,
  type ViewOptions,
  type VisualizationScene,
  type VisualizationSceneHandle,
} from './types';

export {
  DEFAULT_VIEW_OPTIONS,
  type RendererStats,
  type ViewOptions,
  type VisualizationScene,
  type VisualizationSceneHandle,
};

/**
 * Owns the WebGL renderer, the isometric camera rig, CAD reference geometry
 * and the active `VisualizationScene` (`NetworkView` by default). Driven by
 * telemetry: call `setTopology` / `applySnapshot` or `mountScene`, then
 * `update` + `render` each frame.
 *
 * Resources: the active visualization scene is disposed and replaced on every
 * topology or view change; resize only updates the camera frustum and drawing
 * buffer; `dispose()` releases everything including the canvas and listeners.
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
  private mounted: VisualizationSceneHandle | null = null;
  private network: NetworkView | null = null;
  private postProcessor: CadPostProcessor | null = null;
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

  /** Mount an isolated `VisualizationScene`, disposing and detaching any previous scene. */
  mountScene(view: VisualizationSceneHandle | null): void {
    if (this.mounted && this.mounted !== view) {
      this.mounted.dispose();
      this.scene.remove(this.mounted.root);
      this.mounted.root.removeFromParent();
    }
    this.mounted = view;
    this.network = view instanceof NetworkView ? view : null;
    if (view) {
      view.setOption?.('links', this.options.links);
      view.setOption?.('pulses', this.options.pulses);
      this.scene.add(view.root);
    }
  }

  /** (Re)build the network geometry, disposing the previous one. */
  setTopology(topology: NetworkTopology): void {
    this.mountScene(new NetworkView(topology));
  }

  applySnapshot(snapshot: TrainingSnapshot): void {
    this.network?.apply(snapshot);
  }

  /** Clear transient effects (pulses) after a reset. */
  clearTransient(): void {
    this.mounted?.clearTransient?.();
  }

  setView(preset: ViewPreset): void {
    this.rig.setPreset(preset);
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    this.options[key] = value;
    this.grid.visible = this.options.grid;
    this.rig.orbit = this.options.orbit;
    if (key === 'bloom') {
      this.syncPostProcessor(Boolean(value));
    }
    this.mounted?.setOption?.(key, value);
  }

  getStats(): RendererStats {
    const { render, memory } = this.renderer.info;
    return {
      drawCalls: render.calls,
      triangles: render.triangles,
      lines: render.lines,
      points: render.points,
      geometries: memory.geometries,
      textures: memory.textures,
    };
  }

  update(dt: number): void {
    this.rig.update(dt);
    this.mounted?.update(dt);
  }

  render(): void {
    if (this.postProcessor) {
      this.postProcessor.render();
    } else {
      this.renderer.render(this.scene, this.rig.camera);
    }
  }

  dispose(): void {
    this.resizeObserver.disconnect();
    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointerdown', this.onPointerDown);
    canvas.removeEventListener('pointermove', this.onPointerMove);
    canvas.removeEventListener('pointerup', this.onPointerUp);
    canvas.removeEventListener('pointercancel', this.onPointerUp);
    canvas.removeEventListener('wheel', this.onWheel);
    this.syncPostProcessor(false);
    if (this.mounted) {
      this.mounted.dispose();
      this.scene.remove(this.mounted.root);
      this.mounted.root.removeFromParent();
      this.mounted = null;
    }
    this.network = null;
    disposeObject(this.grid);
    this.renderer.dispose();
    canvas.remove();
  }

  private syncPostProcessor(enabled: boolean): void {
    if (enabled && !this.postProcessor) {
      const w = Math.max(1, this.container.clientWidth);
      const h = Math.max(1, this.container.clientHeight);
      this.postProcessor = new CadPostProcessor(
        this.renderer,
        this.scene,
        this.rig.camera,
        w,
        h,
      );
    } else if (!enabled && this.postProcessor) {
      this.postProcessor.dispose();
      this.postProcessor = null;
    }
  }

  private resize(): void {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.rig.setAspect(w / h);
    this.postProcessor?.setSize(w, h, this.renderer.getPixelRatio());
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
