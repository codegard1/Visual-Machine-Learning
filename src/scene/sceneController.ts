import * as THREE from 'three';
import type {
  NetworkInspectionTarget,
  NetworkTopology,
  TrainingSnapshot,
} from '../telemetry/types';
import { CameraRig, type ViewPreset } from './cameraRig';
import { DynamicCadGrid } from './cadGrid';
import { NetworkView } from './networkView';
import { CompositePipelineScene } from './pipelineScene';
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
  private readonly dynamicGrid: DynamicCadGrid;
  private readonly grid: THREE.Group;
  private readonly container: HTMLElement;
  private readonly resizeObserver: ResizeObserver;
  private readonly options: ViewOptions = { ...DEFAULT_VIEW_OPTIONS };
  private mounted: VisualizationSceneHandle | null = null;
  private network: NetworkView | null = null;
  private postProcessor: CadPostProcessor | null = null;
  private dragging: {
    x: number;
    y: number;
    startX: number;
    startY: number;
    moved: boolean;
    id: number;
    mode: 'rotate' | 'pan' | 'handle';
    handleId?: string;
  } | null = null;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private selectedTarget: NetworkInspectionTarget | null = null;
  private onInspectTargetSelect: ((target: NetworkInspectionTarget | null) => void) | null = null;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(PALETTE.background);
    this.renderer.domElement.classList.add('viewport-canvas');
    container.appendChild(this.renderer.domElement);

    this.dynamicGrid = new DynamicCadGrid();
    this.grid = this.dynamicGrid.root;
    this.scene.add(this.grid);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();

    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointercancel', this.onPointerUp);
    canvas.addEventListener('pointerleave', this.onPointerLeave);
    canvas.addEventListener('wheel', this.onWheel, { passive: false });
    canvas.addEventListener('contextmenu', this.onContextMenu);
  }

  /** Mount an isolated `VisualizationScene`, disposing and detaching any previous scene. */
  mountScene(view: VisualizationSceneHandle | null): void {
    if (this.mounted && this.mounted !== view) {
      this.mounted.dispose();
      this.scene.remove(this.mounted.root);
      this.mounted.root.removeFromParent();
    }
    this.mounted = view;
    this.network =
      view instanceof NetworkView
        ? view
        : view instanceof CompositePipelineScene
          ? view.getNetworkView()
          : null;
    if (this.selectedTarget !== null) {
      this.selectedTarget = null;
      this.onInspectTargetSelect?.(null);
    }
    if (view) {
      view.setOption?.('links', this.options.links);
      view.setOption?.('pulses', this.options.pulses);
      view.setOption?.('manifold', this.options.manifold);
      view.setOption?.('manifoldSpread', this.options.manifoldSpread);
      this.scene.add(view.root);
      this.syncDynamicBounds();
    } else {
      this.dynamicGrid.reset();
    }
  }

  /** Syncs `DynamicCadGrid` and `CameraRig` pan limits to the mounted scene's live bounds. */
  syncDynamicBounds(): void {
    const bounds = this.mounted?.getBounds?.();
    if (bounds) {
      this.dynamicGrid.fitBounds(bounds);
      this.rig.setPanBounds(bounds);
    } else {
      this.dynamicGrid.reset();
    }
  }

  focusSlotX(x: number, zoom?: number): void {
    this.rig.focusX(x, zoom);
  }

  /** Smoothly centers the camera target on a 3D world point with optional zoom. */
  focusPoint(x: number, y: number, z: number, zoom?: number): void {
    this.rig.focusX(x, zoom, y, z);
  }

  /** Frames an X span of the mounted scene (defaults to its full bounds). */
  frameSpanX(
    minX?: number,
    maxX?: number,
    maxZoom = 1,
    visibleFraction?: number,
    targetY?: number,
    targetZ?: number,
  ): void {
    const bounds = this.mounted?.getBounds?.();
    const lo = minX ?? bounds?.minX;
    const hi = maxX ?? bounds?.maxX;
    if (lo === undefined || hi === undefined) return;
    this.rig.frameSpanX(lo, hi, maxZoom, visibleFraction, targetY, targetZ);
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

  setStepInterval(seconds: number): void {
    this.network?.setStepDuration(seconds);
  }

  triggerStagedStep(durationSec = 3.0): void {
    this.network?.requestStagedStep(durationSec);
  }

  setOnInspectTargetSelect(listener: ((target: NetworkInspectionTarget | null) => void) | null): void {
    this.onInspectTargetSelect = listener;
  }

  setSelectedTarget(target: NetworkInspectionTarget | null): void {
    this.selectedTarget = target;
    this.network?.setSelectedTarget(target);
  }

  setOnEmbeddingRowSelect(listener: ((row: number | null) => void) | null): void {
    this.setOnInspectTargetSelect(
      listener
        ? (target) => listener(target?.kind === 'embedding' ? target.index : null)
        : null,
    );
  }

  setSelectedEmbeddingRow(row: number | null): void {
    this.setSelectedTarget(row !== null ? { kind: 'embedding', index: row } : null);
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
    if (key === 'manifold' || key === 'manifoldSpread') {
      this.syncDynamicBounds();
    }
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
    if (this.mounted?.getBounds) {
      this.syncDynamicBounds();
    }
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
    canvas.removeEventListener('pointerleave', this.onPointerLeave);
    canvas.removeEventListener('wheel', this.onWheel);
    canvas.removeEventListener('contextmenu', this.onContextMenu);
    this.syncPostProcessor(false);
    if (this.mounted) {
      this.mounted.dispose();
      this.scene.remove(this.mounted.root);
      this.mounted.root.removeFromParent();
      this.mounted = null;
    }
    this.network = null;
    this.dynamicGrid.dispose();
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

  private updateRayFromClient(clientX: number, clientY: number): boolean {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    this.pointerNdc.set(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointerNdc, this.rig.camera);
    return true;
  }

  private pickTargetAtClient(clientX: number, clientY: number): NetworkInspectionTarget | null {
    if (!this.network || !this.updateRayFromClient(clientX, clientY)) return null;
    return this.network.pickTarget(this.raycaster.ray);
  }

  private pickHandleAtClient(clientX: number, clientY: number): string | null {
    if (!this.mounted?.pickHandle || !this.updateRayFromClient(clientX, clientY)) return null;
    return this.mounted.pickHandle(this.raycaster.ray);
  }

  private pickInspectableAtClient(clientX: number, clientY: number): string | null {
    if (!this.mounted?.pickInspectable || !this.updateRayFromClient(clientX, clientY)) return null;
    return this.mounted.pickInspectable(this.raycaster.ray);
  }

  private readonly onPointerDown = (e: PointerEvent): void => {
    if (e.button === 0 && !e.shiftKey) {
      const handleId = this.pickHandleAtClient(e.clientX, e.clientY);
      if (handleId !== null) {
        e.preventDefault();
        this.dragging = {
          x: e.clientX,
          y: e.clientY,
          startX: e.clientX,
          startY: e.clientY,
          moved: false,
          id: e.pointerId,
          mode: 'handle',
          handleId,
        };
        this.renderer.domElement.setPointerCapture(e.pointerId);
        this.renderer.domElement.style.cursor = 'grabbing';
        return;
      }
    }
    const mode: 'rotate' | 'pan' =
      e.button === 1 || e.button === 2 || e.shiftKey ? 'pan' : 'rotate';
    if (mode === 'pan') e.preventDefault();
    this.dragging = {
      x: e.clientX,
      y: e.clientY,
      startX: e.clientX,
      startY: e.clientY,
      moved: false,
      id: e.pointerId,
      mode,
    };
    this.renderer.domElement.setPointerCapture(e.pointerId);
  };

  private readonly onPointerMove = (e: PointerEvent): void => {
    if (this.dragging && this.dragging.id === e.pointerId) {
      if (this.dragging.mode === 'handle' && this.dragging.handleId) {
        this.dragging.moved = true;
        this.dragging.x = e.clientX;
        this.dragging.y = e.clientY;
        if (this.updateRayFromClient(e.clientX, e.clientY)) {
          this.mounted?.dragHandle?.(this.dragging.handleId, this.raycaster.ray);
        }
        this.renderer.domElement.style.cursor = 'grabbing';
        return;
      }
      if (
        !this.dragging.moved &&
        Math.hypot(e.clientX - this.dragging.startX, e.clientY - this.dragging.startY) > 4
      ) {
        this.dragging.moved = true;
        this.mounted?.onInspectableHover?.(null, e.clientX, e.clientY);
      }
      if (!this.dragging.moved) return;
      const dx = e.clientX - this.dragging.x;
      const dy = e.clientY - this.dragging.y;
      this.dragging.x = e.clientX;
      this.dragging.y = e.clientY;
      if (this.dragging.mode === 'pan') {
        const rect = this.renderer.domElement.getBoundingClientRect();
        this.rig.pan(
          dx,
          dy,
          rect.width || this.container.clientWidth || 1,
          rect.height || this.container.clientHeight || 1,
        );
        this.renderer.domElement.style.cursor = 'grabbing';
      } else {
        this.rig.rotate(-dx * 0.006, dy * 0.006);
      }
      return;
    }
    if (this.dragging) return;
    const hoveredHandle = this.pickHandleAtClient(e.clientX, e.clientY);
    this.mounted?.setHoveredHandle?.(hoveredHandle);
    if (hoveredHandle !== null) {
      this.mounted?.onInspectableHover?.(null, e.clientX, e.clientY);
      this.network?.setHoveredTarget(null);
      this.renderer.domElement.style.cursor = 'grab';
      return;
    }
    if (this.mounted?.pickInspectable) {
      const inspectId = this.pickInspectableAtClient(e.clientX, e.clientY);
      this.mounted.onInspectableHover?.(inspectId, e.clientX, e.clientY);
      if (inspectId !== null) {
        this.network?.setHoveredTarget(null);
        this.renderer.domElement.style.cursor = 'pointer';
        return;
      }
    }
    const hit = this.pickTargetAtClient(e.clientX, e.clientY);
    this.network?.setHoveredTarget(hit);
    this.renderer.domElement.style.cursor = hit !== null ? 'pointer' : '';
  };

  private readonly onPointerUp = (e: PointerEvent): void => {
    if (!this.dragging || this.dragging.id !== e.pointerId) return;
    if (this.dragging.mode === 'handle') {
      const handleId = this.dragging.handleId;
      this.dragging = null;
      if (handleId) this.mounted?.endDragHandle?.(handleId);
      const hoveredHandle = this.pickHandleAtClient(e.clientX, e.clientY);
      this.mounted?.setHoveredHandle?.(hoveredHandle);
      this.renderer.domElement.style.cursor = hoveredHandle !== null ? 'grab' : '';
      return;
    }
    const wasClick =
      this.dragging.mode === 'rotate' && !this.dragging.moved && e.type === 'pointerup' && e.button === 0;
    this.dragging = null;
    this.renderer.domElement.style.cursor = '';
    if (!wasClick) return;
    if (this.mounted?.pickInspectable) {
      const inspectId = this.pickInspectableAtClient(e.clientX, e.clientY);
      this.mounted.onInspectableClick?.(inspectId, e.clientX, e.clientY);
    }
    const hit = this.pickTargetAtClient(e.clientX, e.clientY);
    const same =
      hit !== null &&
      this.selectedTarget !== null &&
      hit.kind === this.selectedTarget.kind &&
      hit.index === this.selectedTarget.index;
    const next = hit !== null ? (same ? null : hit) : null;
    const unchanged =
      (next === null && this.selectedTarget === null) ||
      (next !== null &&
        this.selectedTarget !== null &&
        next.kind === this.selectedTarget.kind &&
        next.index === this.selectedTarget.index);
    if (!unchanged) {
      this.setSelectedTarget(next);
      this.onInspectTargetSelect?.(next);
    }
  };

  private readonly onPointerLeave = (): void => {
    this.mounted?.setHoveredHandle?.(null);
    this.mounted?.onInspectableHover?.(null, 0, 0);
    this.network?.setHoveredTarget(null);
    this.renderer.domElement.style.cursor = '';
  };

  private readonly onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    this.rig.zoomBy(Math.exp(-e.deltaY * 0.001));
  };

  private readonly onContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };
}
