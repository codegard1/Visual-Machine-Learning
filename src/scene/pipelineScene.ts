import * as THREE from 'three';
import { AttentionArcView } from './attentionArcView';
import { disposeObject } from './dispose';
import { NetworkView } from './networkView';
import { PALETTE } from './palette';
import { computeLinearPipelineLayout, type PipelineLayoutSlotInput } from './pipelineLayout';
import { SoftmaxOutputView } from './softmaxOutputView';
import { createTextSprite } from './textSprite';
import type { VisualizationKind } from '../telemetry/types';
import type {
  FixtureFootprint,
  PipelineBounds,
  ViewOptions,
  VisualizationSceneHandle,
} from './types';

export type PipelineSlotId = 'corpus' | 'core' | 'output' | 'probe' | 'optimizer' | 'policy';

/** Rail order. `corpus` stands upstream of the core; sidecars follow the output. */
const SLOT_ORDER: readonly PipelineSlotId[] = ['corpus', 'core', 'output', 'probe', 'optimizer', 'policy'];
const DEFAULT_SIDE_SCALE = 0.62;

interface MountedSlot {
  readonly id: PipelineSlotId;
  readonly mount: THREE.Group;
  readonly fixture: VisualizationSceneHandle;
  readonly baseScale: number;
  expanded: boolean;
  targetX: number;
  currentX: number;
  lastFootprintKey: string;
}

/**
 * Composable linear 3D pipeline scene implementing `VisualizationSceneHandle`.
 *
 * Hosts a primary `core` fixture (`NetworkView` or Wave 3 architecture) plus optional
 * lazily-mounted sidecar slots (`probe`, `optimizer`, `policy`) arranged linearly along
 * the X axis (`Z = 0`) so each stage can be viewed in isolation from `FRONT` (`azimuth = 0°`).
 *
 * Automatically reflows adjacent slots (wider berth) whenever a fixture expands or
 * changes footprint, and reports aggregate `PipelineBounds` to `DynamicCadGrid`.
 */
export class CompositePipelineScene implements VisualizationSceneHandle {
  readonly kind: VisualizationKind;
  readonly root = new THREE.Group();
  private readonly slots = new Map<PipelineSlotId, MountedSlot>();
  private readonly railLine: THREE.LineSegments;
  private readonly railPosAttr: THREE.BufferAttribute;
  private readonly lmBridgeGroup = new THREE.Group();
  private lmBridgeLines: THREE.LineSegments | null = null;
  private lmBridgePosAttr: THREE.BufferAttribute | null = null;
  private lmBridgeColAttr: THREE.BufferAttribute | null = null;
  private lmBridgeLabel: THREE.Sprite | null = null;
  private linksVisible = true;
  private currentBounds: PipelineBounds = { minX: -8, maxX: 8, minZ: -5, maxZ: 5, maxY: 6 };

  constructor(coreFixture: VisualizationSceneHandle) {
    this.kind = coreFixture.kind;
    this.root.name = 'composite-pipeline-scene';

    const railGeom = new THREE.BufferGeometry();
    this.railPosAttr = new THREE.BufferAttribute(new Float32Array(SLOT_ORDER.length * 6), 3);
    this.railPosAttr.setUsage(THREE.DynamicDrawUsage);
    railGeom.setAttribute('position', this.railPosAttr);
    railGeom.setDrawRange(0, 0);
    this.railLine = new THREE.LineSegments(
      railGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.55 }),
    );
    this.root.add(this.railLine);
    this.lmBridgeGroup.name = 'lm-head-bridge';
    this.root.add(this.lmBridgeGroup);

    this.mountSlot('core', coreFixture, 1.0);
    this.reflow(true);
  }

  /** Returns the underlying `NetworkView` if the core slot is a `NetworkView`. */
  getNetworkView(): NetworkView | null {
    const core = this.slots.get('core')?.fixture;
    return core instanceof NetworkView ? core : null;
  }

  /** Returns the fixture currently mounted in `slotId`, if any. */
  getSlotFixture(slotId: PipelineSlotId): VisualizationSceneHandle | null {
    return this.slots.get(slotId)?.fixture ?? null;
  }

  /** Returns the current world-space X center of a mounted slot (for camera focusing). */
  getSlotCenterX(slotId: PipelineSlotId): number | null {
    return this.slots.get(slotId)?.currentX ?? null;
  }

  /** Returns the settled world-space X extent of a mounted slot (for camera framing). */
  getSlotSpanX(slotId: PipelineSlotId): { readonly minX: number; readonly maxX: number } | null {
    const slot = this.slots.get(slotId);
    if (!slot) return null;
    const scale = slot.fixture.root.scale.x;
    const local = slot.fixture.getBounds?.();
    if (local) {
      return { minX: slot.targetX + local.minX * scale, maxX: slot.targetX + local.maxX * scale };
    }
    const half = this.readSlotFootprint(slot).widthX / 2;
    return { minX: slot.targetX - half, maxX: slot.targetX + half };
  }

  /** IDs of every slot that currently has a fixture mounted. */
  getMountedSlotIds(): PipelineSlotId[] {
    return SLOT_ORDER.filter((id) => this.slots.has(id));
  }

  /**
   * Mounts or replaces a single slot fixture without tearing down other slots.
   * Passing `null` unmounts and disposes the slot's GPU resources immediately.
   */
  mountSlot(
    slotId: PipelineSlotId,
    fixture: VisualizationSceneHandle | null,
    baseScale = slotId === 'core' ? 1.0 : DEFAULT_SIDE_SCALE,
  ): void {
    const existing = this.slots.get(slotId);
    if (existing) {
      if (existing.fixture === fixture) return;
      existing.fixture.dispose();
      existing.mount.removeFromParent();
      this.slots.delete(slotId);
    }

    if (fixture) {
      const mount = new THREE.Group();
      mount.name = `pipeline-slot-${slotId}`;
      fixture.root.scale.setScalar(baseScale);
      mount.add(fixture.root);
      this.root.add(mount);
      this.slots.set(slotId, {
        id: slotId,
        mount,
        fixture,
        baseScale,
        expanded: false,
        targetX: 0,
        currentX: 0,
        lastFootprintKey: '',
      });
    }

    this.reflow(true);
  }

  /** Toggles wider-berth expansion on a mounted sidecar slot and smoothly reflows neighbors. */
  setSlotExpanded(slotId: PipelineSlotId, expanded: boolean): void {
    const slot = this.slots.get(slotId);
    if (!slot || slot.expanded === expanded) return;
    slot.expanded = expanded;
    slot.fixture.setExpanded?.(expanded);
    const scale = expanded ? Math.min(1.15, slot.baseScale * 1.45) : slot.baseScale;
    slot.fixture.root.scale.setScalar(scale);
    this.reflow(false);
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.linksVisible = Boolean(value);
      this.lmBridgeGroup.visible = this.linksVisible;
    }
    for (const slot of this.slots.values()) {
      slot.fixture.setOption?.(key, value);
    }
    if (key === 'manifold' || key === 'manifoldSpread') {
      this.reflow(false);
    }
  }

  clearTransient(): void {
    for (const slot of this.slots.values()) {
      slot.fixture.clearTransient?.();
    }
  }

  getBounds(): PipelineBounds {
    return this.currentBounds;
  }

  update(dt: number): void {
    let footprintsChanged = false;
    for (const slot of this.slots.values()) {
      slot.fixture.update(dt);
      const fp = this.readSlotFootprint(slot);
      const key = `${fp.widthX.toFixed(2)}:${fp.depthZ.toFixed(2)}:${fp.heightY.toFixed(2)}:${(fp.expansion ?? 1).toFixed(2)}`;
      if (key !== slot.lastFootprintKey) {
        slot.lastFootprintKey = key;
        footprintsChanged = true;
      }
    }

    if (footprintsChanged) {
      this.reflow(false);
    }

    const k = 1 - Math.exp(-Math.max(0.001, dt) * 10);
    let moved = false;
    for (const slot of this.slots.values()) {
      if (Math.abs(slot.targetX - slot.currentX) > 1e-4) {
        slot.currentX += (slot.targetX - slot.currentX) * k;
        if (Math.abs(slot.targetX - slot.currentX) < 1e-3) slot.currentX = slot.targetX;
        slot.mount.position.x = slot.currentX;
        moved = true;
      }
    }
    if (moved || footprintsChanged) {
      this.updateRailConnectors();
    }
    this.updateLmHeadBridge();
  }

  dispose(): void {
    for (const slot of this.slots.values()) {
      slot.fixture.dispose();
      slot.mount.removeFromParent();
    }
    this.slots.clear();
    disposeObject(this.lmBridgeGroup);
    this.lmBridgeGroup.clear();
    this.lmBridgeLines = null;
    this.lmBridgePosAttr = null;
    this.lmBridgeColAttr = null;
    this.lmBridgeLabel = null;
    disposeObject(this.railLine);
    this.railLine.removeFromParent();
    this.root.clear();
  }

  private readSlotFootprint(slot: MountedSlot): FixtureFootprint {
    const raw = slot.fixture.getFootprint?.() ?? { widthX: 8, depthZ: 6, heightY: 5 };
    const scale = slot.expanded ? Math.min(1.15, slot.baseScale * 1.45) : slot.baseScale;
    return {
      widthX: raw.widthX * scale,
      depthZ: raw.depthZ * scale,
      heightY: raw.heightY * scale,
      expansion: raw.expansion,
    };
  }

  private reflow(immediate: boolean): void {
    const ordered: MountedSlot[] = [];
    for (const id of SLOT_ORDER) {
      const slot = this.slots.get(id);
      if (slot) ordered.push(slot);
    }
    if (ordered.length === 0) return;

    // Anchor the core slot at its natural center (X = 0) when only core is mounted;
    // when sidecars are mounted, place them linearly to the right of core with clean berth.
    const coreSlot = this.slots.get('core');
    if (coreSlot && ordered.length === 1) {
      coreSlot.targetX = 0;
      if (immediate) {
        coreSlot.currentX = 0;
        coreSlot.mount.position.x = 0;
      }
      this.currentBounds = coreSlot.fixture.getBounds?.() ?? {
        minX: -10,
        maxX: 10,
        minZ: -5,
        maxZ: 5,
        maxY: 6,
      };
      this.updateRailConnectors();
      return;
    }

    const inputs: PipelineLayoutSlotInput[] = ordered.map((slot) => ({
      id: slot.id,
      footprint: this.readSlotFootprint(slot),
      gapAfter: 2.8,
    }));

    const layout = computeLinearPipelineLayout(inputs, {
      defaultGap: 2.8,
      centerAroundZero: false,
    });

    // Shift layout so the core slot's left edge aligns cleanly with its natural bounds
    const corePlacement = layout.byId.get('core');
    const coreBounds = coreSlot?.fixture.getBounds?.();
    const coreAnchorShift =
      corePlacement && coreBounds
        ? (coreBounds.minX + coreBounds.maxX) / 2 - corePlacement.centerX
        : -(layout.bounds.minX + layout.bounds.maxX) / 2;

    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    let maxY = 6;

    for (const slot of ordered) {
      const p = layout.byId.get(slot.id);
      if (!p) continue;
      const nextX = p.centerX + coreAnchorShift;
      // Offset mount so the fixture's local center sits at `nextX`
      const localBounds = slot.fixture.getBounds?.();
      const localCenterX = localBounds ? (localBounds.minX + localBounds.maxX) / 2 : 0;
      const mountTargetX = nextX - localCenterX * (slot.expanded ? Math.min(1.15, slot.baseScale * 1.45) : slot.baseScale);
      slot.targetX = mountTargetX;
      if (immediate) {
        slot.currentX = mountTargetX;
        slot.mount.position.x = mountTargetX;
      }
      minX = Math.min(minX, p.minX + coreAnchorShift);
      maxX = Math.max(maxX, p.maxX + coreAnchorShift);
      minZ = Math.min(minZ, -p.effectiveDepthZ / 2);
      maxZ = Math.max(maxZ, p.effectiveDepthZ / 2);
      maxY = Math.max(maxY, p.effectiveHeightY);
    }

    this.currentBounds = { minX, maxX, minZ, maxZ, maxY };
    this.updateRailConnectors();
  }

  private updateRailConnectors(): void {
    const ordered: MountedSlot[] = [];
    for (const id of SLOT_ORDER) {
      const slot = this.slots.get(id);
      if (slot) ordered.push(slot);
    }
    if (ordered.length < 2) {
      this.railLine.geometry.setDrawRange(0, 0);
      return;
    }

    const arr = this.railPosAttr.array as Float32Array;
    let seg = 0;
    for (let i = 0; i < ordered.length - 1; i++) {
      const a = ordered[i];
      const b = ordered[i + 1];
      const fpA = this.readSlotFootprint(a);
      const fpB = this.readSlotFootprint(b);
      const x1 = a.currentX + fpA.widthX * 0.45;
      const x2 = b.currentX - fpB.widthX * 0.45;
      if (x2 > x1) {
        const o = seg * 6;
        arr[o] = x1;
        arr[o + 1] = 0.04;
        arr[o + 2] = 0;
        arr[o + 3] = x2;
        arr[o + 4] = 0.04;
        arr[o + 5] = 0;
        seg++;
      }
    }
    this.railPosAttr.needsUpdate = true;
    this.railLine.geometry.setDrawRange(0, seg * 2);
    this.updateLmHeadBridge();
  }

  /**
   * Renders weighted LM-head (`W_lm`) fan-out projection lines from `AttentionArcView`'s
   * `CONCAT + FFN` collector block directly into every node of the downstream `SoftmaxOutputView`.
   */
  private updateLmHeadBridge(): void {
    const coreSlot = this.slots.get('core');
    const outSlot = this.slots.get('output');
    if (
      !coreSlot ||
      !outSlot ||
      !(coreSlot.fixture instanceof AttentionArcView) ||
      !(outSlot.fixture instanceof SoftmaxOutputView)
    ) {
      if (this.lmBridgeLines) {
        disposeObject(this.lmBridgeGroup);
        this.lmBridgeGroup.clear();
        this.lmBridgeLines = null;
        this.lmBridgePosAttr = null;
        this.lmBridgeColAttr = null;
        this.lmBridgeLabel = null;
      }
      return;
    }

    const nodePositions = outSlot.fixture.getLocalNodePositions();
    const probs = outSlot.fixture.getTargetProbabilities();
    const nodeCount = Math.floor(nodePositions.length / 3);
    if (nodeCount === 0) return;

    if (!this.lmBridgeLines || (this.lmBridgePosAttr?.count ?? 0) !== nodeCount * 2) {
      disposeObject(this.lmBridgeGroup);
      this.lmBridgeGroup.clear();
      const geom = new THREE.BufferGeometry();
      this.lmBridgePosAttr = new THREE.BufferAttribute(new Float32Array(nodeCount * 6), 3);
      this.lmBridgeColAttr = new THREE.BufferAttribute(new Float32Array(nodeCount * 6), 3);
      this.lmBridgePosAttr.setUsage(THREE.DynamicDrawUsage);
      this.lmBridgeColAttr.setUsage(THREE.DynamicDrawUsage);
      geom.setAttribute('position', this.lmBridgePosAttr);
      geom.setAttribute('color', this.lmBridgeColAttr);
      this.lmBridgeLines = new THREE.LineSegments(
        geom,
        new THREE.LineBasicMaterial({
          vertexColors: true,
          transparent: true,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      this.lmBridgeLabel = createTextSprite('W_lm PROJECTION', PALETTE.amber, 0.22);
      this.lmBridgeGroup.add(this.lmBridgeLines, this.lmBridgeLabel);
      this.lmBridgeGroup.visible = this.linksVisible;
    }

    const anchor = coreSlot.fixture.getCollectorAnchorLocal();
    const coreScale = coreSlot.fixture.root.scale.x;
    const outScale = outSlot.fixture.root.scale.x;
    const srcX = coreSlot.currentX + anchor.x * coreScale;
    const srcY = anchor.y * coreScale;
    const srcZ = anchor.z * coreScale;

    const posArr = this.lmBridgePosAttr!.array as Float32Array;
    const colArr = this.lmBridgeColAttr!.array as Float32Array;
    const tmpCol = new THREE.Color();

    for (let i = 0; i < nodeCount; i++) {
      const dstX = outSlot.currentX + nodePositions[i * 3] * outScale;
      const dstY = nodePositions[i * 3 + 1] * outScale;
      const dstZ = nodePositions[i * 3 + 2] * outScale;

      const o = i * 6;
      posArr[o] = srcX;
      posArr[o + 1] = srcY;
      posArr[o + 2] = srcZ;
      posArr[o + 3] = dstX;
      posArr[o + 4] = dstY;
      posArr[o + 5] = dstZ;

      const p = probs[i] ?? 0;
      const intensity = 0.14 + 0.86 * Math.min(1, p * 2.5);
      tmpCol.copy(PALETTE.phosphor).lerp(PALETTE.amber, Math.min(1, p * 2.5));
      colArr[o] = PALETTE.phosphor.r * intensity;
      colArr[o + 1] = PALETTE.phosphor.g * intensity;
      colArr[o + 2] = PALETTE.phosphor.b * intensity;
      colArr[o + 3] = tmpCol.r * intensity;
      colArr[o + 4] = tmpCol.g * intensity;
      colArr[o + 5] = tmpCol.b * intensity;
    }

    this.lmBridgePosAttr!.needsUpdate = true;
    this.lmBridgeColAttr!.needsUpdate = true;
    if (this.lmBridgeLabel) {
      this.lmBridgeLabel.position.set((srcX + outSlot.currentX) * 0.5, srcY + 1.0, 0);
    }
  }
}
