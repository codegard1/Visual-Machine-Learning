import type { FixtureFootprint, PipelineBounds } from './types';

export interface PipelineLayoutSlotInput {
  readonly id: string;
  readonly footprint: FixtureFootprint;
  /** Optional custom gap after this slot (defaults to `defaultGap`). */
  readonly gapAfter?: number;
}

export interface PipelineSlotPlacement {
  readonly id: string;
  readonly centerX: number;
  readonly minX: number;
  readonly maxX: number;
  readonly effectiveWidthX: number;
  readonly effectiveDepthZ: number;
  readonly effectiveHeightY: number;
}

export interface PipelineLayoutResult {
  readonly placements: readonly PipelineSlotPlacement[];
  readonly byId: ReadonlyMap<string, PipelineSlotPlacement>;
  readonly bounds: PipelineBounds;
}

const DEFAULT_SLOT_GAP = 2.4;

/**
 * Pure 1D linear layout engine for arranging pipeline stages strictly along the X axis
 * (`Z = 0`) so that each stage can be viewed in isolation from the `FRONT` elevation
 * (`azimuth = 0°`) without overlapping.
 *
 * When any slot expands (`footprint.expansion > 1`), its effective X/Z width increases
 * and adjacent slots automatically shift outward to give it wider berth.
 */
export function computeLinearPipelineLayout(
  slots: readonly PipelineLayoutSlotInput[],
  options: { readonly defaultGap?: number; readonly centerAroundZero?: boolean } = {},
): PipelineLayoutResult {
  const defaultGap = options.defaultGap ?? DEFAULT_SLOT_GAP;
  const centerAroundZero = options.centerAroundZero ?? true;

  if (slots.length === 0) {
    return {
      placements: [],
      byId: new Map(),
      bounds: { minX: -5, maxX: 5, minZ: -5, maxZ: 5, maxY: 6 },
    };
  }

  const rawPlacements: PipelineSlotPlacement[] = [];
  let cursorX = 0;

  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i];
    const expansion = Math.max(1, slot.footprint.expansion ?? 1);
    const effectiveWidthX = Math.max(0.5, slot.footprint.widthX * expansion);
    const effectiveDepthZ = Math.max(0.5, slot.footprint.depthZ * expansion);
    const effectiveHeightY = Math.max(0.5, slot.footprint.heightY);

    const minX = cursorX;
    const maxX = cursorX + effectiveWidthX;
    const centerX = (minX + maxX) / 2;

    rawPlacements.push({
      id: slot.id,
      centerX,
      minX,
      maxX,
      effectiveWidthX,
      effectiveDepthZ,
      effectiveHeightY,
    });

    if (i < slots.length - 1) {
      const gap = slot.gapAfter ?? defaultGap;
      cursorX = maxX + gap;
    } else {
      cursorX = maxX;
    }
  }

  const totalSpanX = cursorX;
  const shiftX = centerAroundZero ? -totalSpanX / 2 : 0;

  let minX = Infinity;
  let maxX = -Infinity;
  let maxHalfZ = 2;
  let maxY = 4;

  const placements: PipelineSlotPlacement[] = [];
  const byId = new Map<string, PipelineSlotPlacement>();

  for (const p of rawPlacements) {
    const shifted: PipelineSlotPlacement = {
      ...p,
      centerX: p.centerX + shiftX,
      minX: p.minX + shiftX,
      maxX: p.maxX + shiftX,
    };
    placements.push(shifted);
    byId.set(shifted.id, shifted);
    if (shifted.minX < minX) minX = shifted.minX;
    if (shifted.maxX > maxX) maxX = shifted.maxX;
    maxHalfZ = Math.max(maxHalfZ, shifted.effectiveDepthZ / 2);
    maxY = Math.max(maxY, shifted.effectiveHeightY);
  }

  return {
    placements,
    byId,
    bounds: {
      minX,
      maxX,
      minZ: -maxHalfZ,
      maxZ: maxHalfZ,
      maxY,
    },
  };
}
