import { describe, expect, it } from 'vitest';
import { Trainer } from '../model/trainer';
import { BanditGaugeView } from './banditGaugeView';
import { NetworkView } from './networkView';
import { CompositePipelineScene } from './pipelineScene';
import { LossSurfaceView } from './lossSurfaceView';
import { collectGpuResources } from './testHelpers';

describe('CompositePipelineScene (Wave 2)', () => {
  it('hot-swaps sidecar fixtures linearly along X, reflows on expansion, and disposes cleanly', () => {
    const trainer = new Trainer({ seed: 7 });
    const core = new NetworkView(trainer.topology());
    const pipeline = new CompositePipelineScene(core);

    expect(pipeline.getNetworkView()).toBe(core);
    const baseBounds = pipeline.getBounds();

    // Mount Optimizer and Bandit sidecar fixtures
    const optView = new LossSurfaceView();
    const banditView = new BanditGaugeView();
    pipeline.mountSlot('optimizer', optView);
    pipeline.mountSlot('policy', banditView);
    pipeline.update(0.5);

    const expandedBounds = pipeline.getBounds();
    expect(expandedBounds.maxX).toBeGreaterThan(baseBounds.maxX);
    expect(pipeline.getSlotCenterX('policy')!).toBeGreaterThan(pipeline.getSlotCenterX('optimizer')!);

    // Slot spans are ordered along the rail and never overlap (used for camera framing)
    expect(pipeline.getMountedSlotIds()).toEqual(['core', 'optimizer', 'policy']);
    const coreSpan = pipeline.getSlotSpanX('core')!;
    const optSpan = pipeline.getSlotSpanX('optimizer')!;
    const policySpan = pipeline.getSlotSpanX('policy')!;
    expect(optSpan.minX).toBeGreaterThanOrEqual(coreSpan.maxX);
    expect(policySpan.minX).toBeGreaterThanOrEqual(optSpan.maxX);
    expect(pipeline.getSlotSpanX('probe')).toBeNull();

    // Expanding optimizer slot pushes policy slot further right (wider berth)
    const policyBefore = pipeline.getSlotCenterX('policy')!;
    pipeline.setSlotExpanded('optimizer', true);
    for (let i = 0; i < 30; i++) pipeline.update(0.1);
    expect(pipeline.getSlotCenterX('policy')!).toBeGreaterThan(policyBefore);

    // Unmounting sidecars releases them cleanly and shrinks bounds back
    const resourcesWithSidecars = collectGpuResources(pipeline.root);
    pipeline.mountSlot('optimizer', null);
    pipeline.mountSlot('policy', null);
    const resourcesCoreOnly = collectGpuResources(pipeline.root);
    expect(resourcesCoreOnly.geometries.size).toBeLessThan(resourcesWithSidecars.geometries.size);

    pipeline.dispose();
    expect(pipeline.root.children).toHaveLength(0);
  });
});
