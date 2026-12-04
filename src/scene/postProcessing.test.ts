import * as THREE from 'three';
import { describe, expect, it, vi } from 'vitest';
import { CadPostProcessor, CRTScanlineShader } from './postProcessing';

function createStubRenderer() {
  return {
    getPixelRatio: () => 2,
    getSize: (target: THREE.Vector2) => target.set(640, 360),
    getDrawingBufferSize: (target: THREE.Vector2) => target.set(1280, 720),
    getRenderTarget: () => null,
    setRenderTarget: () => {},
    clear: () => {},
    render: () => {},
    toneMapping: THREE.NoToneMapping,
    outputColorSpace: THREE.SRGBColorSpace,
    capabilities: { isWebGL2: true, maxSamples: 4 },
  } as unknown as THREE.WebGLRenderer;
}

describe('CadPostProcessor (#28)', () => {
  it('defines CRTScanlineShader uniforms and GLSL shaders', () => {
    expect(CRTScanlineShader.name).toBe('CRTScanlineShader');
    expect(CRTScanlineShader.uniforms.uScanlineIntensity.value).toBeGreaterThan(0);
    expect(CRTScanlineShader.uniforms.uVignette.value).toBeGreaterThan(0);
    expect(CRTScanlineShader.fragmentShader).toContain('uScanlineIntensity');
    expect(CRTScanlineShader.fragmentShader).toContain('uVignette');
  });

  it('constructs, resizes, renders, and disposes all passes and render targets cleanly', () => {
    const renderer = createStubRenderer();
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);

    const processor = new CadPostProcessor(renderer, scene, camera, 640, 360);
    expect(processor.composer.passes).toHaveLength(4);

    const composerDispose = vi.spyOn(processor.composer, 'dispose');
    const passDisposes = processor.composer.passes.map((pass) =>
      vi.spyOn(pass, 'dispose'),
    );

    processor.setSize(1280, 720, 2);
    const crtPass = processor.composer.passes[2] as unknown as {
      uniforms: { uResolution: { value: THREE.Vector2 } };
    };
    expect(crtPass.uniforms.uResolution.value.x).toBe(2560);
    expect(crtPass.uniforms.uResolution.value.y).toBe(1440);

    processor.dispose();
    expect(composerDispose).toHaveBeenCalledTimes(1);
    for (const spy of passDisposes) {
      expect(spy).toHaveBeenCalledTimes(1);
    }
  });
});
