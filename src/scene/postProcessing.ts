import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';

/** Subtle CRT scanlines + edge vignette shader for the 1980s CAD workstation. */
export const CRTScanlineShader = {
  name: 'CRTScanlineShader',
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uResolution: { value: new THREE.Vector2(1280, 720) },
    uScanlineIntensity: { value: 0.1 },
    uVignette: { value: 0.16 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform vec2 uResolution;
    uniform float uScanlineIntensity;
    uniform float uVignette;
    varying vec2 vUv;

    void main() {
      vec4 texel = texture2D(tDiffuse, vUv);
      float scan = sin(vUv.y * uResolution.y * 3.14159265) * 0.5 + 0.5;
      float scanMask = 1.0 - uScanlineIntensity * (1.0 - scan);
      vec2 centered = vUv - 0.5;
      float vignette = 1.0 - dot(centered, centered) * uVignette * 2.0;
      gl_FragColor = vec4(texel.rgb * scanMask * clamp(vignette, 0.72, 1.0), texel.a);
    }
  `,
};

/**
 * Optional EffectComposer chain (`RenderPass -> UnrealBloomPass -> CRTScanline -> OutputPass`).
 * Lazily created when post-processing is enabled and completely disposed when toggled off.
 */
export class CadPostProcessor {
  readonly composer: EffectComposer;
  private readonly renderPass: RenderPass;
  private readonly bloomPass: UnrealBloomPass;
  private readonly crtPass: ShaderPass;
  private readonly outputPass: OutputPass;

  constructor(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera,
    width: number,
    height: number,
  ) {
    const safeW = Math.max(1, width);
    const safeH = Math.max(1, height);

    this.composer = new EffectComposer(renderer);
    this.renderPass = new RenderPass(scene, camera);
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(safeW, safeH), 0.4125, 0.35, 0.22);
    this.crtPass = new ShaderPass(CRTScanlineShader);
    this.outputPass = new OutputPass();

    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(this.crtPass);
    this.composer.addPass(this.outputPass);

    this.setSize(safeW, safeH, renderer.getPixelRatio());
  }

  setSize(width: number, height: number, pixelRatio = 1): void {
    const safeW = Math.max(1, width);
    const safeH = Math.max(1, height);
    this.composer.setPixelRatio(pixelRatio);
    this.composer.setSize(safeW, safeH);
    this.bloomPass.setSize(safeW, safeH);
    const res = this.crtPass.uniforms.uResolution?.value as THREE.Vector2 | undefined;
    res?.set(safeW * pixelRatio, safeH * pixelRatio);
  }

  render(): void {
    this.composer.render();
  }

  dispose(): void {
    this.renderPass.dispose();
    this.bloomPass.dispose();
    this.crtPass.dispose();
    this.outputPass.dispose();
    this.composer.dispose();
  }
}
