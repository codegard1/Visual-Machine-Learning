import type { ViewPreset, VisualizationSceneHandle } from '../../scene';
import type {
  ChapterHost,
  ChapterModule,
  ChapterTelemetry,
  FocusPoint,
  LiveHint,
} from '../chapterModule';
import type { BackpropPassMode, DeepActivation, FoldActivation } from '../types';
import { CHAPTER_03_BEATS } from './backpropBeats';
import {
  BackpropEngine,
  formatBackpropInspectPopup,
  XOR_SAMPLES,
  type BackpropEdgeId,
  type BackpropPayload,
} from './backpropEngine';
import { BackpropView } from './backpropView';

const BACKPROP_STEP_INTERVAL_SEC = 0.09;

interface DeepPreset {
  readonly deepActivation: DeepActivation;
  readonly deepWeightScale: number;
}

/** One-click deep-chain scenarios offered on the skip and pre-norm beats. */
const DEEP_PRESETS: ReadonlyMap<string, DeepPreset> = new Map<string, DeepPreset>([
  ['sigmoid-1', { deepActivation: 'sigmoid', deepWeightScale: 1.0 }],
  ['tanh-tiny', { deepActivation: 'tanh', deepWeightScale: 0.55 }],
  ['tanh-bal', { deepActivation: 'tanh', deepWeightScale: 1.12 }],
  ['relu-1', { deepActivation: 'relu', deepWeightScale: 1.0 }],
  ['relu-wide', { deepActivation: 'relu', deepWeightScale: 1.65 }],
]);

/** Chapter 03 (`DWG-003`): backpropagation, the chain rule, and deep-chain gradients. */
export class BackpropChapter implements ChapterModule {
  readonly id = '03';
  readonly beats = CHAPTER_03_BEATS;

  private readonly host: ChapterHost;
  private readonly engine: BackpropEngine;
  private view: BackpropView | null = null;
  private snapshot: BackpropPayload;

  constructor(host: ChapterHost) {
    this.host = host;
    this.engine = new BackpropEngine();
    this.snapshot = this.engine.snapshot();
  }

  get active(): boolean {
    return this.host.activeChapterId === this.id;
  }

  get step(): number {
    return this.engine.step;
  }

  get accuracy(): number {
    return this.snapshot.batchAccuracy;
  }

  get errorCount(): number {
    return this.snapshot.errorCount;
  }

  get loss(): number {
    return this.engine.mode === 'xor-batch' ? this.snapshot.batchLoss : this.snapshot.loss;
  }

  get activation(): FoldActivation {
    return this.engine.activation;
  }

  get learningRate(): number {
    return this.engine.learningRate;
  }

  get selectedSample(): number {
    return this.engine.selectedSample;
  }

  get passMode(): BackpropPassMode {
    return this.engine.passMode;
  }

  get saturationDrive(): number {
    return this.engine.saturationDrive;
  }

  get deepActivation(): DeepActivation {
    return this.engine.deepActivation;
  }

  get deepWeightScale(): number {
    return this.engine.deepWeightScale;
  }

  get skipConnections(): boolean {
    return this.engine.skipConnections;
  }

  get layerNorm(): boolean {
    return this.engine.layerNorm;
  }

  get clipGradients(): boolean {
    return this.engine.clipGradients;
  }

  mount(): VisualizationSceneHandle {
    this.view = new BackpropView({
      onGraphHover: (id, clientX, clientY) => {
        if (id === null) {
          this.host.explainTip.hideUnpinnedVirtual();
          return;
        }
        if (this.host.explainTip.isPinned) return;
        const info = formatBackpropInspectPopup(id, this.snapshot);
        if (info) {
          this.host.explainTip.showVirtual({
            id,
            heading: info.heading,
            body: info.body,
            clientX,
            clientY,
            sceneKey: info.sceneKey,
            pinned: false,
          });
        }
      },
      onGraphClick: (id, clientX, clientY) => {
        if (id === null) {
          if (this.host.explainTip.virtualId !== null) {
            this.host.explainTip.hide();
          }
          return;
        }
        if (id.startsWith('corner:')) {
          const idx = Number(id.slice(7));
          if (Number.isFinite(idx)) this.setSelectedSample(idx);
        }
        if (this.host.explainTip.virtualId === id && this.host.explainTip.isPinned) {
          this.host.explainTip.hide();
          return;
        }
        const info = formatBackpropInspectPopup(id, this.snapshot);
        if (info) {
          this.host.explainTip.showVirtual({
            id,
            heading: info.heading,
            body: info.body,
            clientX,
            clientY,
            sceneKey: info.sceneKey,
            pinned: true,
          });
        }
      },
      onWeightHandleDrag: (edgeId, value) => {
        this.setWeight(edgeId, value);
      },
      onDriveHandleDrag: (drive) => {
        this.setSaturationDrive(drive);
      },
    });
    return this.view;
  }

  unmount(): void {
    this.view = null;
  }

  applyBeat(opts: { readonly immediate: boolean }): void {
    const id = this.host.beatId;
    if (id === '01-credit') {
      this.view?.setHandleMode('weights');
      this.engine.configure({
        mode: 'single-sample',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'both',
        saturationDrive: 0,
        layerNorm: false,
        resetWeights: true,
      });
      this.host.running = false;
    } else if (id === '02-chain') {
      this.view?.setHandleMode('weights');
      this.engine.configure({
        mode: 'single-sample',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'backward',
        saturationDrive: 0,
        layerNorm: false,
        resetWeights: true,
      });
      this.host.running = false;
    } else if (id === '03-vanish') {
      this.view?.setHandleMode('drive');
      this.engine.configure({
        mode: 'single-sample',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'both',
        saturationDrive: 3.1,
        layerNorm: false,
        resetWeights: true,
      });
      this.host.running = false;
    } else if (id === '04-xor-backprop') {
      this.view?.setHandleMode('none');
      this.engine.configure({
        mode: 'xor-batch',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'both',
        saturationDrive: 0,
        layerNorm: false,
        resetWeights: true,
      });
      this.host.running = !opts.immediate;
    } else if (id === '05-deep') {
      this.view?.setHandleMode('none');
      this.engine.configure({
        mode: 'deep-chain',
        deepActivation: 'sigmoid',
        deepWeightScale: 1.0,
        skipConnections: false,
        layerNorm: false,
        clipGradients: false,
        resetWeights: true,
      });
      this.host.running = false;
    } else if (id === '06-skip') {
      this.view?.setHandleMode('none');
      this.engine.configure({
        mode: 'deep-chain',
        deepActivation: 'sigmoid',
        deepWeightScale: 1.0,
        skipConnections: true,
        layerNorm: false,
        clipGradients: false,
        resetWeights: true,
      });
      this.host.running = false;
    } else {
      this.view?.setHandleMode('none');
      this.engine.configure({
        mode: 'deep-chain',
        deepActivation: 'relu',
        deepWeightScale: 1.65,
        skipConnections: true,
        layerNorm: true,
        clipGradients: false,
        resetWeights: true,
      });
      this.host.running = false;
    }
  }

  trainStep(): void {
    this.engine.trainStep();
  }

  /** A hand step on one sample replays the forward and backward wave so it can be followed. */
  afterManualStep(): void {
    if (this.engine.mode === 'single-sample') this.view?.triggerWave(1.4);
  }

  stepIntervalSec(): number {
    return BACKPROP_STEP_INTERVAL_SEC;
  }

  restartIfFinished(): boolean {
    if (!this.snapshot.converged) return false;
    this.engine.reset();
    return true;
  }

  reset(): void {
    this.engine.reset();
    this.host.running = this.host.beatId === '04-xor-backprop';
  }

  shouldAutoHalt(): boolean {
    return this.snapshot.converged;
  }

  publish(): ChapterTelemetry {
    this.snapshot = this.engine.snapshot();
    this.view?.apply(this.snapshot);
    const s = this.snapshot;

    // An open inspector popup follows the numbers it describes.
    const tip = this.host.explainTip;
    const inspectedId = tip.virtualId;
    if (inspectedId) {
      const info = formatBackpropInspectPopup(inspectedId, s);
      if (info) tip.updateVirtualContent(inspectedId, info.heading, info.body);
    }

    const beat = this.host.beatId;
    const hasNextBeat = this.beats.findIndex((b) => b.id === beat) < this.beats.length - 1;
    const readyForNext =
      hasNextBeat &&
      ((beat === '01-credit' && s.step >= 1) ||
        (beat === '02-chain' && s.step >= 1) ||
        (beat === '03-vanish' && s.h1Saturated) ||
        (beat === '04-xor-backprop' && s.errorCount === 0) ||
        (beat === '05-deep' && s.deepLayers[0]?.status === 'frozen'));

    if (this.engine.mode === 'xor-batch') {
      return {
        step: s.step,
        metricLabel: 'ACC',
        metricText: `${Math.round(s.batchAccuracy * 100)}%`,
        solved: s.errorCount === 0,
        readyForNext,
      };
    }
    if (this.engine.mode === 'deep-chain') {
      return {
        step: s.step,
        metricLabel: 'LOSS',
        metricText: s.deepLoss.toFixed(3),
        solved: s.deepConverged,
        readyForNext,
      };
    }
    return {
      step: s.step,
      metricLabel: 'LOSS',
      metricText: s.loss.toFixed(3),
      solved: s.converged,
      readyForNext,
    };
  }

  liveHint(): LiveHint | null {
    const beat = this.host.beatId;
    let text = '';
    let tone: LiveHint['tone'] = 'info';
    const s = this.snapshot;
    if (beat === '03-vanish' && s.h1Saturated) {
      text =
        s.activation === 'tanh'
          ? 'h₁ saturated (tanh′ ≈ 0): blame drops to a trickle before reaching w₁₁ and w₁₂.'
          : 'Dead ReLU (z₁ ≤ 0): slope is exactly 0 — backward gradient stops cold at h₁.';
      tone = 'warn';
    } else if (beat === '04-xor-backprop' && s.errorCount === 0) {
      text = 'Backprop solved XOR (100%): look at the carved diagonal band on the 2D plate.';
      tone = 'good';
    } else if (s.mode === 'deep-chain') {
      if (beat === '07-norm' && s.layerNorm && s.skipConnections) {
        text = 'Pre-Norm + Skip block stable: both forward activations (green) and backward gradients (magenta) stay bounded.';
        tone = 'good';
      } else if (!s.layerNorm && s.deepLayers.some((l) => l.actBlowup)) {
        text = 'Forward activation blowup! Adding +x without Pre-Norm compounded signals past 200×.';
        tone = 'warn';
      } else if (s.skipConnections && s.deepGradRatio > 0.35) {
        text = `Skip highway active: L₁/L₆ blame ratio jumped to ${s.deepGradRatio.toFixed(2)}×!`;
        tone = 'good';
      } else if (s.deepLayers.some((l) => l.status === 'exploding')) {
        text = s.clipGradients
          ? `Exploding gradient caught! Clipping scaled updates by ${s.deepClipScale.toFixed(2)}×.`
          : 'Exploding gradient across layers — toggle CLIP ∇ or lower init scale.';
        tone = 'warn';
      } else if (s.deepLayers[0]?.status === 'frozen') {
        text = `Vanishing gradient: Layer 1 blame collapsed to ${s.deepGradRatio.toExponential(1)}× of Layer 6.`;
        tone = 'warn';
      }
    }
    return text ? { text, tone } : null;
  }

  renderControls(): string {
    const beat = this.host.beatId;
    const snap = this.snapshot;
    const sample = snap.selectedSample;
    const pass = snap.passMode;
    const act = snap.activation;
    const drive = snap.saturationDrive;

    const cornerButtons = XOR_SAMPLES.map(
      (s) =>
        `<button type="button" data-ch-sample="${s.index}" class="${sample === s.index ? 'active' : ''}">${s.label}</button>`,
    ).join('');

    if (beat === '01-credit') {
      const w11 = snap.edges.w11.weight;
      const v1 = snap.edges.v1.weight;
      return /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">CORNER</span>
            ${cornerButtons}
            <button type="button" class="breakthrough-chip" data-chapter-action="trace-wave">⚡ TRACE WAVE</button>
          </div>
          <label class="toy-slider">
            <span class="toy-label">w₁₁</span>
            <span class="fold-end">-1.5</span>
            <input type="range" data-ch-edge="w11" min="-1.5" max="1.5" step="0.02" value="${w11.toFixed(2)}" />
            <span class="fold-end">+1.5</span>
            <output data-ch-field="edgeOut-w11">${w11.toFixed(2)}</output>
          </label>
          <label class="toy-slider">
            <span class="toy-label">v₁</span>
            <span class="fold-end">-1.5</span>
            <input type="range" data-ch-edge="v1" min="-1.5" max="1.5" step="0.02" value="${v1.toFixed(2)}" />
            <span class="fold-end">+1.5</span>
            <output data-ch-field="edgeOut-v1">${v1.toFixed(2)}</output>
          </label>
        </div>
      `;
    }

    if (beat === '02-chain') {
      return /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">RAILS</span>
            <button type="button" data-ch-pass="both" class="${pass === 'both' ? 'active' : ''}">BOTH</button>
            <button type="button" data-ch-pass="forward" class="${pass === 'forward' ? 'active' : ''}">FORWARD</button>
            <button type="button" data-ch-pass="backward" class="${pass === 'backward' ? 'active' : ''}">BACKWARD</button>
            <button type="button" class="breakthrough-chip" data-chapter-action="trace-wave">⚡ TRACE WAVE</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">CORNER</span>
            ${cornerButtons}
            <button type="button" class="breakthrough-chip" data-beat-jump="03-vanish">TEST SATURATION ▸</button>
          </div>
        </div>
      `;
    }

    if (beat === '03-vanish') {
      const near = (t: number) => Math.abs(drive - t) < 0.08;
      return /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">UNIT</span>
            <button type="button" data-ch-bp-act="tanh" class="${act === 'tanh' ? 'active' : ''}">TANH</button>
            <button type="button" data-ch-bp-act="relu" class="${act === 'relu' ? 'active' : ''}">RELU</button>
            <button type="button" data-ch-drive="0" class="${near(0) ? 'active' : ''}">ACTIVE (0.0)</button>
            <button type="button" data-ch-drive="3.1" class="${near(3.1) ? 'active' : ''}">SAT (+3.1)</button>
            <button type="button" data-ch-drive="-1.4" class="${near(-1.4) ? 'active' : ''}">DEAD (−1.4)</button>
            <button type="button" class="breakthrough-chip" data-chapter-action="trace-wave">⚡ TRACE WAVE</button>
          </div>
          <label class="toy-slider">
            <span class="toy-label">DRIVE z₁</span>
            <span class="fold-end">-2.0</span>
            <input type="range" data-ch-input="saturationDrive" min="-2.0" max="3.5" step="0.05" value="${drive.toFixed(2)}" />
            <span class="fold-end">+3.5</span>
            <output data-ch-field="driveOut">${drive.toFixed(2)}</output>
          </label>
        </div>
      `;
    }

    if (beat === '05-deep') {
      const da = snap.deepActivation;
      const sc = snap.deepWeightScale;
      const nearS = (t: number) => Math.abs(sc - t) < 0.05;
      return /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">UNIT</span>
            <button type="button" data-ch-deep-act="sigmoid" class="${da === 'sigmoid' ? 'active' : ''}">SIGMOID</button>
            <button type="button" data-ch-deep-act="tanh" class="${da === 'tanh' ? 'active' : ''}">TANH</button>
            <button type="button" data-ch-deep-act="relu" class="${da === 'relu' ? 'active' : ''}">RELU</button>
            <button type="button" data-chapter-action="toggle-clip" class="${snap.clipGradients ? 'active' : ''}">CLIP ∇</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">INIT SCALE</span>
            <button type="button" data-ch-deep-scale="0.55" class="${nearS(0.55) ? 'active' : ''}">TINY 0.55×</button>
            <button type="button" data-ch-deep-scale="1.12" class="${nearS(1.12) ? 'active' : ''}">BALANCED 1.12×</button>
            <button type="button" data-ch-deep-scale="1.65" class="${nearS(1.65) ? 'active' : ''}">WIDE 1.65×</button>
            <button type="button" class="breakthrough-chip" data-beat-jump="06-skip">ADD +x SKIP RAILS ▸</button>
          </div>
        </div>
      `;
    }

    if (beat === '06-skip') {
      const skip = snap.skipConnections;
      return /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">HIGHWAY</span>
            <button type="button" data-ch-skip="on" class="${skip ? 'active' : ''}">+x SKIP RAILS ON</button>
            <button type="button" data-ch-skip="off" class="${!skip ? 'active' : ''}">NO SKIPS (PLAIN)</button>
            <button type="button" data-chapter-action="toggle-clip" class="${snap.clipGradients ? 'active' : ''}">CLIP ∇</button>
            <button type="button" class="breakthrough-chip" data-beat-jump="07-norm">ADD PRE-NORM ▸</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">STRESS TEST</span>
            <button type="button" data-ch-deep-preset="sigmoid-1" class="${snap.deepActivation === 'sigmoid' ? 'active' : ''}">6-LAYER SIGMOID</button>
            <button type="button" data-ch-deep-preset="tanh-tiny" class="${snap.deepActivation === 'tanh' && Math.abs(snap.deepWeightScale - 0.55) < 0.05 ? 'active' : ''}">TINY TANH (0.55×)</button>
            <button type="button" data-ch-deep-preset="relu-1" class="${snap.deepActivation === 'relu' && Math.abs(snap.deepWeightScale - 1.0) < 0.05 ? 'active' : ''}">DEEP RELU (1.0×)</button>
          </div>
        </div>
      `;
    }

    if (beat === '07-norm') {
      const ln = snap.layerNorm;
      const skip = snap.skipConnections;
      return /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">BLOCK</span>
            <button type="button" data-ch-norm="on" class="${ln ? 'active' : ''}">PRE-NORM ON</button>
            <button type="button" data-ch-norm="off" class="${!ln ? 'active' : ''}">PRE-NORM OFF</button>
            <button type="button" data-chapter-action="toggle-skip" class="${skip ? 'active' : ''}">+x SKIP ${skip ? 'ON' : 'OFF'}</button>
            <button type="button" data-chapter-action="toggle-clip" class="${snap.clipGradients ? 'active' : ''}">CLIP ∇</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">SCENARIO</span>
            <button type="button" data-ch-deep-preset="relu-wide" class="${snap.deepActivation === 'relu' && Math.abs(snap.deepWeightScale - 1.65) < 0.05 ? 'active' : ''}">WIDE RELU 1.65×</button>
            <button type="button" data-ch-deep-preset="sigmoid-1" class="${snap.deepActivation === 'sigmoid' ? 'active' : ''}">6-LAYER SIGMOID</button>
            <button type="button" data-ch-deep-preset="tanh-bal" class="${snap.deepActivation === 'tanh' && Math.abs(snap.deepWeightScale - 1.12) < 0.05 ? 'active' : ''}">BALANCED TANH</button>
          </div>
        </div>
      `;
    }

    // Beat 04: XOR batch training
    return /* html */ `
      <div class="toy-grid-rows">
        <div class="toy-row">
          <span class="toy-label">UNIT</span>
          <button type="button" data-ch-bp-act="tanh" class="${act === 'tanh' ? 'active' : ''}">TANH</button>
          <button type="button" data-ch-bp-act="relu" class="${act === 'relu' ? 'active' : ''}">RELU</button>
          <span class="toy-label">RAILS</span>
          <button type="button" data-ch-pass="both" class="${pass === 'both' ? 'active' : ''}">BOTH</button>
          <button type="button" data-ch-pass="forward" class="${pass === 'forward' ? 'active' : ''}">FWD</button>
          <button type="button" data-ch-pass="backward" class="${pass === 'backward' ? 'active' : ''}">BWD</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">INSPECT</span>
          ${cornerButtons}
        </div>
      </div>
    `;
  }

  is3DBeat(): boolean {
    return true;
  }

  focusFor(preset: ViewPreset): FocusPoint {
    const beat = this.host.beatId;
    const isDeep = beat === '05-deep' || beat === '06-skip' || beat === '07-norm';
    return isDeep
      ? [0.15, preset === 'top' ? 0.2 : 1.45, 0.05, 0.92]
      : [0.45, preset === 'top' ? 0.2 : 1.55, 0.05, 0.88];
  }

  handleClick(button: HTMLButtonElement): boolean {
    const data = button.dataset;
    if (data.chSample !== undefined) {
      const index = Number(data.chSample);
      if (Number.isFinite(index)) this.setSelectedSample(index);
      return true;
    }
    const passMode = data.chPass as BackpropPassMode | undefined;
    if (passMode) {
      this.setPassMode(passMode);
      return true;
    }
    const activation = data.chBpAct as FoldActivation | undefined;
    if (activation) {
      this.setActivation(activation);
      return true;
    }
    if (data.chDrive !== undefined) {
      const drive = Number(data.chDrive);
      if (Number.isFinite(drive)) this.setSaturationDrive(drive);
      return true;
    }
    const deepActivation = data.chDeepAct as DeepActivation | undefined;
    if (deepActivation) {
      this.setDeepActivation(deepActivation);
      return true;
    }
    if (data.chDeepScale !== undefined) {
      const scale = Number(data.chDeepScale);
      if (Number.isFinite(scale)) this.setDeepWeightScale(scale);
      return true;
    }
    if (data.chSkip === 'on' || data.chSkip === 'off') {
      this.setSkipConnections(data.chSkip === 'on');
      return true;
    }
    if (data.chNorm === 'on' || data.chNorm === 'off') {
      this.setLayerNorm(data.chNorm === 'on');
      return true;
    }
    if (data.chDeepPreset) {
      this.applyDeepPreset(data.chDeepPreset);
      return true;
    }
    if (data.chapterAction === 'trace-wave') {
      this.triggerWave();
      return true;
    }
    if (data.chapterAction === 'toggle-clip') {
      this.setClipGradients(!this.engine.clipGradients);
      return true;
    }
    if (data.chapterAction === 'toggle-skip') {
      this.setSkipConnections(!this.engine.skipConnections);
      return true;
    }
    return false;
  }

  handleInput(input: HTMLInputElement): void {
    const value = Number(input.value);
    if (!Number.isFinite(value)) return;
    const controls = this.host.controlsEl;
    if (input.dataset.chInput === 'saturationDrive') {
      this.host.running = false;
      this.engine.setSaturationDrive(value);
      const out = controls.querySelector<HTMLElement>('output[data-ch-field="driveOut"]');
      if (out) out.textContent = value.toFixed(2);
      this.host.publish();
      this.host.syncPlayback();
    } else if (input.dataset.chEdge) {
      const edgeId = input.dataset.chEdge as BackpropEdgeId;
      this.host.running = false;
      this.engine.setWeight(edgeId, value);
      const out = controls.querySelector<HTMLElement>(`output[data-ch-field="edgeOut-${edgeId}"]`);
      if (out) out.textContent = value.toFixed(2);
      this.host.publish();
      this.host.syncPlayback();
    }
  }

  setEmphasis(sceneKey: string | null): void {
    this.view?.setEmphasis(sceneKey);
  }

  /** On the XOR training beat a new unit also starts training over from fresh weights. */
  setActivation(activation: FoldActivation): void {
    if (!this.active) return;
    const isTrainingBeat = this.host.beatId === '04-xor-backprop';
    this.engine.configure({ activation, resetWeights: isTrainingBeat });
    this.host.publish();
    if (isTrainingBeat) this.host.running = true;
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setSelectedSample(index: number): void {
    if (!this.active) return;
    this.engine.setSelectedSample(index);
    this.host.publish();
    this.host.renderControls();
  }

  /** Sets one weight by hand: a drag handle on the stage, or a test. */
  setWeight(edgeId: BackpropEdgeId, value: number): void {
    if (!this.active) return;
    this.host.running = false;
    this.engine.setWeight(edgeId, value);
    const controls = this.host.controlsEl;
    const slider = controls.querySelector<HTMLInputElement>(`input[data-ch-edge="${edgeId}"]`);
    const out = controls.querySelector<HTMLElement>(`output[data-ch-field="edgeOut-${edgeId}"]`);
    if (slider && document.activeElement !== slider) slider.value = value.toFixed(2);
    if (out) out.textContent = value.toFixed(2);
    this.host.publish();
    this.host.syncPlayback();
  }

  setSaturationDrive(drive: number): void {
    if (!this.active) return;
    this.host.running = false;
    this.engine.setSaturationDrive(drive);
    this.host.publish();
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setPassMode(mode: BackpropPassMode): void {
    if (!this.active) return;
    this.engine.setPassMode(mode);
    this.host.publish();
    this.host.renderControls();
  }

  setDeepActivation(activation: DeepActivation): void {
    if (!this.active) return;
    this.host.running = false;
    this.engine.setDeepActivation(activation);
    this.host.publish();
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setDeepWeightScale(scale: number): void {
    if (!this.active) return;
    this.host.running = false;
    this.engine.setDeepWeightScale(scale);
    this.host.publish();
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setSkipConnections(enabled: boolean): void {
    if (!this.active) return;
    this.host.running = false;
    this.engine.setSkipConnections(enabled);
    this.host.publish();
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setLayerNorm(enabled: boolean): void {
    if (!this.active) return;
    this.host.running = false;
    this.engine.setLayerNorm(enabled);
    this.host.publish();
    this.host.renderControls();
    this.host.syncPlayback();
  }

  setClipGradients(enabled: boolean): void {
    if (!this.active) return;
    this.engine.setClipGradients(enabled);
    this.host.publish();
    this.host.renderControls();
  }

  /** Replays the forward and backward pulse along the graph. */
  triggerWave(): void {
    this.view?.triggerWave(2.0);
  }

  private applyDeepPreset(presetId: string): void {
    this.host.running = false;
    const preset = DEEP_PRESETS.get(presetId);
    if (preset) this.engine.configure({ ...preset, resetWeights: true });
    this.host.publish();
    this.host.renderControls();
    this.host.syncPlayback();
  }
}
