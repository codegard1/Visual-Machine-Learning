import * as THREE from 'three';
import {
  CORPUS_COLUMN_X,
  CORPUS_COLUMN_Z,
  CORPUS_PANEL_W,
  paletteHex,
  paletteRgba,
} from './corpusStreamColumn';
import { FONT_STACK, PALETTE } from './palette';
import { createTextSprite } from './textSprite';

const PANEL_W = CORPUS_PANEL_W;
const PANEL_H = 3.5;
const PANEL_BOT_Y = 0.38;
const PANEL_TOP_Y = PANEL_BOT_Y + PANEL_H;
const PANEL_GAP = 0.42;
/** The sample panel stands beside the corpus column, on the side away from the network. */
export const SAMPLE_COLUMN_X = CORPUS_COLUMN_X - PANEL_W - PANEL_GAP;
/** Center-to-center distance between a sample panel and the corpus panel it stands beside. */
export const SAMPLE_PANEL_PITCH = PANEL_W + PANEL_GAP;
/** How far in front of the panel the return rail's floor lane runs. */
const RAIL_LANE_OFFSET_Z = 1.25;
const RAIL_Y = 0.03;

const CANVAS_W = 512;
const CANVAS_H = 840;
const CHARS_PER_ROW = 18;
const HEADER_H_PX = 58;
const FOOTER_H_PX = 52;
const BODY_TOP_PX = HEADER_H_PX + 12;
const BODY_H_PX = CANVAS_H - HEADER_H_PX - FOOTER_H_PX - 24;
const PAD_X_PX = 24;
const CELL_W_PX = (CANVAS_W - PAD_X_PX * 2) / CHARS_PER_ROW;
const ROW_H_PX = 40;
const TAG_H_PX = 30;
const ENTRY_GAP_PX = 14;
const MAX_ENTRIES = 4;

export interface SampleEntry {
  readonly step: number;
  readonly text: string;
  /** Per-character flag: part of a word that occurs in the corpus. */
  readonly known: readonly boolean[];
  readonly wordCount: number;
  readonly knownWordCount: number;
}

/** Lower-cased words of a corpus, used to score how corpus-like a sample is. */
export function corpusWordSet(corpusText: string): Set<string> {
  const words = new Set<string>();
  for (const word of corpusText.toLowerCase().split(/[^a-z0-9']+/)) {
    if (word.length >= 2) words.add(word);
  }
  return words;
}

/** Marks which characters of `text` belong to words that occur in the corpus. */
export function scoreSample(text: string, step: number, words: ReadonlySet<string>): SampleEntry {
  const known = new Array<boolean>(text.length).fill(false);
  let wordCount = 0;
  let knownWordCount = 0;
  const matcher = /[A-Za-z0-9']+/g;
  let match: RegExpExecArray | null;
  while ((match = matcher.exec(text)) !== null) {
    if (match[0].length < 2) continue;
    wordCount++;
    if (!words.has(match[0].toLowerCase())) continue;
    knownWordCount++;
    for (let i = 0; i < match[0].length; i++) known[match.index + i] = true;
  }
  return { step, text, known, wordCount, knownWordCount };
}

/**
 * 3D CAD fixture showing text sampled from the model, standing next to the
 * corpus column so what the model writes can be read against what it reads.
 * The newest sample is on top; older ones fade below it. Words that also occur
 * in the corpus are lit, so the panel brightens as training takes hold. A
 * dashed return rail runs along the floor from the output layer to the panel.
 */
export interface SampleOutputColumnOptions {
  /** Panel center X (default: beside the Char-MLP corpus column). */
  readonly x?: number;
  /** Panel Z (default: the corpus column's). */
  readonly z?: number;
  /** Local X of the output layer the return rail starts from; omit for no rail. */
  readonly railSourceX?: number | null;
  /** Minimum steps between log entries (default 1: every distinct sample is logged). */
  readonly logEvery?: number;
}

export class SampleOutputColumn {
  readonly root = new THREE.Group();

  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly texture: THREE.Texture;
  private readonly railPosAttr: THREE.BufferAttribute;
  private readonly rail: THREE.Line;
  private readonly hasRail: boolean;

  private readonly colX: number;
  private readonly colZ: number;
  private readonly railZ: number;
  private readonly logEvery: number;
  /** Step at which the top entry was opened (it is refreshed in place until `logEvery` steps pass). */
  private topOpenedAt = 0;

  private entries: SampleEntry[] = [];
  private words: ReadonlySet<string> = new Set();
  private wordsSource = '';
  private sourceX = Number.NaN;

  constructor(options: SampleOutputColumnOptions = {}) {
    this.root.name = 'sample-output-column';
    this.colX = options.x ?? SAMPLE_COLUMN_X;
    this.colZ = options.z ?? CORPUS_COLUMN_Z;
    this.railZ = this.colZ + RAIL_LANE_OFFSET_Z;
    this.logEvery = Math.max(1, Math.round(options.logEvery ?? 1));
    const sourceX = options.railSourceX ?? null;

    if (typeof document === 'undefined') {
      this.ctx = null;
      this.texture = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1);
      this.texture.needsUpdate = true;
    } else {
      const canvas = document.createElement('canvas');
      canvas.width = CANVAS_W;
      canvas.height = CANVAS_H;
      this.ctx = canvas.getContext('2d');
      const ct = new THREE.CanvasTexture(canvas);
      ct.colorSpace = THREE.SRGBColorSpace;
      ct.minFilter = THREE.LinearFilter;
      ct.magFilter = THREE.LinearFilter;
      ct.generateMipmaps = false;
      this.texture = ct;
    }

    const panel = new THREE.Mesh(
      new THREE.PlaneGeometry(PANEL_W, PANEL_H),
      new THREE.MeshBasicMaterial({
        map: this.texture,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    panel.name = 'sample-output-panel';
    panel.position.set(this.colX, (PANEL_BOT_Y + PANEL_TOP_Y) / 2, this.colZ);
    panel.renderOrder = 3;
    this.root.add(panel);

    this.buildStandFrame();

    const title = createTextSprite('MODEL // SAMPLE', PALETTE.amber, 0.28);
    title.position.set(this.colX, PANEL_TOP_Y + 0.32, this.colZ);
    this.root.add(title);

    // Return rail: output layer -> front lane -> sample panel (4 points, updated in place).
    this.railPosAttr = new THREE.BufferAttribute(new Float32Array(4 * 3), 3);
    this.railPosAttr.setUsage(THREE.DynamicDrawUsage);
    const railGeom = new THREE.BufferGeometry();
    railGeom.setAttribute('position', this.railPosAttr);
    this.rail = new THREE.Line(
      railGeom,
      new THREE.LineDashedMaterial({
        color: PALETTE.amber,
        dashSize: 0.22,
        gapSize: 0.16,
        transparent: true,
        opacity: 0.6,
        depthWrite: false,
      }),
    );
    this.rail.name = 'sample-output-rail';
    this.rail.frustumCulled = false;
    this.rail.visible = sourceX !== null;
    this.hasRail = sourceX !== null;
    this.root.add(this.rail);
    if (sourceX !== null) this.setSourceX(sourceX);

    this.redraw();
  }

  /** Samples currently shown, newest first. */
  get shownEntries(): readonly SampleEntry[] {
    return this.entries;
  }

  /** Moves the rail's origin to the output layer's X (in this fixture's local frame). */
  setSourceX(x: number): void {
    if (!Number.isFinite(x) || x === this.sourceX) return;
    this.sourceX = x;
    const arr = this.railPosAttr.array as Float32Array;
    arr.set([x, RAIL_Y, 0, x, RAIL_Y, this.railZ, this.colX, RAIL_Y, this.railZ, this.colX, RAIL_Y, this.colZ]);
    this.railPosAttr.needsUpdate = true;
    this.rail.computeLineDistances();
  }

  setLinksVisible(visible: boolean): void {
    this.rail.visible = visible && this.hasRail;
  }

  /** Feeds the latest sampled text. A step that goes backwards starts a new log. */
  apply(sample: string, step: number, corpusText: string): void {
    let dirty = false;
    if (corpusText !== this.wordsSource) {
      this.wordsSource = corpusText;
      this.words = corpusWordSet(corpusText);
      this.entries = [];
      dirty = true;
    }
    const latest = this.entries[0];
    if (latest && step < latest.step) {
      this.entries = [];
      dirty = true;
    }
    const text = sample.replace(/\s/g, ' ');
    if (text.length > 0 && text !== this.entries[0]?.text) {
      const entry = scoreSample(text, step, this.words);
      const top = this.entries[0];
      // A core that resamples every step refreshes the top entry until `logEvery` steps pass.
      if (top && step - this.topOpenedAt < this.logEvery) this.entries[0] = entry;
      else {
        this.entries.unshift(entry);
        this.topOpenedAt = step;
      }
      if (this.entries.length > MAX_ENTRIES) this.entries.length = MAX_ENTRIES;
      dirty = true;
    }
    if (dirty) this.redraw();
  }

  private buildStandFrame(): void {
    const x0 = this.colX - PANEL_W / 2 - 0.05;
    const x1 = this.colX + PANEL_W / 2 + 0.05;
    const y0 = PANEL_BOT_Y - 0.05;
    const y1 = PANEL_TOP_Y + 0.05;
    const z = this.colZ;
    const foot = 0.24;
    const yLink = PANEL_TOP_Y - 0.3;
    const pts = [
      x0, y0, z, x1, y0, z,
      x1, y0, z, x1, y1, z,
      x1, y1, z, x0, y1, z,
      x0, y1, z, x0, y0, z,
      x0 + 0.14, y0, z, x0 + 0.14, 0, z,
      x1 - 0.14, y0, z, x1 - 0.14, 0, z,
      x0 + 0.14, 0, z - foot, x0 + 0.14, 0, z + foot,
      x1 - 0.14, 0, z - foot, x1 - 0.14, 0, z + foot,
      x0 + 0.14, 0, z, x1 - 0.14, 0, z,
      // Tie bar to the corpus column: the two panels read as one station.
      x1, yLink, z, x1 + PANEL_GAP - 0.1, yLink, z,
    ];
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    this.root.add(new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));
  }

  private redraw(): void {
    const ctx = this.ctx;
    if (!ctx) return;
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    ctx.fillStyle = paletteRgba(PALETTE.background, 0.9);
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    ctx.strokeStyle = paletteRgba(PALETTE.gridMajor, 0.85);
    ctx.lineWidth = 2;
    ctx.strokeRect(4, 4, CANVAS_W - 8, CANVAS_H - 8);

    ctx.fillStyle = paletteRgba(PALETTE.amber, 0.08);
    ctx.fillRect(6, 6, CANVAS_W - 12, HEADER_H_PX - 6);
    ctx.strokeStyle = paletteRgba(PALETTE.amber, 0.35);
    ctx.beginPath();
    ctx.moveTo(8, HEADER_H_PX);
    ctx.lineTo(CANVAS_W - 8, HEADER_H_PX);
    ctx.stroke();

    const latest = this.entries[0];
    ctx.font = `bold 20px ${FONT_STACK}`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillStyle = paletteHex(PALETTE.amber);
    ctx.fillText('GENERATED', 18, HEADER_H_PX / 2 + 2);
    ctx.textAlign = 'right';
    ctx.fillStyle = paletteHex(PALETTE.frame);
    ctx.fillText(latest ? `STEP ${latest.step}` : 'NO SAMPLE', CANVAS_W - 18, HEADER_H_PX / 2 + 2);

    ctx.save();
    ctx.beginPath();
    ctx.rect(8, BODY_TOP_PX - 4, CANVAS_W - 16, BODY_H_PX + 8);
    ctx.clip();
    let y = BODY_TOP_PX;
    this.entries.forEach((entry, index) => {
      const fade = Math.max(0.22, 1 - index * 0.3);
      ctx.font = `bold 17px ${FONT_STACK}`;
      ctx.textAlign = 'left';
      ctx.fillStyle = paletteRgba(index === 0 ? PALETTE.amber : PALETTE.frame, index === 0 ? 1 : 0.9 * fade + 0.1);
      ctx.fillText(index === 0 ? `LATEST · STEP ${entry.step}` : `STEP ${entry.step}`, PAD_X_PX - 6, y + TAG_H_PX / 2);
      ctx.textAlign = 'right';
      ctx.fillText(`${entry.knownWordCount}/${entry.wordCount} WORDS`, CANVAS_W - PAD_X_PX + 6, y + TAG_H_PX / 2);
      y += TAG_H_PX;

      ctx.font = `bold 25px ${FONT_STACK}`;
      ctx.textAlign = 'center';
      const rows = Math.ceil(entry.text.length / CHARS_PER_ROW);
      for (let row = 0; row < rows; row++) {
        const rowY = y + (row + 0.5) * ROW_H_PX;
        for (let col = 0; col < CHARS_PER_ROW; col++) {
          const i = row * CHARS_PER_ROW + col;
          if (i >= entry.text.length) break;
          const ch = entry.text.charAt(i);
          if (ch === ' ') continue;
          ctx.fillStyle = entry.known[i]
            ? paletteRgba(PALETTE.phosphor, fade)
            : paletteRgba(PALETTE.frame, 0.35 + 0.55 * fade);
          ctx.fillText(ch, PAD_X_PX + (col + 0.5) * CELL_W_PX, rowY + 1);
        }
      }
      y += rows * ROW_H_PX + ENTRY_GAP_PX;
      ctx.strokeStyle = paletteRgba(PALETTE.gridMajor, 0.5 * fade);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(PAD_X_PX - 6, y - ENTRY_GAP_PX / 2);
      ctx.lineTo(CANVAS_W - PAD_X_PX + 6, y - ENTRY_GAP_PX / 2);
      ctx.stroke();
    });
    ctx.restore();

    const footerTop = CANVAS_H - FOOTER_H_PX;
    ctx.strokeStyle = paletteRgba(PALETTE.amber, 0.35);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(8, footerTop);
    ctx.lineTo(CANVAS_W - 8, footerTop);
    ctx.stroke();
    ctx.font = `bold 18px ${FONT_STACK}`;
    ctx.textAlign = 'left';
    ctx.fillStyle = paletteHex(PALETTE.phosphor);
    const share = latest && latest.wordCount > 0 ? Math.round((100 * latest.knownWordCount) / latest.wordCount) : 0;
    ctx.fillText(`IN CORPUS ${String(share).padStart(3, ' ')}%`, 18, footerTop + FOOTER_H_PX / 2);
    ctx.textAlign = 'right';
    ctx.fillStyle = paletteHex(PALETTE.amber);
    ctx.fillText('SOFTMAX→TEXT', CANVAS_W - 18, footerTop + FOOTER_H_PX / 2);

    this.texture.needsUpdate = true;
  }
}
