/**
 * Shared Monograph glossary (#45).
 *
 * Beat narrative strings reference entries with lightweight markup:
 *   - `[[perceptron]]`              → shows the entry's `term`, links to `perceptron`
 *   - `[[straight cut|decision-boundary]]` → shows "straight cut", links to `decision-boundary`
 *
 * Keep each definition to one or two plain-English sentences. Define a term once here
 * and reuse it from any chapter.
 */

export interface GlossaryEntry {
  /** Display name shown as the tooltip heading (and default link text). */
  readonly term: string;
  /** One- or two-sentence plain-English definition. */
  readonly definition: string;
}

export const GLOSSARY = {
  perceptron: {
    term: 'perceptron',
    definition:
      'The simplest artificial neuron: it multiplies each input by a weight, adds them up with a bias, and outputs 1 if the total is above zero, otherwise 0.',
  },
  'decision-boundary': {
    term: 'decision boundary',
    definition:
      'The line where the model switches its answer from 0 to 1. Points on one side get one answer, points on the other side get the other.',
  },
  'linearly-separable': {
    term: 'linearly separable',
    definition:
      'A dataset is linearly separable if one straight line (a flat plane in 3D) can put every 0 on one side and every 1 on the other.',
  },
  xor: {
    term: 'XOR (exclusive-or)',
    definition:
      'A logic gate that outputs 1 when its two inputs differ, and 0 when they match. Written x₁ ⊕ x₂.',
  },
  'single-layer': {
    term: 'single-layer',
    definition:
      'A network whose inputs connect straight to the output, with no hidden neurons in between. It can only ever draw one straight decision boundary.',
  },
  weights: {
    term: 'weights',
    definition:
      'Numbers that scale each input. Together they set which direction the decision boundary faces.',
  },
  bias: {
    term: 'bias',
    definition:
      'A number added after the weighted sum. It slides the decision boundary without rotating it.',
  },
} as const satisfies Record<string, GlossaryEntry>;

export type GlossaryId = keyof typeof GLOSSARY;

export function isGlossaryId(id: string): id is GlossaryId {
  return Object.prototype.hasOwnProperty.call(GLOSSARY, id);
}

export function getGlossaryEntry(id: string): GlossaryEntry | null {
  return isGlossaryId(id) ? GLOSSARY[id] : null;
}

export type GlossarySegment =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'term'; readonly text: string; readonly id: string };

const MARKUP_RE = /\[\[([^\]|]+?)(?:\|([^\]]+?))?\]\]/g;

/** Splits narrative text into plain text and glossary-term segments. */
export function parseGlossaryMarkup(source: string): GlossarySegment[] {
  const segments: GlossarySegment[] = [];
  let cursor = 0;
  for (const match of source.matchAll(MARKUP_RE)) {
    const start = match.index ?? 0;
    if (start > cursor) {
      segments.push({ kind: 'text', text: source.slice(cursor, start) });
    }
    const first = match[1].trim();
    const second = match[2]?.trim();
    const id = second ?? first;
    const text = second ? first : getGlossaryEntry(id)?.term ?? first;
    segments.push({ kind: 'term', text, id });
    cursor = start + match[0].length;
  }
  if (cursor < source.length) {
    segments.push({ kind: 'text', text: source.slice(cursor) });
  }
  return segments;
}

/** Returns the plain reading text with all glossary markup resolved. */
export function stripGlossaryMarkup(source: string): string {
  return parseGlossaryMarkup(source)
    .map((s) => s.text)
    .join('');
}

/** Lists every glossary id referenced by the given strings (duplicates removed). */
export function collectGlossaryRefs(sources: readonly string[]): string[] {
  const ids = new Set<string>();
  for (const src of sources) {
    for (const seg of parseGlossaryMarkup(src)) {
      if (seg.kind === 'term') ids.add(seg.id);
    }
  }
  return [...ids];
}
