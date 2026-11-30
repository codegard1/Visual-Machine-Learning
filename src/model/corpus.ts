/**
 * Built-in training corpus. Kept tiny and original so the app has no external
 * assets. EXTENSION POINT (Antigravity): load any text (file drop, fetch) and
 * pass it to `Trainer` via `TrainerConfig.corpus`.
 */
export const DEFAULT_CORPUS = `
the plotter draws a line. the line becomes a grid. the grid becomes a plane.
on the plane the network learns to guess the next letter, one step at a time.
each step it reads a little context, makes a guess, measures the loss,
and nudges every weight a tiny bit downhill. the loss falls. the guess sharpens.
the screen glows green. the cursor blinks. the model hums along the vectors.
draw the node. draw the link. draw the pulse. measure twice and cut once.
small models learn small patterns: spaces after words, dots after lines,
the after then, and after and. watch the weights settle into shape.
`
  .trim()
  .replace(/\s+/g, ' ');

/** Character vocabulary with index lookups. */
export class Vocabulary {
  readonly tokens: readonly string[];
  private readonly lookup: Map<string, number>;

  constructor(text: string) {
    this.tokens = Array.from(new Set(text)).sort();
    this.lookup = new Map(this.tokens.map((t, i) => [t, i]));
  }

  get size(): number {
    return this.tokens.length;
  }

  encode(text: string): Int32Array {
    const out = new Int32Array(text.length);
    for (let i = 0; i < text.length; i++) {
      const idx = this.lookup.get(text.charAt(i));
      if (idx === undefined) throw new Error(`Unknown token ${JSON.stringify(text.charAt(i))}`);
      out[i] = idx;
    }
    return out;
  }

  decode(indices: ArrayLike<number>): string {
    let s = '';
    for (let i = 0; i < indices.length; i++) s += this.tokens[indices[i]] ?? '?';
    return s;
  }
}
