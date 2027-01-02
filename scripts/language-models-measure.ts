/**
 * Measures the ranges that Chapter 06's text gives, over ten random starts of its network.
 * Takes about ten seconds a start: `npx tsx scripts/language-models-measure.ts [first] [last]`.
 * `languageModels.claims.test.ts` checks the same sentences on fewer starts.
 */
import { LanguageEngine, OUTSIDE_PLACE, vowelsTogether, WRITERS, type Writer } from '../src/chapters/ch06LanguageModels/languageEngine.ts';
import { letterName, MAX_MEMORY } from '../src/chapters/ch06LanguageModels/words.ts';

const [first = 0, last = 9] = process.argv.slice(2).map(Number);
const engine = new LanguageEngine(1958);
const finish = (): void => {
  while (!engine.finished) engine.advance(false);
};
/** Writes 200 words and says what came of them, and how many are of a length it never read. */
function write(writer: Writer): string {
  engine.setWriter(writer);
  let odd = 0;
  const words: string[] = [];
  while (!engine.finished) {
    engine.advance(false);
    const word = engine.snapshot().lastWord!.word;
    if (word.length < 3 || word.length > 8) odd++;
    if (words.length < 12) words.push(word);
  }
  const { copied, real, invented } = engine.snapshot().written;
  return `${writer}: copied ${copied}, real ${real}, invented ${invented}, odd length ${odd} (${words.join(' ')})`;
}

for (let start = first; start <= last; start++) {
  engine.open('03-learned');
  engine.randomStart = start;
  engine.reset();
  finish();
  const s = engine.snapshot();
  const vowels = s.vowelNeighbours.map((letter, i) => `${'aeiou'[i]}-${letterName(letter)}`).join(' ');
  console.log(
    `start ${start}: new words ${s.networkFresh.toFixed(3)}, words it read ${s.networkTrain.toFixed(3)}, vowels together ${vowelsTogether(s.vowelNeighbours)} (${vowels})`,
  );
  engine.open('04-write');
  for (const writer of start === first ? WRITERS : (['network'] as const)) console.log(`  ${write(writer)}`);
  engine.open('05-edge');
  const moved: string[] = [];
  for (let place = OUTSIDE_PLACE; place >= 1; place--) {
    engine.setPlace(place);
    finish();
    moved.push(`${place}${place > MAX_MEMORY ? ' (no hand)' : ''}: ${engine.snapshot().moved.toFixed(2)}`);
  }
  console.log(`  most a bar moved, by place: ${moved.join(', ')}`);
}
