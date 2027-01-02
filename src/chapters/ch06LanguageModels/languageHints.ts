import type { LiveHint } from '../chapterModule';
import {
  BLIND_SURPRISE,
  OUTSIDE_PLACE,
  vowelsTogether,
  WORDS_TO_WRITE,
  type LanguageSnapshot,
  type TableScore,
} from './languageEngine';
import { NETWORK_STEPS } from './letterNetwork';
import { letterName, MAX_MEMORY } from './words';

/**
 * What the reader is told about the state on the stage, worked out from the snapshot alone.
 */

const count = (value: number): string => value.toLocaleString('en-US');
const score = (value: number): string => value.toFixed(2);
const percent = (value: number): string => `${(value * 100).toFixed(value < 0.1 ? 1 : 0)}%`;
const capital = (token: number): string => (token === 0 ? 'the end of the word' : letterName(token).toUpperCase());
const letters = (memory: number): string => `${memory} ${memory === 1 ? 'letter' : 'letters'}`;

/** The table that does best on new words. */
export function bestTable(tables: readonly TableScore[]): TableScore | null {
  return tables.reduce<TableScore | null>((best, t) => (!best || t.fresh < best.fresh ? t : best), null);
}

export function languageHint(s: LanguageSnapshot): LiveHint {
  switch (s.beat) {
    case '01-pairs':
      return pairsHint(s);
    case '02-memory':
      return memoryHint(s);
    case '03-learned':
      return networkHint(s);
    case '04-write':
      return s.networkDone || s.writer !== 'network' ? writingHint(s) : trainingFirst(s);
    case '05-edge':
      return s.networkDone ? edgeHint(s) : trainingFirst(s);
  }
}

function guessSentence(s: LanguageSnapshot): string {
  const { question } = s;
  const share = percent(question.shares[question.next]);
  return question.guess === question.next
    ? `It guessed ${capital(question.next)}, and ${capital(question.next)} came. It had given it ${share}.`
    : `It guessed ${capital(question.guess)}, but ${capital(question.next)} came. It had given that ${share}.`;
}

function pairsHint(s: LanguageSnapshot): LiveHint {
  if (s.read === 0) return { text: 'Nothing read yet: all 27 letters have the same share, and every guess is blind.', tone: 'info' };
  const table = s.tables[0];
  if (!s.readingDone) {
    const so = table ? ` Surprise on new words: ${score(table.fresh)}.` : ` ${guessSentence(s)}`;
    return { text: `${count(s.read)} of ${count(s.toRead)} letters read.${so}`, tone: 'info' };
  }
  return {
    text: `All ${count(s.toRead)} letters read. Surprise on new words is ${score(table.fresh)}; blind guessing gives ${score(BLIND_SURPRISE)}.`,
    tone: table.fresh < BLIND_SURPRISE ? 'good' : 'warn',
  };
}

function memoryHint(s: LanguageSnapshot): LiveHint {
  if (s.read === 0) return { text: 'Nothing read yet: every drawer of every table is empty.', tone: 'info' };
  const table = s.tables[s.memory - 1];
  if (!s.readingDone || !table) {
    return { text: `${count(s.read)} of ${count(s.toRead)} letters read, into all five tables at once.`, tone: 'info' };
  }
  const best = bestTable(s.tables)!;
  const filled = `${count(table.filled)} of ${count(table.possible)} drawers hold a tally`;
  if (table === best) {
    return {
      text: `${filled}. Surprise on new words is ${score(table.fresh)}, the lowest of the five tables.`,
      tone: 'good',
    };
  }
  const empty = table.empty >= 0.001 ? ` ${percent(table.empty)} of letters in new words ask for an empty one.` : '';
  return {
    text: `${filled}.${empty} Surprise is ${score(table.train)} on the words it read and ${score(table.fresh)} on new ones; ${letters(best.memory)} of memory gives ${score(best.fresh)}.`,
    tone: table.memory > best.memory ? 'warn' : 'info',
  };
}

function networkHint(s: LanguageSnapshot): LiveHint {
  const together = vowelsTogether(s.vowelNeighbours);
  const vowels = `${together} of 5 vowels have a vowel or Y as their closest letter.`;
  if (s.networkStep === 0) return { text: `Untrained: 27 letters with random numbers. ${vowels}`, tone: 'info' };
  if (!s.networkDone) {
    return {
      text: `Step ${s.networkStep} of ${NETWORK_STEPS}. Surprise on a sample of new words: ${score(s.networkFresh)}. ${vowels}`,
      tone: 'info',
    };
  }
  const same = s.finished[MAX_MEMORY - 1];
  const best = bestTable(s.finished)!;
  const versusSame = s.networkFresh < same.fresh ? 'better than' : 'no better than';
  const versusBest = s.networkFresh < best.fresh ? 'The network beats' : 'The network does not beat';
  return {
    text: `${vowels} Surprise on new words is ${score(s.networkFresh)}, ${versusSame} the ${score(same.fresh)} of the table that also remembers 5. ${versusBest} the best table, ${letters(best.memory)} at ${score(best.fresh)}.`,
    tone: s.networkFresh < same.fresh ? 'good' : 'warn',
  };
}

function trainingFirst(s: LanguageSnapshot): LiveHint {
  return s.networkStep === 0
    ? { text: 'The network is untrained. RUN trains it first, then goes on with this beat.', tone: 'info' }
    : { text: `Training the network first: step ${s.networkStep} of ${NETWORK_STEPS}.`, tone: 'info' };
}

function writingHint(s: LanguageSnapshot): LiveHint {
  const { copied, real, invented } = s.written;
  const total = copied + real + invented;
  if (total === 0) {
    return { text: 'Nothing written yet. The bars show the shares the first letter will be drawn from.', tone: 'info' };
  }
  if (total < WORDS_TO_WRITE) {
    const word = s.lastWord!;
    const what = { copied: 'copied from the words it read', real: 'a real word it was never shown', invented: 'not on the list' }[word.kind];
    return { text: `${word.word.toUpperCase()}: ${what}. ${total} of ${WORDS_TO_WRITE} words written.`, tone: 'info' };
  }
  return {
    text: `${total} words: ${copied} copied, ${real} real ones it was never shown, ${invented} invented.`,
    tone: copied > total / 2 ? 'warn' : 'good',
  };
}

function edgeHint(s: LanguageSnapshot): LiveHint {
  const word = s.question.letters.map((token) => letterName(token).toUpperCase()).join('');
  const where = s.place === OUTSIDE_PLACE ? 'No hand is on the changed letter.' : 'A hand is on the changed letter.';
  if (s.tried === 0) return { text: `${word}: what comes next? ${where}`, tone: 'info' };
  const moved =
    s.moved === 0 ? 'no bar has moved at all' : `the bar that moved most changed by ${Math.round(s.moved * 100)} points of 100`;
  return {
    text: `${s.tried} of 26 tried: ${moved}. ${where}`,
    tone: !s.sweepDone ? 'info' : s.moved === 0 ? 'warn' : 'good',
  };
}
