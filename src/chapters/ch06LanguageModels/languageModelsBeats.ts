import type { Chapter06BeatId, ChapterBeatSpec, ChapterDigression } from '../types';

/*
 * Every number in this file is measured by the chapter's own engine on the deal of words made
 * at seed 1958, the network's over random starts 0 to 9. Each one is pinned by a test in
 * `languageModels.claims.test.ts`, and `scripts/language-models-measure.ts` prints the ranges; change the engine or the word list and the tests say which
 * sentence is stale.
 */

const SURPRISE_DIGRESSION: ChapterDigression = {
  buttonLabel: 'DIGRESSION · MEASURING SURPRISE',
  era: '1948 · SHANNON',
  title: 'WHAT A SCORE OF 2.45 MEANS',
  equation: 'surprise = −ln(share given to the letter that came)',
  sections: [
    {
      heading: 'FROM SHARE TO SURPRISE',
      body: 'Give the right letter a share of 1 and the surprise is 0. Give it one part in 27 and the surprise is 3.30. The smaller the share, the larger the surprise. The score is the average over every letter of every new word.',
    },
    {
      heading: 'FROM SURPRISE BACK TO LETTERS',
      body: 'Raise e to the surprise and you get a number of letters. A score of 3.30 is as good as choosing blindly among 27 letters, and 2.45 is as good as choosing blindly among about 12.',
    },
    {
      heading: 'WHY NO SHARE IS EVER ZERO',
      body: 'A letter given no share at all would bring an infinite surprise when it came. So every drawer starts with a tenth of a tally for each letter. When a table writes words of its own it uses the real tallies only.',
    },
  ],
};

const LIST_DIGRESSION: ChapterDigression = {
  buttonLabel: 'DIGRESSION · THE WORDS USED HERE',
  era: 'SCOWL · KEVIN ATKINSON',
  title: 'WHERE THE WORDS COME FROM',
  sections: [
    {
      heading: 'THE LIST',
      body: '24,309 English words of three to eight letters, from the small size of SCOWL, a collection of word lists made for spelling checkers. Words on its lists of slurs and swear words are left out, and a model that spells one has its word thrown away.',
    },
    {
      heading: 'HOW THEY ARE DEALT',
      body: 'The words are shuffled once. Every model here learns from the same 8,000 and is scored on the same 3,000 others. The rest are used only to tell a real word from an invented one.',
    },
    {
      heading: 'WHAT “INVENTED” MEANS',
      body: 'Not on this list. A longer dictionary knows some of the words counted here as invented, and every word of two letters or of nine and more counts as invented too.',
    },
  ],
};

export const CHAPTER_06_BEATS: readonly ChapterBeatSpec<Chapter06BeatId>[] = [
  {
    id: '01-pairs',
    code: '01',
    shortLabel: 'COUNT PAIRS',
    era: '1913 · MARKOV · 1948 · SHANNON',
    title: 'GUESS THE NEXT LETTER BY COUNTING',
    lede: 'Read words one letter at a time, keep a tally of which letter follows which, and the tallies become guesses.',
    equation: 'share(next | last) = tallies(last, next) / tallies(last)',
    equationParts: [
      {
        text: 'share(next | last)',
        label: 'share(next | last)',
        gloss: 'How likely the machine thinks each letter is to come next, given the letter under its hand. The 27 bars behind the board.',
      },
      { text: ' = ' },
      {
        text: 'tallies(last, next)',
        label: 'tallies(last, next)',
        gloss: 'How often this pair of letters has gone by. One column of the field: its row is the letter before, its place in the row is the letter after.',
      },
      { text: ' / ' },
      { text: 'tallies(last)', label: 'tallies(last)', gloss: 'All the tallies in that row, so that the 27 shares add up to 1.' },
    ],
    narrative: [
      'In 1913 Andrei Markov took 20,000 letters of Pushkin’s Eugene Onegin and counted by hand how often vowels and consonants follow one another. Claude Shannon used tables of the same kind in 1948 to measure English. Counting like this makes the simplest [[language model|language-model]]: something that gives every possible next letter a share.',
      'This machine reads 8,000 words. Its one hand touches a letter, the next letter arrives, and the column for that pair grows by one. A dot marks the start and the end of a word, so there are 27 signs to guess among.',
      'The score is the average [[surprise]] on 3,000 new words. Blind guessing scores 3.30. After reading everything, this table scores 2.45. Some rows are nearly certain: in all 106 words with a Q, a U came next.',
    ],
    digression: SURPRISE_DIGRESSION,
    prompt:
      'PRESS STEP to read one letter slowly: the bars show the guess, then the arm brings the letter that came, white if the tallest bar had it and red if not. Then PRESS RUN to read all 8,000 words.',
    defaultView: 'iso',
  },
  {
    id: '02-memory',
    code: '02',
    shortLabel: 'MORE MEMORY',
    era: '1948 · SHANNON’S LONGER TABLES',
    title: 'MORE MEMORY, EMPTIER DRAWERS',
    lede: 'Remembering more letters makes sharper guesses, until one question in five is about letters it has never seen together.',
    equation: 'drawers = 27ⁿ',
    equationParts: [
      {
        text: 'drawers',
        label: 'drawers',
        gloss: 'One drawer of 27 tallies for every possible run of letters the machine can remember.',
      },
      { text: ' = ' },
      {
        text: '27ⁿ',
        label: '27ⁿ · n letters of memory',
        gloss: 'n is the number of hands. 27 drawers for one letter, 729 for two, 19,683 for three, 531,441 for four, 14,348,907 for five.',
      },
    ],
    narrative: [
      'Give the machine more hands. With three it no longer asks what follows A, but what follows C, H and A. All the hands together pick one drawer, and the drawer holds the tallies for exactly those letters.',
      'Each extra hand multiplies the drawers by 27, and the 8,000 words stay the same. With five hands there are 14,348,907 drawers, of which 18,822 get a tally. One question in five from a new word then opens an empty drawer, and the machine is back to blind guessing.',
      'So the two scores part. On the words it has read, the surprise falls from 2.43 to 1.65 with four hands. On new words it is best with three hands, at 2.12, and with five it is 2.50, worse than with one. The table has learned its words, not how words are made: this is [[overfitting]].',
    ],
    digression: LIST_DIGRESSION,
    prompt:
      'PRESS RUN to fill all five tables from the same words, then choose 1 to 5 letters of MEMORY. The field shows 729 letters of new words: tall is a good guess, red is an empty drawer. NEXT QUESTION asks about one of them.',
    defaultView: 'iso',
  },
  {
    id: '03-learned',
    code: '03',
    shortLabel: 'LEARNED LETTERS',
    era: '2003 · BENGIO AND COLLEAGUES',
    title: 'LETTERS BECOME NUMBERS',
    lede: 'Describe each letter by a few learned numbers, and what the network learns about one letter helps it with others like it.',
    equation: 'shares = softmax(V·tanh(W·[e₁ … e₅] + b) + c)',
    equationParts: [
      { text: 'shares', label: 'shares', gloss: 'The 27 bars: what the network gives each letter.' },
      { text: ' = ' },
      { text: 'softmax', label: 'softmax(·)', gloss: 'Turns 27 scores into 27 shares that add up to 1.' },
      { text: '(V·' },
      {
        text: 'tanh(W·',
        label: 'tanh(W·… + b) · 64 units',
        gloss: 'The trunk. Each of its 64 units adds up all forty numbers with weights of its own. Cyan is positive, magenta negative.',
      },
      {
        text: '[e₁ … e₅]',
        label: 'e₁ … e₅ · forty numbers',
        gloss: 'Eight numbers for each of the five letters under the hands, side by side on the rail. The same letter brings the same eight numbers to every hand.',
      },
      { text: ' + b) + c)' },
    ],
    narrative: [
      'In 2003 Yoshua Bengio and colleagues replaced the drawers with a network. They did it for words; here it is done for letters. Each letter gets eight numbers, its [[embedding]]. The five hands bring forty numbers to 64 [[tanh]] units, and those give the 27 shares. That is 4,595 [[weights]] in place of 14 million drawers.',
      'The numbers start random, and [[backpropagation]] adjusts them together with the rest. Letters that are followed by similar things end up with similar numbers. Over ten random starts, three to five of the five vowels end with another vowel, or Y, as their closest letter.',
      'With five letters of memory the table scored 2.50 on new words. The network scores 2.14 to 2.15, because nothing it is asked is an empty drawer. It does not beat counting outright: the table with three letters of memory scores 2.12, a little better.',
    ],
    prompt:
      'PRESS RUN to make 4,000 corrections, 64 letters each. Watch the vowels on the map and the score on the chart. PRESS STEP for ten corrections played slowly: letters slide forward as numbers, up the trunk and out to the bars.',
    defaultView: 'iso',
  },
  {
    id: '04-write',
    code: '04',
    shortLabel: 'REAL OR INVENTED',
    era: 'THE MODEL RUN FORWARDS',
    title: 'LET IT WRITE',
    lede: 'Draw a letter by its share, put it down, and ask again: a machine that guesses the next letter is a machine that writes.',
    equation: 'word = draw, place, ask again … until ·',
    equationParts: [
      {
        text: 'word',
        label: 'word',
        gloss: 'What is on the board when the end mark is drawn.',
      },
      { text: ' = ' },
      {
        text: 'draw',
        label: 'draw',
        gloss: 'Pick one letter at random, each with the chance its bar shows. The tallest bar wins often, not always, which is why no two words need be alike.',
      },
      { text: ', place, ask again … until ·' },
    ],
    narrative: [
      'Nothing new is needed to write. Draw a letter by its share, put it on the board, move the hands along one place, and ask again. When the dot is drawn, the word is finished.',
      'Each word goes on one of three shelves: copied from the 8,000 words it read, real but never shown to it, or invented. Of 200 words the five-letter table writes 170 that it read. It repeats its words more than it writes.',
      'Over ten random starts the network copies 4 to 10 of its 200 words and writes 4 to 13 real ones it was never shown. The other 180 to 190 are invented. The one-letter table invents as many, but 102 of its 200 words are shorter or longer than any it read. Of the network’s, 14 to 42 are.',
    ],
    digression: LIST_DIGRESSION,
    prompt:
      'PRESS RUN to write 200 words, or STEP for one. If the network has not been trained yet, RUN trains it first. Then choose another WRITER and compare the three shelves.',
    defaultView: 'iso',
  },
  {
    id: '05-edge',
    code: '05',
    shortLabel: 'THE EDGE',
    era: 'WHAT FIVE HANDS CANNOT REACH',
    title: 'THE LETTER NO HAND TOUCHES',
    lede: 'The machine cannot use what it does not touch, and here the letter it needs is one place too far back.',
    equation: 'shares = f(last five letters)',
    equationParts: [
      { text: 'shares', label: 'shares', gloss: 'The 27 bars. The thin cyan bars behind them are the shares before any letter was changed.' },
      { text: ' = f(' },
      {
        text: 'last five letters',
        label: 'last five letters',
        gloss: 'The only thing the network is given. The sixth letter back is on the board, but it is not in the sum.',
      },
      { text: ')' },
    ],
    narrative: [
      'PRISONE goes on to R, and POISONE goes on to D. The last five letters are the same in both, ISONE. What decides is the letter before them, R or O, and no hand is on it.',
      'Change that letter to each of the other 25 in turn. Not one bar moves, whatever the letter, because the network is never told. Change a letter it does touch and the bars jump: over ten random starts, the one that moves most goes up or down by 16 to 87 points in 100.',
      'More hands would only move the edge. Every hand brings eight more numbers and weights for its own place, and there is always a letter just beyond. The next chapter keeps every letter within reach and lets the machine choose where to look: [[attention]].',
    ],
    prompt:
      'PRESS RUN to try every letter in the sixth place back. Then choose a LETTER TO CHANGE that a hand does touch and run again.',
    defaultView: 'iso',
  },
];
