import type { Chapter05BeatId, ChapterBeatSpec, ChapterDigression } from '../types';

/*
 * Every number in this file is either measured by the chapter's own engine at seed 1958 over
 * random starts 0 to 9, or worked out from AlexNet's published layer shapes. Each one is pinned
 * by a test in `alexNet.test.ts`; change the engine and the tests say which sentence is stale.
 */

const INPUT_SIDE_DIGRESSION: ChapterDigression = {
  buttonLabel: 'DIGRESSION · 224 OR 227?',
  era: '2012 · A KNOWN SLIP IN THE PAPER',
  title: 'THE INPUT THAT DOES NOT DIVIDE',
  equation: 'positions = (picture side − kernel side) / stride + 1',
  sections: [
    {
      heading: 'WHAT THE PAPER SAYS',
      body: 'The paper gives the input as 224 × 224 pixels and draws the first layer’s maps as 55 × 55.',
    },
    {
      heading: 'WHAT THE ARITHMETIC SAYS',
      body: 'An 11-pixel kernel moved 4 pixels at a time over 224 pixels fits (224 − 11) / 4 + 1 = 54.25 times, which is not a whole number of positions. Over 227 pixels it fits (227 − 11) / 4 + 1 = 55 times exactly.',
    },
    {
      heading: 'WHAT THIS DRAWING USES',
      body: '227, the size at which every layer comes out as the paper draws it. Every other number on the stage follows from the kernel sizes and step lengths by the same formula.',
    },
  ],
};

export const CHAPTER_05_BEATS: readonly ChapterBeatSpec<Chapter05BeatId>[] = [
  {
    id: '01-position',
    code: '01',
    shortLabel: 'ONE PLACE ONLY',
    era: 'THE DENSE LAYER · EVERY PIXEL WIRED TO EVERY NEURON',
    title: 'A WEIGHT KNOWS ONE PIXEL',
    lede: 'Teach a dense network four kinds of stroke on the left half of a picture, then show it the same strokes on the right half.',
    equation: 'ŷ = softmax(V·ReLU(W·x + b) + c)',
    equationParts: [
      {
        text: 'ŷ',
        label: 'ŷ · answer',
        gloss: 'The kind of stroke the network names for one picture: upright, level, rising or falling.',
      },
      { text: ' = ' },
      {
        text: 'softmax',
        label: 'softmax(·)',
        gloss: 'Turns four scores into four shares that add up to 1. The largest share is the answer. They are the four bars beside the enlarged picture.',
      },
      { text: '(V·' },
      {
        text: 'ReLU(W·x + b)',
        label: 'ReLU(W·x + b) · hidden layer',
        gloss: '32 neurons, each with one weight for every one of the 256 pixels. Six of them are drawn under the wall, a weight per pixel.',
      },
      { text: ' + c)' },
    ],
    narrative: [
      'Each picture is 16 × 16 grey pixels holding one stroke five pixels long: upright, level, rising or falling. The network must say which. It is the kind of network the book has used so far: a [[dense layer|dense-layer]] of 32 [[ReLU|relu]] neurons wired to all 256 pixels, then four answers, 8,356 weights in all.',
      'It trains on 240 pictures whose strokes all lie in the left half of the field. The wall shows 240 pictures it never trained on, 120 with the stroke in the left half and 120 with it in the right half, red where the network names the stroke wrongly.',
      'Over ten random starts it ends up naming 236 to 240 of its 240 training pictures correctly, 57 to 69 of the 120 new left-half pictures, and 21 to 28 of the 120 right-half pictures. A guess gets 30.',
      'A weight in this network belongs to one pixel. What it learns about an upright stroke in one spot says nothing about an upright stroke one pixel over. Set TRAINING STROKES to EVERYWHERE and the same 240 pictures cover twice the ground: the two halves then come out alike, at 49 to 58 and 50 to 57 of 120.',
    ],
    prompt:
      'PRESS RUN. Every run gets 160 steps. Watch the left block clear only in part while the right block stays red, then set TRAINING STROKES to EVERYWHERE and run again. Point at any picture to see the network’s four answers for it.',
    defaultView: 'top',
  },
  {
    id: '02-window',
    code: '02',
    shortLabel: 'THE WINDOW',
    era: '1980 · FUKUSHIMA · 1989 · LECUN',
    title: 'ONE SMALL PATTERN, TRIED EVERYWHERE',
    lede: 'A kernel is a small picture of what to look for, and sliding it over the whole picture asks the same question at every position.',
    equation: 'map(x, y) = Σᵢⱼ k(i, j)·picture(x + i, y + j)',
    equationParts: [
      {
        text: 'map(x, y)',
        label: 'map(x, y) · one total',
        gloss: 'The total for the window whose top-left corner is at (x, y). The amber cell of the map on the right is the one being filled in.',
      },
      { text: ' = Σᵢⱼ ' },
      {
        text: 'k(i, j)',
        label: 'k(i, j) · kernel weight',
        gloss: 'One of the kernel’s 25 weights. These are set by hand: +1 along one stroke and −¼ everywhere else.',
      },
      { text: '·' },
      {
        text: 'picture(x + i, y + j)',
        label: 'picture(x + i, y + j) · pixel under the window',
        gloss: 'The brightness of the pixel lying under that weight. The 25 pixels under the window are shown enlarged below the kernel.',
      },
    ],
    narrative: [
      'The [[kernel]] here is 5 × 5 weights set by hand: +1 along one stroke and −¼ on the other twenty, so that a blank patch and an evenly lit patch both total zero.',
      'Lay it on the picture, multiply each weight by the pixel under it and add the 25 products. That total goes into the [[map|feature-map]] at the window’s position; a total below zero is recorded as zero. Then the window moves one pixel and the sum is done again: 12 positions across and 12 down, 144 totals. The whole sweep is a [[convolution]].',
      'The picture is a square with one falling diagonal. The upright kernel reaches 5, the most it can, along the two upright sides; the level kernel does the same along the top and bottom, and the falling kernel along the diagonal. The rising kernel never totals more than 1.5, because the picture has no rising stroke in it.',
      'The same 25 weights are used at all 144 positions. That is [[weight sharing|weight-sharing]]: whatever the kernel can recognise, it recognises wherever it happens to be.',
    ],
    prompt:
      'PRESS RUN to slide the window over the picture, or STEP to move it one position and check the total by eye. Then choose another KERNEL and sweep again.',
    defaultView: 'top',
  },
  {
    id: '03-kernels',
    code: '03',
    shortLabel: 'LEARNED KERNELS',
    era: '1989 · LECUN · BACKPROPAGATION MEETS THE SLIDING WINDOW',
    title: 'LET TRAINING WRITE THE KERNELS',
    lede: 'Start six kernels from random weights and train them on the same left-half pictures: they turn into strokes, and the network reads the right half as well as the left.',
    equation: 'ŷ = softmax(V·max ReLU(k ∗ x + b) + c)',
    equationParts: [
      { text: 'ŷ = softmax(V·' },
      {
        text: 'max',
        label: 'max · keep the strongest',
        gloss: 'Of the 144 values in a kernel’s map, only the largest is kept. The white box on each map marks it. Where it was found is thrown away.',
      },
      { text: ' ' },
      {
        text: 'ReLU(k ∗ x + b)',
        label: 'ReLU(k ∗ x + b) · one kernel’s map',
        gloss: 'One kernel slid over the whole picture, as in the last beat: 25 weights and a bias, used at all 144 positions. The six kernels are the cyan and magenta tiles under the wall.',
      },
      { text: ' + c)' },
    ],
    narrative: [
      'This network has six 5 × 5 kernels. Each slides over the picture and makes a map; the network then keeps only the largest value in each map, a step called [[max pooling|max-pooling]], and a last layer turns those six numbers into four answers. That is 184 weights against the dense network’s 8,356.',
      'It gets the same 240 left-half pictures and the same 160 steps. Over ten random starts it ends up naming 115 to 120 of the 120 new left-half pictures correctly and 111 to 120 of the 120 right-half pictures, a half in which it has never seen a stroke. Both scores pass 108 of 120 within the first 35 steps.',
      'Under the wall are the kernels themselves, corrected by [[backpropagation]] like any other weights. They begin as noise and end as pictures of strokes. The label under each names the kind of stroke it responds to most, measured on the 240 pictures of the wall. Some kernels double up on one kind, and now and then one falls SILENT and is never used.',
      'Below each kernel is its map for the picture at the right, with a box on the strongest response. Point at pictures in either block: the box follows the stroke across the field, and what the last layer receives depends on which stroke it is, not on where it lies. That was not learned. It is how the network is built.',
    ],
    prompt:
      'PRESS RUN and watch both blocks clear. Then set NETWORK to DENSE to run the other network on the same pictures, and compare the two weight counts.',
    defaultView: 'top',
  },
  {
    id: '04-neighbours',
    code: '04',
    shortLabel: 'WHAT IT SEES',
    era: '2012 · KRIZHEVSKY, SUTSKEVER & HINTON · NEAREST NEIGHBOURS',
    title: 'TWO WAYS OF BEING ALIKE',
    lede: 'Ask which pictures are most like a given one, first by comparing pixels and then by comparing the six numbers the network makes of each picture.',
    equation: 'd(a, b) = Σₖ (fₖ(a) − fₖ(b))²',
    equationParts: [
      {
        text: 'd(a, b)',
        label: 'd(a, b) · distance',
        gloss: 'How unlike two pictures are. The five pictures with the smallest distance to the chosen one fill each row.',
      },
      { text: ' = Σₖ (' },
      {
        text: 'fₖ(a)',
        label: 'fₖ(a) · one of the six numbers',
        gloss: 'The strongest response of kernel k anywhere in picture a. The six of them are the green bars beside the chosen picture.',
      },
      { text: ' − fₖ(b))²' },
    ],
    narrative: [
      'The AlexNet paper used this test on photographs: take the list of numbers a trained network computes just before its answer, and find the photographs whose lists lie closest. They were photographs of the same kind of thing, although pixel for pixel they had little in common.',
      'Here the list is six numbers long, the strongest response of each kernel. The gallery holds 60 new pictures with strokes anywhere in the field. Comparing pixel with pixel, 19 of the 60 have a closest match of their own kind: two pictures of one stroke in two places share almost no bright pixels.',
      'Comparing the six numbers, all 60 do, in every one of ten random starts, once the network is trained. Before any training the count is already 47 to 58, because six random kernels slid over a picture ignore where the stroke lies just as trained ones do. Training sharpens what each kernel responds to; the sliding window and the maximum do the rest.',
      'A list like this is called an [[embedding]]: a description of the input in which things the network treats as alike lie close together.',
    ],
    prompt:
      'POINT AT a picture in the gallery, or use the PICTURE buttons, and compare the two rows. Do it before training, then PRESS RUN and look again.',
    defaultView: 'top',
  },
  {
    id: '05-alexnet',
    code: '05',
    shortLabel: 'ALEXNET',
    era: '2012 · KRIZHEVSKY, SUTSKEVER & HINTON · IMAGENET',
    title: 'THE SAME IDEA AT 60 MILLION WEIGHTS',
    lede: 'AlexNet is five layers of sliding kernels followed by three dense layers, drawn here with every layer to one scale.',
    equation: 'positions = (side − kernel) / stride + 1',
    equationParts: [
      {
        text: 'positions',
        label: 'positions · the side of the map',
        gloss: 'How many places the window can stand along one side of the picture. It is the side of each block on the stage.',
      },
      { text: ' = (side − kernel) / ' },
      {
        text: 'stride',
        label: 'stride · how far the window moves',
        gloss: 'Pixels the window moves between one position and the next. The first layer moves 4 at a time: (227 − 11) / 4 + 1 = 55.',
      },
      { text: ' + 1' },
    ],
    narrative: [
      'In 2012 this network’s entry won the [[ImageNet|imagenet]] contest: 1.2 million training photographs, 1,000 kinds of object, five guesses allowed for each test photograph. It was wrong on 15.3% of them. The second-best entry was wrong on 26.2%.',
      'Each block is the output of one layer: its side is the number of window positions and its width the number of kernels. The first layer slides 96 kernels of 11 × 11 pixels over a 227 × 227 colour photograph, four pixels at a time, which leaves 55 positions each way. Further in, the grid shrinks from 55 to 27 to 13 while the kernels grow from 96 to 384.',
      'The bars underneath count weights. The five kernel layers hold 2,334,080 of them. The three [[dense layers|dense-layer]] at the end hold 58,631,144, which is 96.2% of the network’s 60,965,224.',
      'It trained for five to six days on two graphics cards with 3 GB of memory each, and was split across them, which is why in three of the kernel layers each kernel reads only half of the maps below it. The paper shows the 96 kernels of the first layer: edges at many angles and blobs of colour. They are what the six kernels of this chapter learned, found in photographs instead of strokes.',
    ],
    digression: INPUT_SIDE_DIGRESSION,
    prompt:
      'PRESS STEP to walk from the photograph to the 1,000 answers one layer at a time, or choose a LAYER. ISO shows the blocks in depth.',
    defaultView: 'top',
  },
];
