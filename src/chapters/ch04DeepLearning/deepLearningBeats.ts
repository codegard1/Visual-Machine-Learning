import type { Chapter04BeatId, ChapterBeatSpec, ChapterDigression } from '../types';

const COUNTING_PIECES_DIGRESSION: ChapterDigression = {
  buttonLabel: 'DIGRESSION · COUNTING THE PIECES',
  era: '2014 · MONTÚFAR, PASCANU, CHO & BENGIO',
  title: 'HOW MANY FLAT PIECES CAN A NETWORK MAKE?',
  equation: 'one layer:  (n² + n + 2) / 2      four layers of 16:  8⁶ · 137',
  sections: [
    {
      heading: 'ONE LAYER ADDS',
      body: 'A ReLU network is flat between its folds, so its surface is a patchwork of flat pieces. One layer of n neurons draws n straight lines, and n lines cut a plane into at most (n² + n + 2) / 2 pieces: 37 for 8 neurons, 28,921 for 240.',
    },
    {
      heading: 'MORE LAYERS MULTIPLY',
      body: 'A further layer folds the sheet that is already folded, so every piece made so far can be cut again. On a 2D map, four layers of 16 neurons can reach 8⁶ · 137, which is more than 35 million pieces, from 64 neurons.',
    },
    {
      heading: 'WHAT TRAINING ACTUALLY USES',
      body: 'Trained networks use a small fraction of either limit (Hanin & Rolnick, 2019), and the wide layer already has far more pieces than this map has parcels. What it lacks is the right shape: each of its pieces is bounded by lines that cross the whole map, while a deep network can bend a fold around one parcel.',
    },
  ],
};

export const CHAPTER_04_BEATS: readonly ChapterBeatSpec<Chapter04BeatId>[] = [
  {
    id: '01-border',
    code: '01',
    shortLabel: 'THE BORDER',
    era: 'BAARLE · A BORDER DRAWN PARCEL BY PARCEL',
    title: 'A BORDER NO LINE CAN DRAW',
    lede: 'In the village of Baarle, Belgium and the Netherlands interlock in 23 parcels, and the network must learn which country every point belongs to.',
    equation: 'ŷ = sign(v·ReLU(W·x + b) + c)',
    equationParts: [
      {
        text: 'ŷ',
        label: 'ŷ · answer',
        gloss: 'The network’s answer for one point of the map, shown as the colour wash: amber for Belgium, green for the Netherlands.',
        sceneKey: 'wash',
      },
      { text: ' = ' },
      {
        text: 'sign',
        label: 'sign(·)',
        gloss: 'Above zero the answer is Belgium, below zero the Netherlands. The cyan line is where the total is exactly zero: the border the network has drawn.',
        sceneKey: 'cut',
      },
      { text: '(v·' },
      {
        text: 'ReLU(W·x + b)',
        label: 'ReLU(W·x + b) · hidden layer',
        gloss: 'Eight neurons. Each one stays at zero on one side of a straight line across the map and rises on the other side. Those lines are the thin green folds.',
        sceneKey: 'folds',
      },
      { text: ' + c)' },
    ],
    narrative: [
      'The pale linework is the surveyed border of Baarle. Sixteen Belgian parcels, H1 to H16, lie inside the Netherlands, and seven Dutch parcels, N1 to N7, lie inside those. Each one is an [[enclave]].',
      'The network is given a point’s two coordinates and must name its country. It learns from 6,000 surveyed points, half from each side, and one [[hidden layer|hidden-layer]] of eight [[ReLU|relu]] neurons gives it eight straight [[fold lines|hinge-line]] to work with.',
      'Two scores sit on the floor: the share of the map it gets right, and how many parcels it has outlined. A parcel counts once the network is right about most of its inside and most of a narrow band around it, so one generous blob outlines nothing.',
    ],
    prompt:
      'PRESS RUN. Every run gets the same 200 steps. Watch eight straight folds try to follow a border with 23 parcels, then read the two scores.',
    defaultView: 'top',
  },
  {
    id: '02-wide',
    code: '02',
    shortLabel: 'GO WIDE',
    era: '1989 · CYBENKO · UNIVERSAL APPROXIMATION',
    title: 'ENOUGH NEURONS, IN THEORY',
    lede: 'One hidden layer can draw any border if it is wide enough, but each extra neuron only buys one more straight fold.',
    equation: 'ŷ = sign(Σⱼ vⱼ·ReLU(wⱼ·x + bⱼ) + c),  j = 1 … H',
    equationParts: [
      { text: 'ŷ = sign(' },
      {
        text: 'Σⱼ vⱼ·',
        label: 'Σⱼ vⱼ · weighted sum',
        gloss: 'The output adds up all H neurons, each scaled by its own weight vⱼ. A single layer can only add its folds together.',
      },
      {
        text: 'ReLU(wⱼ·x + bⱼ)',
        label: 'ReLU(wⱼ·x + bⱼ) · one neuron',
        gloss: 'Neuron j: zero on one side of one straight line, rising on the other. However many neurons there are, each fold runs straight across the whole map.',
        sceneKey: 'folds',
      },
      { text: ' + c),  j = 1 … ' },
      {
        text: 'H',
        label: 'H · width',
        gloss: 'The number of neurons in the layer: 8, 32 or 240 here.',
      },
    ],
    narrative: [
      'The [[universal approximation|universal-approximation]] theorem promises that a single hidden layer can fit any border, given enough neurons. It does not say how many are enough, or whether training will find them.',
      'Raise the [[width]] from 8 to 32 to 240 neurons. Every fold is still one straight line from edge to edge, so a fold placed to trim one parcel also cuts through everything else in its path.',
      'Thirty times the neurons buy a few points of accuracy. The wash hugs the large shapes more closely, yet the small parcels stay swallowed or ignored.',
    ],
    prompt:
      'RUN each width in turn: 1 × 8, 1 × 32, 1 × 240. The scoreboard keeps the last four finished runs so you can compare them.',
    defaultView: 'top',
  },
  {
    id: '03-depth',
    code: '03',
    shortLabel: 'GO DEEP',
    era: '2014 · MONTÚFAR ET AL. · LINEAR REGIONS',
    title: 'FOLD THE FOLDS',
    lede: 'Spend about as many weights on four narrow layers instead, and each layer folds what the layer before it already folded.',
    equation: 'h₁ = ReLU(W₁·x + b₁),  hₖ = ReLU(Wₖ·hₖ₋₁ + bₖ),  ŷ = sign(v·h₄ + c)',
    equationParts: [
      {
        text: 'h₁ = ReLU(W₁·x + b₁)',
        label: 'h₁ · first layer',
        gloss: 'Sixteen neurons read the map coordinates directly. Their folds are sixteen straight lines, drawn in green.',
        sceneKey: 'folds',
      },
      { text: ',  ' },
      {
        text: 'hₖ = ReLU(Wₖ·hₖ₋₁ + bₖ)',
        label: 'hₖ · every later layer',
        gloss: 'Each later layer reads the layer below it, which is already folded. Its own folds bend wherever they cross an earlier one. They are drawn in blue, violet and magenta, layer by layer.',
        sceneKey: 'folds',
      },
      { text: ',  ' },
      {
        text: 'ŷ = sign(v·h₄ + c)',
        label: 'ŷ · answer',
        gloss: 'The last layer’s sixteen outputs are added up. The cyan line is where that total crosses zero.',
        sceneKey: 'cut',
      },
    ],
    narrative: [
      'Both networks here have about 900 [[weights]]. WIDE spends them on one layer of 240 neurons. DEEP spends them on four layers of 16: a quarter of the neurons.',
      'A neuron in the second layer reads outputs that are already folded, so its own fold line bends each time it crosses an earlier fold. A few layers up, one neuron’s fold can turn corners and close around a single parcel, which no straight line can do.',
      '[[Depth|depth]] multiplies where width only adds: every new layer can fold again each [[flat piece|linear-region]] the layers below it made. Given about as many weights and the same 200 steps, the deep network outlines parcels the wide one never separates.',
    ],
    digression: COUNTING_PIECES_DIGRESSION,
    prompt:
      'RUN WIDE 1 × 240, then DEEP 4 × 16, and compare them on the scoreboard. Drag LIFT to raise the wash into the folded sheet: its height is the network’s output, and the border is where it crosses the floor.',
    defaultView: 'iso',
  },
  {
    id: '04-build',
    code: '04',
    shortLabel: 'BUILD YOUR OWN',
    era: 'DEPTH × WIDTH · A BUDGET OF 1,500 WEIGHTS',
    title: 'SPEND YOUR WEIGHTS',
    lede: 'Choose how many layers and how wide, and the scoreboard shows what each shape made of the same 200 steps.',
    equation: 'weights = 3·W + (D − 1)·(W² + W) + W + 1',
    equationParts: [
      { text: 'weights = ' },
      {
        text: '3·W',
        label: '3·W · first layer',
        gloss: 'Each of the W neurons in the first layer has two weights, one per map coordinate, and a bias.',
      },
      { text: ' + ' },
      {
        text: '(D − 1)·(W² + W)',
        label: '(D − 1)·(W² + W) · every further layer',
        gloss: 'Each further layer connects all of its W neurons to all W neurons below, plus a bias each. This term is why depth is not free.',
      },
      { text: ' + ' },
      {
        text: 'W + 1',
        label: 'W + 1 · output',
        gloss: 'One output neuron reads the last layer: W weights and a bias.',
      },
    ],
    narrative: [
      'A layer of W neurons stacked on another costs W² + W weights. That is why four layers of 16 cost about as much as one layer of 240, and why the buttons that would break the budget are switched off.',
      'Try narrow and deep, wide and shallow, and the shapes in between. Depth alone is not enough: at 6 × 4 a run can stall, because a [[dead ReLU|dead-relu]] passes nothing on and four neurons per layer leave nothing to spare.',
      'Networks in use today make the same trade at scale: many layers of moderate width, with the [[skip connections|skip-connection]] and [[normalisation|layer-norm]] of Chapter 03 keeping the gradients alive on the way down.',
    ],
    prompt:
      'PICK A DEPTH AND A WIDTH, PRESS RUN, AND FILL THE SCOREBOARD. Which shape outlines the most parcels for the fewest weights?',
    defaultView: 'iso',
  },
];
