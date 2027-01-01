import type { Chapter02BeatId, ChapterBeatSpec, ChapterDigression } from '../types';

const LEAST_SQUARES_DIGRESSION: ChapterDigression = {
  buttonLabel: 'DIGRESSION · WHY LEAST SQUARES?',
  era: '1805 · LEGENDRE & GAUSS · OLS',
  title: 'LEAST SQUARES VS CHECKING EVERY WEIGHT',
  equation: 'w* = (XᵀX)⁻¹ Xᵀy',
  sections: [
    {
      heading: '1. WHY NOT CHECK EVERY WEIGHT?',
      body: 'Drawing this 3D surface checks a grid of (w₁, w₂) pairs. Testing 100 values per weight takes 100² = 10,000 checks for 2 weights — but 100¹⁰⁰⁰ for a small 1,000-weight network. Brute force explodes.',
    },
    {
      heading: '2. THE LEAST SQUARES SHORTCUT',
      body: 'Because L_MSE squares each error, a linear model forms one smooth bowl with a single bottom. Setting its slope ∇L = 0 gives the Normal Equation w* = (XᵀX)⁻¹Xᵀy — jumping straight to the exact best weights in one step.',
    },
    {
      heading: '3. WHY GRADIENT DESCENT STILL WINS AT SCALE',
      body: 'When a network has millions of weights or curved hidden layers, (XᵀX)⁻¹ is too huge or no closed-form formula exists. Squaring the error still gives a smooth slope −∇L, so gradient descent only evaluates one point per step.',
    },
  ],
};

export const CHAPTER_02_BEATS: readonly ChapterBeatSpec<Chapter02BeatId>[] = [
  {
    id: '01-staircase',
    code: '01',
    shortLabel: 'STEP CLIFF',
    era: '1960 · PERCEPTRON vs ADALINE',
    title: 'WHY STEP FUNCTIONS BLIND CALCULUS',
    lede: 'Hard 0-or-1 step errors create flat terraces with zero slope, so calculus has no clue which way is downhill.',
    equation: 'L₀/₁(w) = ∑ [ŷᵢ ≠ yᵢ]  (∇L = 0)   →   L_MSE(w) = (1/n)·∑(w₁xᵢ + w₂ − yᵢ)²',
    equationParts: [
      { text: 'L₀/₁(w) = ∑ [ŷᵢ ≠ yᵢ]', label: 'L₀/₁ · mistake count', gloss: 'Counts discrete misclassified points. Moving w slightly changes nothing until a point crosses the line.' },
      { text: '  (' },
      { text: '∇L = 0', label: '∇L = 0 · zero slope', gloss: 'On a flat terrace the gradient is zero, leaving gradient descent completely stuck.' },
      { text: ')   →   ' },
      { text: 'L_MSE(w)', label: 'L_MSE · mean squared error', gloss: 'The mean, over the six points, of how far each prediction is from its target, squared. It turns terraces into a smooth bowl.' },
      { text: ' = (1/n)·∑(w₁xᵢ + w₂ − yᵢ)²' },
    ],
    narrative: [
      'On the left, the floor shows weights (w₁, w₂) and height shows [[loss]] L(w); on the right is the live model line ŷ = w₁·x + w₂.',
      'Counting [[step-function|step-function]] mistakes makes flat terraces with vertical cliffs where the [[gradient]] ∇L is zero. Switching to [[mean squared error|mse]] melts those cliffs into a smooth slope.',
    ],
    prompt:
      'DRAG ◆ (w₁,w₂) across the terraces and watch the Data Fit line move on the right. Press STEP: nothing moves, because the slope is zero. Then click SMOOTH MSE BOWL to melt the cliffs into a continuous slope.',
    digression: LEAST_SQUARES_DIGRESSION,
    defaultView: 'iso',
  },
  {
    id: '02-bowl',
    code: '02',
    shortLabel: 'STEP SIZE',
    era: 'COUPLED SPACES · LEARNING RATE η',
    title: 'RIDING THE GRADIENT & OVERSHOOT',
    lede: 'The slope tells you which way is downhill, but the learning rate sets how far you leap.',
    equation: 'w ← w − η · ∇L(w)',
    equationParts: [
      { text: 'w', label: 'w · weights', gloss: 'Current position (w₁, w₂) on the loss surface.' },
      { text: ' ← w − ' },
      { text: 'η', label: 'η · learning rate', gloss: 'Step-size multiplier. On this bowl a step lands lower than it started as long as η stays under 0.98, which is 2 divided by the bowl’s steepest curvature, 2.04.' },
      { text: ' · ' },
      { text: '∇L(w)', label: '∇L(w) · gradient', gloss: 'Slope vector at w; subtracting it steps straight downhill.' },
    ],
    narrative: [
      'Widrow & Hoff’s 1960 ADALINE measured continuous error before thresholding, turning flat terraces into a smooth [[paraboloid]] where −[[gradient|gradient]] points downhill everywhere.',
      'Yet the gradient only gives direction, not distance. Too small a [[learning rate|learning-rate]] η creeps. Past η = 0.98 on this bowl, each leap across the steepest direction overshoots by more than the last, and the ball ends by climbing out.',
    ],
    prompt:
      'TRY THE FOUR STEP SIZES. From this start CREEP (0.08) arrives at step 18 and STEADY (0.32) at step 4. ZIG-ZAG (0.94) crosses the bottom on every step and still arrives at step 12. EXPLODE (1.12) lands higher each time and leaves the map at step 7. Then drag ◆ (w₁,w₂) and run them again.',
    digression: LEAST_SQUARES_DIGRESSION,
    defaultView: 'iso',
  },
  {
    id: '03-ravine',
    code: '03',
    shortLabel: 'THE RAVINE',
    era: 'ILL-CONDITIONED CURVATURE',
    title: 'TRAPPED IN A NARROW CANYON',
    lede: 'When one direction is far steeper than the other, the steep one limits the step size, and that step is tiny for the gentle one.',
    equation: 'κ = λ_max / λ_min = 12.8 / 0.12 ≈ 107   (−∇L ⊥ contours)',
    equationParts: [
      { text: 'κ = λ_max / λ_min = 12.8 / 0.12 ≈ 107', label: 'κ · condition number', gloss: 'The steepest curvature divided by the gentlest. Here the canyon is 107 times steeper across than along.' },
      { text: '   (' },
      { text: '−∇L ⊥ contours', label: '−∇L ⊥ contours', gloss: 'Downhill always points at right angles to the contour lines: mostly across the canyon, hardly at all along its floor.' },
      { text: ')' },
    ],
    narrative: [
      'Real networks rarely see round bowls. When one weight direction has a high [[condition number|condition-number]], the bowl stretches into a narrow canyon.',
      'Because gradients point at right angles to [[contour lines|contour]], −[[gradient|gradient]] aims almost straight across the canyon. The steep wall allows no step size above 0.156 (2 ÷ 12.8). Just under it, [[gradient descent|sgd]] bounces from wall to wall, and each step closes under 2% of the distance left along the floor.',
    ],
    prompt:
      'RUN THE THREE STEP SIZES. After 120 steps CRAWL (0.04) is still 1.35 from the minimum and WALL BOUNCE (0.148) is 0.28 from it. DIVERGE (0.162) leaves the map at step 9. Scrub RELIEF to 2D to see −∇L crossing the contour ovals, then go to Beat 04.',
    defaultView: 'iso',
  },
  {
    id: '04-optimizers',
    code: '04',
    shortLabel: 'OPTIMIZER RACE',
    era: '1964–2014 · POLYAK TO ADAM',
    title: 'MOMENTUM, SADDLES & ADAPTIVE STEPS',
    lede: 'Modern optimizers carry speed along the valley floor and shrink wild bounces on steep walls.',
    equation: 'v ← β·v − η·∇L  (Momentum)   ·   m̂ / (√v̂ + ε)  (Adam)',
    equationParts: [
      { text: 'v ← β·v − η·∇L', label: 'Momentum update', gloss: 'Blends past velocity (β·v) with the current downhill step so zig-zags cancel and valley speed builds.' },
      { text: '  (Momentum)   ·   ' },
      { text: 'm̂ / (√v̂ + ε)', label: 'Adam adaptive step', gloss: 'Divides each axis’s smoothed gradient m̂ by its recent scale √v̂, taming steep walls and boosting flat saddles.' },
      { text: '  (Adam)' },
    ],
    narrative: [
      'Polyak’s 1964 [[Momentum|momentum]] gives the weight ball inertia: opposing wall bounces cancel out while downhill canyon velocity compounds.',
      '[[RMSProp|rmsprop]] (2012) and [[Adam|adam]] (2014) divide each axis by its running gradient scale: shorter steps across a steep wall, longer ones where the slope is tiny. From the [[saddle|saddle]] ridge RMSProp is clear after 1 step and Adam after 3; [[SGD|sgd]] needs 20. Yet SGD settles first, at step 23, and Adam at 24.',
    ],
    prompt:
      'RUN THE RAVINE and read the order of arrival below. Then switch TERRAIN, or drag ◆ DROP START to move all four racers, and read it again.',
    defaultView: 'iso',
  },
];
