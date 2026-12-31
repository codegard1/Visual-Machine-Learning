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
    equation: 'L₀/₁(w) = ∑ [ŷᵢ ≠ yᵢ]  (∇L = 0)   →   L_MSE(w) = ½∑(w₁xᵢ + w₂ − yᵢ)²',
    equationParts: [
      { text: 'L₀/₁(w) = ∑ [ŷᵢ ≠ yᵢ]', label: 'L₀/₁ · mistake count', gloss: 'Counts discrete misclassified points. Moving w slightly changes nothing until a point crosses the line.' },
      { text: '  (' },
      { text: '∇L = 0', label: '∇L = 0 · zero slope', gloss: 'On a flat terrace the gradient is zero, leaving gradient descent completely stuck.' },
      { text: ')   →   ' },
      { text: 'L_MSE(w)', label: 'L_MSE · squared error', gloss: 'Measures how far each prediction is from the target, turning terraces into a smooth bowl.' },
      { text: ' = ½∑(w₁xᵢ + w₂ − yᵢ)²' },
    ],
    narrative: [
      'On the left, the floor shows weights (w₁, w₂) and height shows [[loss]] L(w); on the right is the live model line ŷ = w₁·x + w₂.',
      'Counting [[step-function|step-function]] mistakes makes flat terraces with vertical cliffs where the [[gradient]] ∇L is zero. Switching to [[mean squared error|mse]] melts those cliffs into a smooth slope.',
    ],
    prompt:
      'DRAG ◆ DRAG (w₁,w₂) across the staircase terraces and watch the coupled Data Fit line move on the right. Press STEP (stuck at ∇L = 0!), then click SMOOTH MSE BOWL to melt the cliffs into a continuous slope.',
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
      { text: 'η', label: 'η · learning rate', gloss: 'Step-size multiplier: tiny η crawls; huge η jumps across the valley and diverges.' },
      { text: ' · ' },
      { text: '∇L(w)', label: '∇L(w) · gradient', gloss: 'Slope vector at w; subtracting it steps straight downhill.' },
    ],
    narrative: [
      'Widrow & Hoff’s 1960 ADALINE measured continuous error before thresholding, turning flat terraces into a smooth [[paraboloid]] where −[[gradient|gradient]] points downhill everywhere.',
      'Yet the gradient only gives direction, not distance: too small a [[learning rate|learning-rate]] η crawls; too large leaps clear across the valley onto a higher opposite wall and explodes.',
    ],
    prompt:
      'DRAG ◆ DRAG (w₁,w₂) anywhere up the 3D bowl rim, then test CREEP (0.08), IDEAL (0.32), ZIG-ZAG (0.94), and EXPLODE (1.12) while watching the coupled data residuals.',
    digression: LEAST_SQUARES_DIGRESSION,
    defaultView: 'iso',
  },
  {
    id: '03-ravine',
    code: '03',
    shortLabel: 'THE RAVINE',
    era: 'ILL-CONDITIONED CURVATURE',
    title: 'TRAPPED IN A NARROW CANYON',
    lede: 'When one direction is much steeper than another, plain gradient descent wastes steps bouncing wall to wall.',
    equation: 'κ = λ_max / λ_min > 100 : 1   (−∇L ⊥ contours)',
    equationParts: [
      { text: 'κ = λ_max / λ_min > 100 : 1', label: 'κ · condition number', gloss: 'Ratio of steepest to shallowest wall slope. Over 100:1 means a steep, narrow canyon.' },
      { text: '   (' },
      { text: '−∇L ⊥ contours', label: '−∇L ⊥ contours', gloss: 'Downhill always points perpendicular to elevation rings — across the canyon walls instead of along the floor.' },
      { text: ')' },
    ],
    narrative: [
      'Real networks rarely see round bowls. When one weight direction has a high [[condition number|condition-number]], the bowl stretches into a narrow canyon.',
      'Because gradients always point perpendicular to [[contour lines|contour]], −[[gradient|gradient]] aims almost straight across the narrow walls instead of down the canyon floor — forcing [[SGD|sgd]] to ricochet side-to-side.',
    ],
    prompt:
      'SCRUB RELIEF to 2D (or switch to TOP view) to see −∇L pointing perpendicular to the contour ovals, then lift back to 3D and advance to Beat 04 to unleash Momentum and Adam.',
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
      '[[RMSProp|rmsprop]] (2012) and [[Adam|adam]] (2014) go further, dividing each axis by its running gradient scale — damping steep canyon walls and amplifying tiny slopes to escape flat [[saddle|saddle]] ridges where [[SGD|sgd]] stalls.',
    ],
    prompt:
      'DRAG ◆ DROP START anywhere across the 3D mountain to drop all 4 racers! Switch TERRAIN to SADDLE RIDGE (watch SGD stall while RMSProp/Adam escape) or DUAL BASINS (cross the watershed divide).',
    defaultView: 'iso',
  },
];
