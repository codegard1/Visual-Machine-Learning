import {
  SceneController,
  type RendererStats,
  type ViewOptions,
  type ViewPreset,
  type VisualizationSceneHandle,
} from '../scene';
import {
  PerceptronFoldEngine,
  type SpaceFoldPayload,
} from './ch01PerceptronXor/perceptronFoldEngine';
import { SpaceFoldView } from './ch01PerceptronXor/spaceFoldView';
import {
  LossLandscapeEngine,
  type LossLandscapePayload,
} from './ch02LossLandscapes/lossLandscapeEngine';
import { LossLandscapeView } from './ch02LossLandscapes/lossLandscapeView';
import {
  BackpropEngine,
  formatBackpropInspectPopup,
  XOR_SAMPLES,
  type BackpropEdgeId,
  type BackpropPayload,
} from './ch03Backprop/backpropEngine';
import { BackpropView } from './ch03Backprop/backpropView';
import {
  MONOGRAPH_CHAPTERS,
  type BackpropPassMode,
  type Chapter01BeatId,
  type Chapter01Dataset,
  type Chapter02BeatId,
  type Chapter03BeatId,
  type ChapterBeatId,
  type ChapterBeatSpec,
  type ChapterDigression,
  type ChapterHandle,
  type ChapterId,
  type DeepActivation,
  type FoldActivation,
  type HiddenUnitCount,
  type LandscapeKind,
  type OptimizerRacerId,
} from './types';
import { ExplainTip } from './explainTip';
import { getGlossaryEntry, listGlossaryEntries, parseGlossaryMarkup } from './glossary';

export const CHAPTER_01_BEATS: readonly ChapterBeatSpec<Chapter01BeatId>[] = [
  {
    id: '01-linear',
    code: '01',
    shortLabel: 'LINEAR CUT',
    era: '1958 · ROSENBLATT PERCEPTRON',
    title: 'THE SINGLE STRAIGHT CUT',
    lede: 'A single neuron draws one straight line across the floor to separate two groups of points.',
    equation: 'ŷ = step(w₁·x₁ + w₂·x₂ + b)',
    equationParts: [
      { text: 'ŷ', label: 'ŷ · prediction', gloss: 'The model’s 0-or-1 guess for a point on the floor.' },
      { text: ' = ' },
      { text: 'step', label: 'step(·)', gloss: 'Outputs 1 if the total inside is ≥ 0, otherwise 0.' },
      { text: '(' },
      {
        text: 'w₁·x₁ + w₂·x₂',
        label: 'w · weighted sum',
        gloss: 'Multiplies each coordinate (x₁, x₂) by a weight (w₁, w₂). The weight arrow sets the line’s angle.',
        sceneKey: 'weight-tip',
      },
      { text: ' + ' },
      {
        text: 'b',
        label: 'b · bias',
        gloss: 'Offsets the sum to slide the line back and forth without rotating it.',
        sceneKey: 'bias-anchor',
      },
      { text: ')' },
    ],
    narrative: [
      'Frank Rosenblatt’s 1958 [[perceptron]] multiplies each coordinate by [[weights]], adds a [[bias]], and slices the 2D plane along one straight [[decision boundary|decision-boundary]].',
      'For logic gates like OR and AND, the data is [[linearly separable|linearly-separable]]: one flat line puts every amber (1) and green (0) point on its own side.',
    ],
    prompt:
      'DRAG ◆ DRAG w on the floor to rotate the weight vector by hand, drag ● SLIDE b to shift the line, or press STEP / RUN to watch Rosenblatt’s vector-addition rule.',
    defaultView: 'top',
  },
  {
    id: '02-xor',
    code: '02',
    shortLabel: 'XOR WALL',
    era: '1969 · MINSKY & PAPERT',
    title: 'THE LINEAR CONTRADICTION',
    lede: 'XOR answers 1 only when its two inputs differ, and no single straight line can split those answers apart.',
    equation: 'x₁ ⊕ x₂ :  (0,0),(1,1) → 0   vs   (0,1),(1,0) → 1',
    equationParts: [
      { text: 'x₁', label: 'x₁ · first input', gloss: 'Left-right position of a point on the floor: 0 or 1.' },
      { text: ' ' },
      { text: '⊕', label: '⊕ · XOR', gloss: 'Exclusive-or: the answer is 1 when exactly one of the two inputs is 1.' },
      { text: ' ' },
      { text: 'x₂', label: 'x₂ · second input', gloss: 'Front-back position of a point on the floor: 0 or 1.' },
      { text: ' :  ' },
      {
        text: '(0,0),(1,1) → 0',
        label: 'Matching inputs → 0',
        gloss: 'When both inputs are the same the answer is 0. These two green corners share one diagonal.',
        sceneKey: 'xor-diag-0',
      },
      { text: '   vs   ' },
      {
        text: '(0,1),(1,0) → 1',
        label: 'Differing inputs → 1',
        gloss: 'When the inputs differ the answer is 1. These two amber corners sit on the other diagonal, crossing the green one.',
        sceneKey: 'xor-diag-1',
      },
    ],
    narrative: [
      'Plot the four input pairs as corners of a square. The matching pairs (answer 0, green) sit on one diagonal; the differing pairs (answer 1, amber) sit on the other. The dashed diagonals cross in the middle.',
      'Any straight [[cut|decision-boundary]] that puts both amber corners on one side drags a green corner along with it. In 1969 Minsky & Papert proved a [[single-layer]] [[perceptron]] can never score better than 3 of 4 (75%) on [[XOR|xor]].',
    ],
    prompt:
      'SPIN ◆ DRAG w a full 360° or press RUN. Watch how fixing any corner breaks another—then advance to Beat 03 to lift the sheet into 3D.',
    defaultView: 'top',
  },
  {
    id: '03-fold',
    code: '03',
    shortLabel: '3D FOLD',
    era: '1986 · HIDDEN LAYER & BACKPROP',
    title: 'FOLDING SPACE INTO 3D',
    lede: 'If the line can’t bend, a hidden layer bends the floor itself into 3D so one flat cut separates XOR.',
    equation: 'h = tanh(W₁·x + b₁) ∈ ℝ³   →   ŷ = σ(w₂ᵀ·h + b₂)',
    equationParts: [
      { text: 'h', label: 'h · hidden coordinates', gloss: 'Three new coordinates (H₁, H₂, H₃) computed for every floor point, lifting it into 3D.' },
      { text: ' = ' },
      { text: 'tanh', label: 'tanh(·)', gloss: 'Smooth S-curve that squashes values between −1 and +1, bending the sheet.' },
      { text: '(W₁·x + b₁) ∈ ℝ³   →   ' },
      { text: 'ŷ', label: 'ŷ · output probability', gloss: 'Final 0-to-1 score after slicing the 3D sheet with one flat plane.' },
      { text: ' = ' },
      { text: 'σ', label: 'σ · sigmoid', gloss: 'Smooth S-curve turning the 3D plane’s distance into a probability between 0 and 1.' },
      { text: '(w₂ᵀ·h + b₂)' },
    ],
    narrative: [
      'Instead of bending the output neuron — which is still just a flat plane — a 3-unit [[hidden layer|hidden-layer]] warps the 2D floor into 3D space (X = H₁, Y = H₂, Z = H₃) using [[tanh]].',
      '[[Backpropagation|backpropagation]] lifts the two amber [[XOR|xor]] corners up while pressing the green corners down, letting one flat cyan 3D sheet slice cleanly between them.',
    ],
    prompt:
      'DRAG ANYWHERE ON THE STAGE to turn the 3D manifold over in space, or scrub SPACE FOLD below to watch the flat 3D cut project onto the floor as a curved 2D boundary.',
    defaultView: 'iso',
  },
  {
    id: '04-toy',
    code: '04',
    shortLabel: 'ORIGAMI TOY',
    era: 'UNIVERSAL APPROXIMATION · 3 → 9 → 81',
    title: 'ORIGAMI CREASES & DOMES',
    lede: 'Each ReLU neuron folds the floor along one straight crease; stack enough creases and they form any 3D shape.',
    equation: 'h = ReLU(W₁·x + b₁) ∈ ℝᴴ,   H ∈ { 3, 9, 81 }',
    equationParts: [
      { text: 'h = ' },
      { text: 'ReLU', label: 'ReLU · origami crease', gloss: 'Outputs 0 on one side of a hinge line and ramps up linearly on the other, creasing the sheet.' },
      { text: '(W₁·x + b₁) ∈ ℝᴴ,   ' },
      { text: 'H ∈ { 3, 9, 81 }', label: 'H · hidden units', gloss: 'Number of creases available: 3 makes a triangle tent; 81 coalesces into a smooth dome.' },
    ],
    narrative: [
      'Each [[ReLU|relu]] hidden unit folds the input sheet along one dashed [[hinge line|hinge-line]] on the floor. On CONCENTRIC RINGS, 3 units can only fold a 3-sided triangle tent around the center.',
      'Scale up to 9 and 81 units (3¹ → 3² → 9²): 81 straight creases coalesce into a smooth 3D dome — demonstrating [[universal approximation|universal-approximation]] in space.',
    ],
    prompt:
      'SWITCH DATA to RINGS, toggle RELU (ORIGAMI), and step through UNITS: 3 → 9 → 81—then continue to Chapter 02 to see how weights actually navigate 3D loss mountains.',
    defaultView: 'iso',
  },
];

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

const AUTODIFF_DIGRESSION: ChapterDigression = {
  buttonLabel: 'DIGRESSION · WHY NOT NUDGE EVERY WEIGHT?',
  era: '1970–1986 · LINNAINMAA · RUMELHART',
  title: 'REVERSE-MODE AUTODIFF VS FINITE DIFFERENCES',
  equation: 'O(1) backward pass   vs   O(W) nudged forward passes',
  sections: [
    {
      heading: '1. THE NAIVE NUDGE APPROACH',
      body: 'To measure ∂L/∂w without calculus, you could nudge one weight by +0.0001 and re-run the whole network. That works for 6 weights — but a million-weight model would need a million forward passes per step.',
    },
    {
      heading: '2. SHARING WORK WITH THE CHAIN RULE',
      body: 'Every weight feeding into h₁ shares the exact same downstream blame (∂L/∂z₁). Reverse-mode autodiff computes ∂L/∂z once, caches it at the node, and hands it straight to every incoming edge.',
    },
    {
      heading: '3. ONE SWEEP FOR EVERY WEIGHT',
      body: 'One forward pass plus one backward pass gives the exact gradient for every weight simultaneously — the engine behind PyTorch, JAX, and every modern neural network.',
    },
  ],
};

export const CHAPTER_03_BEATS: readonly ChapterBeatSpec<Chapter03BeatId>[] = [
  {
    id: '01-credit',
    code: '01',
    shortLabel: 'CREDIT',
    era: '1986 · RUMELHART, HINTON & WILLIAMS',
    title: 'THE CREDIT ASSIGNMENT PROBLEM',
    lede: 'A buried weight changes the loss only through the nodes ahead of it — how do we measure its share of the blame?',
    equation: 'x → h = f(w·x + b) → ŷ → L',
    equationParts: [
      {
        text: 'x → h = f(w·x + b)',
        label: 'Forward hidden step',
        gloss: 'Inputs multiply by hidden weights (w₁₁..w₂₂) and pass through f to produce h₁ and h₂.',
        sceneKey: 'hidden-weights',
      },
      { text: ' → ' },
      {
        text: 'ŷ',
        label: 'ŷ · prediction',
        gloss: 'Output sigmoid neuron combining h₁ and h₂ into a 0-to-1 probability.',
        sceneKey: 'node:yhat',
      },
      { text: ' → ' },
      {
        text: 'L',
        label: 'L · loss tower',
        gloss: 'Squared error ½(ŷ − y)². Backprop starts right here with ∂L/∂ŷ = ŷ − y.',
        sceneKey: 'loss-node',
      },
    ],
    narrative: [
      'In a [[computational graph|computational-graph]], early weights like w₁₁ never touch the [[loss]] directly. Changing w₁₁ ripples through h₁, then ŷ, and finally L.',
      '[[Credit assignment|credit-assignment]] asks: when L is too high, how much should each buried weight move — and in which direction?',
    ],
    prompt:
      'DRAG w₁₁ OR v₁ below and watch both the amber loss tower and the 2D XOR FOLD plate shift — or click TRACE WAVE to sweep forward and backward.',
    digression: AUTODIFF_DIGRESSION,
    defaultView: 'iso',
  },
  {
    id: '02-chain',
    code: '02',
    shortLabel: 'CHAIN',
    era: 'BACKWARD PASS · LOCAL × UPSTREAM',
    title: 'MULTIPLYING LOCAL SLOPES',
    lede: 'Backpropagation sends blame backward from L, multiplying each step’s local slope by the blame arriving at it.',
    equation: '∂L/∂w₁₁ = (∂L/∂ŷ) · (∂ŷ/∂h₁) · (∂h₁/∂z₁) · (∂z₁/∂w₁₁)',
    equationParts: [
      {
        text: '∂L/∂w₁₁',
        label: '∂L/∂w₁₁ · target gradient',
        gloss: 'Final blame assigned to weight w₁₁ — exact slope telling SGD how to nudge w₁₁.',
        sceneKey: 'edge:w11',
      },
      { text: ' = ' },
      {
        text: '(∂L/∂ŷ)',
        label: '∂L/∂ŷ · output blame',
        gloss: 'Initial error signal leaving the loss tower: ŷ − y.',
        sceneKey: 'loss-node',
      },
      { text: ' · ' },
      {
        text: '(∂ŷ/∂h₁)',
        label: '∂ŷ/∂h₁ · through output',
        gloss: 'Blame passing through sigmoid (σ′) and output weight v₁.',
        sceneKey: 'output-slope',
      },
      { text: ' · ' },
      {
        text: '(∂h₁/∂z₁)',
        label: '∂h₁/∂z₁ · hidden slope',
        gloss: 'Local slope of h₁’s activation function (tanh′ or ReLU′). If this hits 0, blame stops!',
        sceneKey: 'hidden-slope',
      },
      { text: ' · ' },
      {
        text: '(∂z₁/∂w₁₁)',
        label: '∂z₁/∂w₁₁ · input factor',
        gloss: 'Simply equals the input x₁. If x₁ = 0, w₁₁ did not affect h₁ on this example.',
        sceneKey: 'edge:w11',
      },
    ],
    narrative: [
      'The [[chain rule|chain-rule]] breaks one hard derivative into simple pieces. Each node only needs its own [[local slope|local-derivative]] times the upstream blame arriving from the right.',
      'This [[reverse-mode autodiff|autodiff]] sweep gives every weight’s exact gradient in one backward pass (magenta rails).',
    ],
    prompt:
      'CLICK ANY 3D NODE (like h₁ or ŷ) OR EDGE (like w₁₁) to pin its live chain-rule popup, then hit TRACE WAVE or toggle RAILS.',
    digression: AUTODIFF_DIGRESSION,
    defaultView: 'iso',
  },
  {
    id: '03-vanish',
    code: '03',
    shortLabel: 'VANISH',
    era: 'SATURATION & DEAD RELU',
    title: 'SATURATION & DEAD ZONES',
    lede: 'Because backprop multiplies local slopes along the chain, a single flat neuron can choke gradients for every weight behind it.',
    equation: 'δ₁ = (∂L/∂h₁) · f′(z₁)   →   if f′(z₁) ≈ 0,  ∂L/∂w₁ ≈ 0',
    equationParts: [
      {
        text: 'δ₁',
        label: 'δ₁ · hidden blame',
        gloss: 'Gradient reaching h₁’s incoming weights (w₁₁, w₁₂, b₁).',
        sceneKey: 'node:h1',
      },
      { text: ' = ' },
      {
        text: '(∂L/∂h₁)',
        label: 'Upstream blame',
        gloss: 'Error blame arriving from ŷ through weight v₁.',
        sceneKey: 'edge:v1',
      },
      { text: ' · ' },
      {
        text: 'f′(z₁)',
        label: 'f′(z₁) · gatekeeper slope',
        gloss: 'Near 0 for saturated tanh (|z₁| > 2) and exactly 0 for inactive ReLU (z₁ ≤ 0).',
        sceneKey: 'hidden-slope',
      },
      { text: '   →   if f′(z₁) ≈ 0,  ' },
      {
        text: '∂L/∂w₁ ≈ 0',
        label: 'Blocked weights',
        gloss: 'No matter how big the error at L is, w₁₁ and w₁₂ receive almost zero update signal.',
        sceneKey: 'hidden-weights',
      },
    ],
    narrative: [
      'When [[tanh]] is pushed far past ±2, its curve flattens out — causing a [[vanishing gradient|vanishing-gradient]] where the backward magenta pulses starve to zero.',
      '[[ReLU|relu]] avoids saturation for positive inputs (slope = 1), but if z₁ ≤ 0 it becomes a [[dead ReLU|dead-relu]] with slope exactly 0.',
    ],
    prompt:
      'SCRUB DRIVE z₁ between 0.0 (ACTIVE) and +3.1 (SATURATED), or switch to RELU (−1.4) and hit TRACE WAVE to watch the blame pulse die at h₁.',
    defaultView: 'iso',
  },
  {
    id: '04-xor-backprop',
    code: '04',
    shortLabel: 'XOR',
    era: 'PUTTING IT ALL TOGETHER',
    title: 'BACKPROP SOLVES XOR',
    lede: 'Repeat forward → loss → backward → update across all four XOR corners and the hidden layer carves a 100% solution automatically.',
    equation: 'w ← w − η · ∑ᵢ (∂Lᵢ/∂w)   for i ∈ { 00, 01, 10, 11 }',
    equationParts: [
      {
        text: 'w ← w − η · ',
        label: 'Gradient descent update',
        gloss: 'Uses the Chapter 02 step rule on all 9 weights and biases simultaneously.',
        sceneKey: 'hidden-weights',
      },
      {
        text: '∑ᵢ (∂Lᵢ/∂w)',
        label: 'Batch gradient sum',
        gloss: 'Sums the backward chain-rule gradients from all 4 XOR corners before each weight step.',
        sceneKey: 'bwd-pass',
      },
      { text: '   for i ∈ { 00, 01, 10, 11 }' },
    ],
    narrative: [
      'Now Chapters 01, 02, and 03 run together: the [[computational graph|computational-graph]] evaluates all four [[XOR|xor]] corners, averages the [[loss]], and sums exact [[chain rule|chain-rule]] gradients.',
      'Watch the 2D XOR FOLD plate on the right carve out its diagonal band as all 4 pads turn phosphor green.',
    ],
    prompt:
      'CLICK ANY CORNER on the 2D XOR plate (or floor pads) to inspect its live trace, then advance to Beat 05 to see what breaks in a 6-layer chain.',
    defaultView: 'iso',
  },
  {
    id: '05-deep',
    code: '05',
    shortLabel: 'DEEP',
    era: '1991 · HOCHREITER · 6-LAYER CHAIN',
    title: 'DEEP CHAINS: VANISHING & EXPLODING',
    lede: 'Stack six layers deep and multiplying local slopes six times either starves Layer 1 to zero or blows gradients sky-high.',
    equation: '‖∂L/∂a₁‖  ≈  ‖∂L/∂a₆‖ · ∏ (‖Wℓ‖ · f′ℓ)',
    equationParts: [
      {
        text: '‖∂L/∂a₁‖',
        label: 'Layer 1 blame',
        gloss: 'Gradient magnitude reaching the very first layer — shown as the leftmost skyline bar.',
        sceneKey: 'deep:L1',
      },
      { text: '  ≈  ' },
      {
        text: '‖∂L/∂a₆‖',
        label: 'Layer 6 blame',
        gloss: 'Gradient entering the final hidden layer closest to the loss tower.',
        sceneKey: 'deep:L6',
      },
      { text: ' · ' },
      {
        text: '∏ (‖Wℓ‖ · f′ℓ)',
        label: '6-layer product',
        gloss: 'Multiplying six factors below 1 shrinks exponentially (0.25⁶ ≈ 0.0002); above 1 explodes exponentially!',
        sceneKey: 'deep-skyline',
      },
    ],
    narrative: [
      'A 6-layer sigmoid chain multiplies by σ′ ≤ 0.25 at every layer, producing a [[vanishing gradient|vanishing-gradient]] where Layer 1 is frozen (L₁/L₆ ≈ 0.001×).',
      'With large ReLU weights, the same product causes an [[exploding gradient|exploding-gradient]]. [[Xavier / He initialization|xavier-he-init]] balances the scale, and [[gradient clipping|gradient-clipping]] caps runaway spikes.',
    ],
    prompt:
      'COMPARE SIGMOID vs RELU, test TINY (0.55×), BALANCED (1.12×), and WIDE (1.65×), toggle CLIP ∇, and click any skyline bar to inspect its gradient norm.',
    digression: {
      buttonLabel: 'DIGRESSION · WHY TRANSFORMERS NEED SKIP RAILS',
      era: '2015–2017 · RESNET → TRANSFORMER',
      title: 'IDENTITY HIGHWAYS IN DEEP ARCHITECTURES',
      equation: '∂a₆/∂a₁  =  ∏ (I + ∂Fℓ/∂aℓ)',
      sections: [
        {
          heading: '1. WHY DEPTH BROKE EARLY NETWORKS',
          body: 'Plain deep stacks multiply Jacobians across every layer. Even well-tuned initial weights drift below or above 1.0 as networks grow past 10–20 layers.',
        },
        {
          heading: '2. THE RESNET BREAKTHROUGH (2015)',
          body: 'Adding a +x shortcut around each block turns the derivative into (1 + ∂F/∂x). Expanding the product leaves a pure 1 term that delivers loss gradients untouched from layer 100 back to layer 1.',
        },
        {
          heading: '3. EVERY MODERN TRANSFORMER',
          body: 'Every attention block and MLP block in GPT/Gemini wraps itself in a residual skip connection (x + Attn(x), x + MLP(x)). Without those cyan arches, deep language models cannot train.',
        },
      ],
    },
    defaultView: 'iso',
  },
  {
    id: '06-skip',
    code: '06',
    shortLabel: 'SKIP',
    era: '2015 · HE ET AL. · RESNET HIGHWAYS',
    title: 'RESIDUAL SKIP HIGHWAYS',
    lede: 'Adding a +x shortcut around every layer creates an uninterrupted highway so backward blame reaches Layer 1 even through saturated activations.',
    equation: 'aℓ = aℓ₋₁ + F(aℓ₋₁)   ⇒   ∂L/∂aℓ₋₁ = (∂L/∂aℓ) · (1 + ∂F/∂aℓ₋₁)',
    equationParts: [
      {
        text: 'aℓ = aℓ₋₁ + F(aℓ₋₁)',
        label: 'Residual forward block',
        gloss: 'Each cyan arch adds the layer’s input straight onto its output, so the layer only learns a small correction F.',
        sceneKey: 'deep-skip',
      },
      { text: '   ⇒   ' },
      {
        text: '∂L/∂aℓ₋₁',
        label: 'Rescued blame',
        gloss: 'Gradient reaching the previous layer stays strong all the way back to L₁.',
        sceneKey: 'deep:L1',
      },
      { text: ' = (∂L/∂aℓ) · (' },
      {
        text: '1',
        label: '+1 identity highway',
        gloss: 'The derivative of aℓ₋₁ with respect to itself is always 1 — even when f′ ≈ 0!',
        sceneKey: 'deep-skip',
      },
      { text: ' + ∂F/∂aℓ₋₁)' },
    ],
    narrative: [
      'A [[residual skip connection|skip-connection]] routes an identity copy of the input over each layer along the elevated cyan arches.',
      'Even on the exact same 6-layer sigmoid chain that froze Layer 1 in Beat 05, the +1 derivative term keeps Layer 1’s skyline bar alive.',
    ],
    prompt:
      'TOGGLE +x SKIP RAILS ON / OFF on the 6-layer sigmoid stack and watch Layer 1’s skyline bar jump back to life — or click any cyan arch.',
    digression: {
      buttonLabel: 'DIGRESSION · WHY TRANSFORMERS NEED SKIP RAILS',
      era: '2015–2017 · RESNET → TRANSFORMER',
      title: 'IDENTITY HIGHWAYS IN DEEP ARCHITECTURES',
      equation: '∂a₆/∂a₁  =  ∏ (I + ∂Fℓ/∂aℓ)',
      sections: [
        {
          heading: '1. WHY DEPTH BROKE EARLY NETWORKS',
          body: 'Plain deep stacks multiply Jacobians across every layer. Even well-tuned initial weights drift below or above 1.0 as networks grow past 10–20 layers.',
        },
        {
          heading: '2. THE RESNET BREAKTHROUGH (2015)',
          body: 'Adding a +x shortcut around each block turns the derivative into (1 + ∂F/∂x). Expanding the product leaves a pure 1 term that delivers loss gradients untouched from layer 100 back to layer 1.',
        },
        {
          heading: '3. EVERY MODERN TRANSFORMER',
          body: 'Every attention block and MLP block in GPT/Gemini wraps itself in a residual skip connection (x + Attn(x), x + MLP(x)). Without those cyan arches, deep language models cannot train.',
        },
      ],
    },
    defaultView: 'iso',
  },
  {
    id: '07-norm',
    code: '07',
    shortLabel: 'NORM',
    era: '2016–2019 · LAYERNORM & RMSNORM',
    title: 'PRE-NORM + SKIP: THE MODERN BLOCK',
    lede: 'Skip rails rescue vanishing gradients, but adding +x at every layer can still compound activations — Pre-Norm locks both forward and backward scales steady.',
    equation: 'aℓ = aℓ₋₁ + F(Norm(aℓ₋₁))',
    equationParts: [
      {
        text: 'aℓ = ',
        label: 'Block output',
        gloss: 'Updated activation vector flowing onward to the next layer.',
      },
      {
        text: 'aℓ₋₁ + ',
        label: '+x skip highway',
        gloss: 'Unmodified residual path keeping backward blame alive.',
        sceneKey: 'deep-skip',
      },
      { text: 'F(' },
      {
        text: 'Norm(aℓ₋₁)',
        label: 'Pre-Norm stabilizer',
        gloss: 'Rescales each layer’s input to steady unit RMS before weights multiply it — shown as glowing cyan base collars.',
        sceneKey: 'deep-skyline',
      },
      { text: ')' },
    ],
    narrative: [
      '[[Residual skip connection|skip-connection]] blocks solve vanishing gradients, yet repeated +x additions with large weights can still trigger an [[exploding gradient|exploding-gradient]] and blow up activations.',
      'Wrapping F with [[LayerNorm / RMSNorm|layer-norm]] stabilizes both forward towers (green) and backward skyline bars (magenta) — the exact block inside modern Transformers.',
    ],
    prompt:
      'TOGGLE PRE-NORM OFF on WIDE RELU (1.65×) + SKIP to watch green activations and magenta gradients blow past 200× — then turn PRE-NORM ON and press RUN.',
    digression: {
      buttonLabel: 'DIGRESSION · WHY TRANSFORMERS NEED SKIP RAILS',
      era: '2015–2017 · RESNET → TRANSFORMER',
      title: 'IDENTITY HIGHWAYS IN DEEP ARCHITECTURES',
      equation: '∂a₆/∂a₁  =  ∏ (I + ∂Fℓ/∂aℓ)',
      sections: [
        {
          heading: '1. WHY DEPTH BROKE EARLY NETWORKS',
          body: 'Plain deep stacks multiply Jacobians across every layer. Even well-tuned initial weights drift below or above 1.0 as networks grow past 10–20 layers.',
        },
        {
          heading: '2. THE RESNET BREAKTHROUGH (2015)',
          body: 'Adding a +x shortcut around each block turns the derivative into (1 + ∂F/∂x). Expanding the product leaves a pure 1 term that delivers loss gradients untouched from layer 100 back to layer 1.',
        },
        {
          heading: '3. EVERY MODERN TRANSFORMER',
          body: 'Every attention block and MLP block in GPT/Gemini wraps itself in a residual skip connection (x + Attn(x), x + MLP(x)). Without those cyan arches, deep language models cannot train.',
        },
      ],
    },
    defaultView: 'iso',
  },
];

const PERCEPTRON_STEP_INTERVAL_SEC = 0.38;
const MLP_STEP_INTERVAL_SEC = 0.08;
const LANDSCAPE_STEP_INTERVAL_SEC = 0.11;
const BACKPROP_STEP_INTERVAL_SEC = 0.09;
const FOLD_REVEAL_RATE_PER_SEC = 0.95;
const ALL_RACERS: readonly OptimizerRacerId[] = ['sgd', 'momentum', 'rmsprop', 'adam'];
/** Must match the narrow-screen breakpoint of the chapter HUD in `style.css`. */
const NARROW_SCREEN_QUERY = '(max-width: 820px)';
/** Must match the phone breakpoint in `style.css`, below which a drawer replaces the card. */
const PHONE_SCREEN_QUERY = '(max-width: 743px)';

/** Minimal scene host seam so `ChapterController` can be tested deterministically in headless DOM suites. */
export interface ChapterSceneHost {
  mountScene(view: VisualizationSceneHandle | null): void;
  setView(preset: ViewPreset): void;
  focusPoint(x: number, y: number, z: number, zoom?: number): void;
  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void;
  update(dt: number): void;
  render(): void;
  getStats(): RendererStats;
  dispose(): void;
}

export interface ChapterControllerOptions {
  readonly root: HTMLElement;
  readonly initialChapterId?: ChapterId;
  readonly initialBeatId?: ChapterBeatId;
  readonly initialStep?: number;
  readonly initialPaused?: boolean;
  readonly initialView?: ViewPreset;
  readonly seed?: number;
  readonly onOpenLab?: () => void;
  readonly onChapterChange?: (chapterId: ChapterId) => void;
  readonly createSceneController?: (container: HTMLElement) => ChapterSceneHost;
}

/**
 * Multi-chapter guided Monograph composition root (`DWG-001` & `DWG-002`).
 */
export class ChapterController {
  private readonly root: HTMLElement;
  private readonly baseSeed: number;
  private readonly onOpenLabCallback: (() => void) | null;
  private readonly onChapterChangeCallback: ((chapterId: ChapterId) => void) | null;

  private readonly viewportEl: HTMLElement;
  private readonly hudEl: HTMLElement;
  private readonly topNavEl: HTMLElement;
  private readonly chapterTabsEl: HTMLElement;
  private readonly beatTabsEl: HTMLElement;
  private readonly topSwitchEl: HTMLElement;
  private readonly cardEl: HTMLElement;
  private readonly glossaryEl: HTMLElement;
  private readonly digressionEl: HTMLElement;
  private readonly toybarEl: HTMLElement;
  private readonly keysBannerEl: HTMLElement;

  private readonly scene: ChapterSceneHost;

  // Chapter 01, 02 & 03 engines + active 3D scene
  private activeChapterId: ChapterId;
  private readonly ch01Engine: PerceptronFoldEngine;
  private readonly ch02Engine: LossLandscapeEngine;
  private readonly ch03Engine: BackpropEngine;
  private foldView: SpaceFoldView | null = null;
  private lossView: LossLandscapeView | null = null;
  private backpropView: BackpropView | null = null;

  private activeBeat: ChapterBeatSpec;
  private activeView: ViewPreset;
  private orbitEnabled = false;
  private bloomEnabled = false;
  private cardCollapsed = false;
  private showKeys = false;
  private showGlossary = false;
  private showDigression = false;

  private running = false;
  private stepAccumulatorSec = 0;
  private foldRevealActive = false;
  private manualFoldValue = 1;
  private latestCh01Snapshot: SpaceFoldPayload;
  private latestCh02Snapshot: LossLandscapePayload;
  private latestCh03Snapshot: BackpropPayload;

  private rafId: number | null = null;
  private lastFrameMs = 0;
  private disposed = false;

  // Cached DOM nodes
  private readonly eraEl: HTMLElement;
  private readonly titleEl: HTMLElement;
  private readonly ledeEl: HTMLElement;
  private readonly equationEl: HTMLElement;
  private readonly proseEl: HTMLElement;
  private readonly liveHintEl: HTMLElement;
  private readonly promptEl: HTMLElement;
  private readonly explainTip: ExplainTip;
  private readonly beatProgressEl: HTMLElement;
  private readonly prevBeatBtn: HTMLButtonElement;
  private readonly nextBeatBtn: HTMLButtonElement;
  private readonly collapseCardBtn: HTMLButtonElement;
  private readonly cardBodyEl: HTMLElement;
  private readonly cardMainEl: HTMLElement;

  private readonly playBtn: HTMLButtonElement;
  private readonly stepOutEl: HTMLElement;
  private readonly metricLabelEl: HTMLElement;
  private readonly accOutEl: HTMLElement;
  private readonly contextControlsEl: HTMLElement;
  private readonly viewsRowEl: HTMLElement;
  private readonly glossaryBtn: HTMLButtonElement;
  private readonly glossaryListEl: HTMLElement;
  private readonly glossaryFilterEl: HTMLInputElement;
  private readonly glossaryCountEl: HTMLElement;
  private readonly digressionBtn: HTMLButtonElement;
  private readonly digressionEraEl: HTMLElement;
  private readonly digressionTitleEl: HTMLElement;
  private readonly digressionEqEl: HTMLElement;
  private readonly digressionBodyEl: HTMLElement;

  constructor(options: ChapterControllerOptions) {
    this.root = options.root;
    this.baseSeed = options.seed ?? 1958;
    this.onOpenLabCallback = options.onOpenLab ?? null;
    this.onChapterChangeCallback = options.onChapterChange ?? null;

    const inferredChapter = inferChapterFromBeat(options.initialBeatId) ?? options.initialChapterId ?? '01';
    this.activeChapterId = inferredChapter;
    const beats = beatsForChapter(this.activeChapterId);
    const initialBeat =
      beats.find((b) => b.id === options.initialBeatId) ?? beats[0];
    this.activeBeat = initialBeat;
    this.activeView = options.initialView ?? initialBeat.defaultView;

    this.viewportEl = document.createElement('div');
    this.viewportEl.className = 'viewport';
    this.hudEl = document.createElement('div');
    this.hudEl.className = 'hud chapter-hud';

    // 1. Top-left Monograph chapter switcher + beat tabs
    this.topNavEl = document.createElement('header');
    this.topNavEl.className = 'panel chapter-nav';
    this.topNavEl.innerHTML = /* html */ `
      <div class="chapter-brand">
        <span class="brand-vml">VML<span class="sep">//</span>MONOGRAPH</span>
        <div class="chapter-switcher" data-ch-field="chapterTabs" role="tablist" aria-label="Chapters">
          ${MONOGRAPH_CHAPTERS.map(
            (ch) =>
              `<button type="button" data-chapter-tab="${ch.id}" title="${ch.dwg} — ${ch.fullTitle}">${ch.id}<span class="chapter-tab-name"> · ${ch.shortTitle}</span></button>`,
          ).join('')}
        </div>
      </div>
      <nav class="chapter-beats" data-ch-field="beatTabs" aria-label="Chapter Beats"></nav>
    `;

    // 2. Top-right mode switch to full CAD Lab + Keys legend + Glossary toggle
    this.topSwitchEl = document.createElement('div');
    this.topSwitchEl.className = 'panel chapter-mode-switch';
    this.topSwitchEl.innerHTML = /* html */ `
      <button type="button" data-chapter-action="glossary" aria-expanded="false" title="Toggle alphabetical glossary (G)">GLOSSARY</button>
      <button type="button" data-chapter-action="bloom" title="Toggle CRT phosphor bloom (B)">BLOOM</button>
      <button type="button" data-chapter-action="keys" title="Toggle keyboard shortcuts">? KEYS</button>
      <button type="button" class="open-lab-btn" data-chapter-action="open-lab" title="Switch to the full multi-algorithm CAD Lab">
        CAD LAB ▸
      </button>
    `;

    // 3. Left narrative blueprint card
    this.cardEl = document.createElement('article');
    this.cardEl.className = 'panel chapter-card';
    this.cardEl.innerHTML = /* html */ `
      <div class="chapter-card-header">
        <span class="chapter-era" data-ch-field="era"></span>
        <button type="button" class="chapter-collapse-btn" data-chapter-action="toggle-card" aria-expanded="true" title="Collapse or expand the detail text">−</button>
      </div>
      <div class="chapter-card-main" data-ch-field="cardMain">
        <h1 class="chapter-title" data-ch-field="title"></h1>
        <p class="chapter-lede" data-ch-field="lede" hidden></p>
        <div class="chapter-card-body" data-ch-field="cardBody">
          <code class="chapter-equation" data-ch-field="equation"></code>
          <div class="chapter-prose" data-ch-field="prose"></div>
          <button type="button" class="chapter-digression-btn" data-chapter-action="digression" aria-expanded="false" hidden></button>
          <div class="chapter-prompt" data-ch-field="prompt"></div>
        </div>
        <div class="chapter-live-hint" data-ch-field="liveHint" hidden></div>
      </div>
      <div class="chapter-card-footer">
        <button type="button" data-chapter-action="prev-beat">◂ PREV</button>
        <span class="chapter-progress" data-ch-field="beatProgress"></span>
        <button type="button" class="next-beat-btn" data-chapter-action="next-beat">NEXT ▸</button>
      </div>
    `;

    // 3b. Right-side alphabetical Glossary drawer (toggled on demand)
    this.glossaryEl = document.createElement('aside');
    this.glossaryEl.className = 'panel chapter-glossary';
    this.glossaryEl.setAttribute('aria-label', 'Alphabetical Glossary');
    this.glossaryEl.hidden = true;
    this.glossaryEl.innerHTML = /* html */ `
      <div class="chapter-glossary-header">
        <span class="chapter-era">GLOSSARY // A–Z</span>
        <span class="chapter-glossary-count" data-ch-field="glossaryCount"></span>
        <button type="button" class="chapter-collapse-btn" data-chapter-action="close-glossary" title="Close glossary (Esc)">×</button>
      </div>
      <input
        type="search"
        class="chapter-glossary-filter"
        data-ch-input="glossaryFilter"
        placeholder="FILTER TERMS..."
        aria-label="Filter glossary terms"
      />
      <dl class="chapter-glossary-list" data-ch-field="glossaryList"></dl>
    `;

    // 3c. Right-side Digression drawer (toggled from beat card)
    this.digressionEl = document.createElement('aside');
    this.digressionEl.className = 'panel chapter-digression';
    this.digressionEl.setAttribute('aria-label', 'Topic Digression');
    this.digressionEl.hidden = true;
    this.digressionEl.innerHTML = /* html */ `
      <div class="chapter-glossary-header">
        <span class="chapter-era" data-ch-field="digressionEra"></span>
        <button type="button" class="chapter-collapse-btn" data-chapter-action="close-digression" title="Close digression (Esc)">×</button>
      </div>
      <h2 class="chapter-title" data-ch-field="digressionTitle"></h2>
      <code class="chapter-equation" data-ch-field="digressionEq" hidden></code>
      <div class="chapter-digression-body" data-ch-field="digressionBody"></div>
    `;

    // 4. Contextual bottom tactile control strip
    this.toybarEl = document.createElement('section');
    this.toybarEl.className = 'panel chapter-toybar';
    this.toybarEl.innerHTML = /* html */ `
      <div class="toybar-context" data-ch-field="contextControls"></div>
      <div class="toybar-main">
        <div class="toybar-playback">
          <button type="button" class="primary" data-chapter-action="play">RUN</button>
          <button type="button" data-chapter-action="step">STEP</button>
          <button type="button" data-chapter-action="reset">RESET</button>
        </div>
        <div class="toybar-telemetry">
          <span>STEP <strong data-ch-field="stepOut">000</strong></span>
          <span><span data-ch-field="metricLabel">ACC</span> <strong data-ch-field="accOut">0%</strong></span>
        </div>
        <div class="toybar-views" data-ch-field="viewsRow"></div>
      </div>
    `;

    this.keysBannerEl = document.createElement('div');
    this.keysBannerEl.className = 'chapter-keys-banner';
    this.keysBannerEl.hidden = true;
    this.keysBannerEl.textContent =
      'SPACE run/halt · . step · R reset · [ / ] prev/next beat · 1-4 camera view · O auto-orbit · B bloom · G glossary · drag handles or orbit 3D canvas · shift/right-drag to pan · wheel zoom';

    this.hudEl.append(
      this.topNavEl,
      this.topSwitchEl,
      this.cardEl,
      this.glossaryEl,
      this.digressionEl,
      this.toybarEl,
    );
    this.toybarEl.prepend(this.keysBannerEl);
    this.root.replaceChildren(this.viewportEl, this.hudEl);

    this.chapterTabsEl = this.query(this.topNavEl, '[data-ch-field="chapterTabs"]');
    this.beatTabsEl = this.query(this.topNavEl, '[data-ch-field="beatTabs"]');
    this.eraEl = this.query(this.cardEl, '[data-ch-field="era"]');
    this.titleEl = this.query(this.cardEl, '[data-ch-field="title"]');
    this.ledeEl = this.query(this.cardEl, '[data-ch-field="lede"]');
    this.equationEl = this.query(this.cardEl, '[data-ch-field="equation"]');
    this.proseEl = this.query(this.cardEl, '[data-ch-field="prose"]');
    this.liveHintEl = this.query(this.cardEl, '[data-ch-field="liveHint"]');
    this.promptEl = this.query(this.cardEl, '[data-ch-field="prompt"]');

    this.beatProgressEl = this.query(this.cardEl, '[data-ch-field="beatProgress"]');
    this.prevBeatBtn = this.query(this.cardEl, '[data-chapter-action="prev-beat"]');
    this.nextBeatBtn = this.query(this.cardEl, '[data-chapter-action="next-beat"]');
    this.collapseCardBtn = this.query(this.cardEl, '[data-chapter-action="toggle-card"]');
    this.cardBodyEl = this.query(this.cardEl, '[data-ch-field="cardBody"]');
    this.cardMainEl = this.query(this.cardEl, '[data-ch-field="cardMain"]');
    this.explainTip = new ExplainTip(this.hudEl, this.cardBodyEl, {
      onEmphasis: (sceneKey) => {
        this.foldView?.setEmphasis(sceneKey);
        this.backpropView?.setEmphasis(sceneKey);
      },
    });

    // On narrow screens the full card would hide the stage, so start with the detail folded.
    if (typeof window.matchMedia === 'function' && window.matchMedia(NARROW_SCREEN_QUERY).matches) {
      this.setCardCollapsed(true);
    }
    this.cardEl.addEventListener('scroll', this.onCardScroll, { passive: true, capture: true });

    this.playBtn = this.query(this.toybarEl, '[data-chapter-action="play"]');
    this.stepOutEl = this.query(this.toybarEl, '[data-ch-field="stepOut"]');
    this.metricLabelEl = this.query(this.toybarEl, '[data-ch-field="metricLabel"]');
    this.accOutEl = this.query(this.toybarEl, '[data-ch-field="accOut"]');
    this.contextControlsEl = this.query(this.toybarEl, '[data-ch-field="contextControls"]');
    this.viewsRowEl = this.query(this.toybarEl, '[data-ch-field="viewsRow"]');
    this.glossaryBtn = this.query(this.topSwitchEl, '[data-chapter-action="glossary"]');
    this.glossaryCountEl = this.query(this.glossaryEl, '[data-ch-field="glossaryCount"]');
    this.glossaryFilterEl = this.query(this.glossaryEl, '[data-ch-input="glossaryFilter"]');
    this.glossaryListEl = this.query(this.glossaryEl, '[data-ch-field="glossaryList"]');
    this.digressionBtn = this.query(this.cardEl, '[data-chapter-action="digression"]');
    this.digressionEraEl = this.query(this.digressionEl, '[data-ch-field="digressionEra"]');
    this.digressionTitleEl = this.query(this.digressionEl, '[data-ch-field="digressionTitle"]');
    this.digressionEqEl = this.query(this.digressionEl, '[data-ch-field="digressionEq"]');
    this.digressionBodyEl = this.query(this.digressionEl, '[data-ch-field="digressionBody"]');
    this.renderGlossaryList();

    this.scene = options.createSceneController
      ? options.createSceneController(this.viewportEl)
      : new SceneController(this.viewportEl);

    this.ch01Engine = new PerceptronFoldEngine({ seed: this.baseSeed });
    this.ch02Engine = new LossLandscapeEngine();
    this.ch03Engine = new BackpropEngine();
    this.latestCh01Snapshot = this.ch01Engine.snapshot();
    this.latestCh02Snapshot = this.ch02Engine.snapshot();
    this.latestCh03Snapshot = this.ch03Engine.snapshot();

    this.hudEl.addEventListener('click', this.onHudClick);
    this.hudEl.addEventListener('input', this.onHudInput);
    window.addEventListener('keydown', this.onKeyDown);

    this.mountChapterScene(this.activeChapterId);
    this.renderBeatTabStrip();
    this.applyBeatSetup(this.activeBeat, {
      immediate: Boolean(options.initialPaused),
      preserveView: options.initialView !== undefined,
    });

    const initialStep = Math.max(0, Math.trunc(options.initialStep ?? 0));
    for (let i = 0; i < initialStep; i++) {
      this.stepActiveEngine();
    }
    if (initialStep > 0) {
      this.publishSnapshot();
    }

    if (options.initialPaused) {
      this.running = false;
      this.foldRevealActive = false;
      if (this.activeChapterId === '01') {
        const targetMorph =
          this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy' ? 1 : 0;
        this.manualFoldValue = targetMorph;
        this.foldView?.setFoldMorph(targetMorph, true);
      } else if (this.activeChapterId === '02') {
        this.manualFoldValue = 1;
        this.lossView?.setReliefMorph(1, true);
      }
    }

    this.syncPlaybackHud();
    this.scene.update(5);
    this.scene.render();

    this.lastFrameMs = performance.now();
    this.rafId = requestAnimationFrame(this.onFrame);
  }

  createHandle(): ChapterHandle {
    const self = this;
    return {
      get chapterId() {
        return self.activeChapterId;
      },
      get activeBeatId() {
        return self.activeBeat.id;
      },
      get step() {
        if (self.activeChapterId === '01') return self.ch01Engine.step;
        if (self.activeChapterId === '02') return self.ch02Engine.step;
        return self.ch03Engine.step;
      },
      get accuracy() {
        if (self.activeChapterId === '01') return self.latestCh01Snapshot.accuracy;
        if (self.activeChapterId === '03') return self.latestCh03Snapshot.batchAccuracy;
        return 0;
      },
      get errorCount() {
        if (self.activeChapterId === '01') return self.latestCh01Snapshot.errorCount;
        if (self.activeChapterId === '03') return self.latestCh03Snapshot.errorCount;
        return 0;
      },
      get loss() {
        if (self.activeChapterId === '01') return self.latestCh01Snapshot.loss;
        if (self.activeChapterId === '02') return self.latestCh02Snapshot.primaryLoss;
        return self.ch03Engine.mode === 'xor-batch'
          ? self.latestCh03Snapshot.batchLoss
          : self.latestCh03Snapshot.loss;
      },
      get foldMorph() {
        return self.activeChapterId === '01'
          ? (self.foldView?.getFoldMorph() ?? 0)
          : (self.lossView?.getReliefMorph() ?? 1);
      },
      get hiddenUnits() {
        return self.ch01Engine.hiddenUnits;
      },
      get activation() {
        return self.activeChapterId === '03'
          ? self.ch03Engine.activation
          : self.ch01Engine.activation;
      },
      get dataset() {
        return self.ch01Engine.dataset;
      },
      get landscape() {
        return self.ch02Engine.landscape;
      },
      get learningRate() {
        return self.activeChapterId === '03'
          ? self.ch03Engine.learningRate
          : self.ch02Engine.learningRate;
      },
      get selectedSample() {
        return self.ch03Engine.selectedSample;
      },
      get passMode() {
        return self.ch03Engine.passMode;
      },
      get saturationDrive() {
        return self.ch03Engine.saturationDrive;
      },
      get deepActivation() {
        return self.ch03Engine.deepActivation;
      },
      get deepWeightScale() {
        return self.ch03Engine.deepWeightScale;
      },
      get skipConnections() {
        return self.ch03Engine.skipConnections;
      },
      get layerNorm() {
        return self.ch03Engine.layerNorm;
      },
      get clipGradients() {
        return self.ch03Engine.clipGradients;
      },
      selectChapter: (chapterId) => this.selectChapter(chapterId),
      selectBeat: (beatId) => this.selectBeat(beatId),
      setRunning: (running) => this.setRunning(running),
      stepOnce: () => this.stepOnce(),
      reset: () => this.reset(),
      setView: (preset) => this.setView(preset),
      setFoldMorph: (val) => this.setFoldMorph(val, true),
      setActivation: (act) => this.setActivation(act),
      setHiddenUnits: (units) => this.setHiddenUnits(units),
      setDataset: (ds) => this.setDataset(ds),
      setLinearWeights: (w1, w2, bias) => {
        if (this.activeChapterId !== '01') return;
        this.running = false;
        this.ch01Engine.setLinearWeights(w1, w2, bias);
        this.publishSnapshot();
        this.syncPlaybackHud();
        this.scene.update(0.25);
        this.scene.render();
      },
      setStartWeights: (w1, w2) => {
        if (this.activeChapterId !== '02') return;
        this.running = false;
        this.ch02Engine.setStartWeights(w1, w2);
        this.publishSnapshot();
        this.syncPlaybackHud();
        this.scene.update(0.25);
        this.scene.render();
      },
      setLandscape: (kind) => this.setLandscape(kind),
      setLearningRate: (lr) => this.setLearningRate(lr),
      setSelectedSample: (index) => this.setSelectedSample(index),
      setBackpropWeight: (edgeId, value) => this.setBackpropWeight(edgeId as BackpropEdgeId, value),
      setSaturationDrive: (drive) => this.setSaturationDrive(drive),
      setPassMode: (mode) => this.setPassMode(mode),
      setDeepActivation: (act) => this.setDeepActivation(act),
      setDeepWeightScale: (scale) => this.setDeepWeightScale(scale),
      setSkipConnections: (enabled) => this.setSkipConnections(enabled),
      setLayerNorm: (enabled) => this.setLayerNorm(enabled),
      setClipGradients: (enabled) => this.setClipGradients(enabled),
      triggerWave: () => this.backpropView?.triggerWave(2.0),
      openLab: () => this.onOpenLabCallback?.(),
      getStats: () => this.scene.getStats(),
    };
  }

  selectChapter(chapterId: ChapterId, initialBeatId?: ChapterBeatId): void {
    const beats = beatsForChapter(chapterId);
    const targetBeat = beats.find((b) => b.id === initialBeatId) ?? beats[0];
    if (chapterId !== this.activeChapterId) {
      this.activeChapterId = chapterId;
      this.mountChapterScene(chapterId);
      this.renderBeatTabStrip();
      this.onChapterChangeCallback?.(chapterId);
    }
    this.activeBeat = targetBeat;
    this.applyBeatSetup(targetBeat, { immediate: false, preserveView: false });
  }

  selectBeat(beatId: ChapterBeatId): void {
    const ownerChapter = inferChapterFromBeat(beatId);
    if (ownerChapter && ownerChapter !== this.activeChapterId) {
      this.selectChapter(ownerChapter, beatId);
      return;
    }
    const beats = beatsForChapter(this.activeChapterId);
    const next = beats.find((b) => b.id === beatId);
    if (!next) return;
    this.activeBeat = next;
    this.applyBeatSetup(next, { immediate: false, preserveView: false });
  }

  setRunning(running: boolean): void {
    if (running) {
      if (
        this.activeChapterId === '01' &&
        this.latestCh01Snapshot.converged &&
        this.ch01Engine.mode === 'mlp-fold'
      ) {
        this.ch01Engine.reset();
        this.publishSnapshot();
      } else if (
        this.activeChapterId === '02' &&
        (this.latestCh02Snapshot.converged ||
          this.latestCh02Snapshot.racers.every((r) => r.diverged))
      ) {
        this.ch02Engine.reset();
        this.publishSnapshot();
      } else if (
        this.activeChapterId === '03' &&
        this.latestCh03Snapshot.converged
      ) {
        this.ch03Engine.reset();
        this.publishSnapshot();
      }
    }
    this.running = running;
    this.stepAccumulatorSec = 0;
    this.syncPlaybackHud();
  }

  stepOnce(): void {
    this.running = false;
    this.stepAccumulatorSec = 0;
    this.stepActiveEngine();
    if (this.activeChapterId === '03' && this.ch03Engine.mode === 'single-sample') {
      this.backpropView?.triggerWave(1.4);
    }
    this.publishSnapshot();
    this.syncPlaybackHud();
    this.scene.update(0.25);
    this.scene.render();
  }

  reset(): void {
    this.stepAccumulatorSec = 0;
    if (this.activeChapterId === '01') {
      this.ch01Engine.reset();
      this.running =
        this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy';
    } else if (this.activeChapterId === '02') {
      this.ch02Engine.reset();
      this.running = this.ch02Engine.landscape !== 'step-staircase';
    } else {
      this.ch03Engine.reset();
      this.running = this.activeBeat.id === '04-xor-backprop';
    }
    this.publishSnapshot();
    this.syncPlaybackHud();
    this.scene.update(0.25);
    this.scene.render();
  }

  setView(preset: ViewPreset): void {
    this.activeView = preset;
    this.scene.setView(preset);
    this.frameActiveChapterView(preset);
    this.syncViewButtons();
  }

  setFoldMorph(value: number, immediate = false): void {
    const clamped = Math.max(0, Math.min(1, value));
    this.foldRevealActive = false;
    this.manualFoldValue = clamped;
    if (this.activeChapterId === '01') {
      this.foldView?.setFoldMorph(clamped, immediate);
    } else {
      this.lossView?.setReliefMorph(clamped, immediate);
    }
    const slider = this.contextControlsEl.querySelector<HTMLInputElement>(
      'input[data-ch-input="foldMorph"]',
    );
    const out = this.contextControlsEl.querySelector<HTMLElement>(
      'output[data-ch-field="foldOut"]',
    );
    if (slider && document.activeElement !== slider) {
      slider.value = clamped.toFixed(2);
    }
    if (out) {
      out.textContent = `${Math.round(clamped * 100)}%`;
    }
    if (immediate) {
      this.scene.update(0.25);
      this.scene.render();
    }
  }

  setActivation(activation: FoldActivation): void {
    if (this.activeChapterId === '03') {
      this.setBackpropActivation(activation);
      return;
    }
    if (this.activeChapterId !== '01') return;
    this.ch01Engine.configure({ mode: 'mlp-fold', activation });
    this.publishSnapshot();
    this.running = true;
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setSelectedSample(index: number): void {
    if (this.activeChapterId !== '03') return;
    this.ch03Engine.setSelectedSample(index);
    this.publishSnapshot();
    this.renderContextControls();
  }

  setBackpropWeight(edgeId: BackpropEdgeId, value: number): void {
    if (this.activeChapterId !== '03') return;
    this.running = false;
    this.ch03Engine.setWeight(edgeId, value);
    const slider = this.contextControlsEl.querySelector<HTMLInputElement>(
      `input[data-ch-edge="${edgeId}"]`,
    );
    const out = this.contextControlsEl.querySelector<HTMLElement>(
      `output[data-ch-field="edgeOut-${edgeId}"]`,
    );
    if (slider && document.activeElement !== slider) slider.value = value.toFixed(2);
    if (out) out.textContent = value.toFixed(2);
    this.publishSnapshot();
    this.syncPlaybackHud();
  }

  setSaturationDrive(drive: number): void {
    if (this.activeChapterId !== '03') return;
    this.running = false;
    this.ch03Engine.setSaturationDrive(drive);
    this.publishSnapshot();
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setPassMode(mode: BackpropPassMode): void {
    if (this.activeChapterId !== '03') return;
    this.ch03Engine.setPassMode(mode);
    this.publishSnapshot();
    this.renderContextControls();
  }

  setDeepActivation(act: DeepActivation): void {
    if (this.activeChapterId !== '03') return;
    this.running = false;
    this.ch03Engine.setDeepActivation(act);
    this.publishSnapshot();
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setDeepWeightScale(scale: number): void {
    if (this.activeChapterId !== '03') return;
    this.running = false;
    this.ch03Engine.setDeepWeightScale(scale);
    this.publishSnapshot();
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setSkipConnections(enabled: boolean): void {
    if (this.activeChapterId !== '03') return;
    this.running = false;
    this.ch03Engine.setSkipConnections(enabled);
    this.publishSnapshot();
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setLayerNorm(enabled: boolean): void {
    if (this.activeChapterId !== '03') return;
    this.running = false;
    this.ch03Engine.setLayerNorm(enabled);
    this.publishSnapshot();
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setClipGradients(enabled: boolean): void {
    if (this.activeChapterId !== '03') return;
    this.ch03Engine.setClipGradients(enabled);
    this.publishSnapshot();
    this.renderContextControls();
  }

  private setBackpropActivation(activation: FoldActivation): void {
    if (this.activeChapterId !== '03') return;
    const resetWeights = this.activeBeat.id === '04-xor-backprop';
    this.ch03Engine.configure({ activation, resetWeights });
    this.publishSnapshot();
    if (this.activeBeat.id === '04-xor-backprop') {
      this.running = true;
    }
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setHiddenUnits(units: HiddenUnitCount): void {
    if (this.activeChapterId !== '01') return;
    this.ch01Engine.configure({ mode: 'mlp-fold', hiddenUnits: units });
    this.publishSnapshot();
    this.running = true;
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setDataset(dataset: Chapter01Dataset): void {
    if (this.activeChapterId !== '01') return;
    this.ch01Engine.configure({ dataset });
    this.publishSnapshot();
    this.running = this.ch01Engine.mode === 'mlp-fold';
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setLandscape(kind: LandscapeKind): void {
    if (this.activeChapterId !== '02') return;
    const preserveStart =
      this.activeBeat.id === '01-staircase' &&
      (kind === 'step-staircase' || kind === 'smooth-bowl');
    this.ch02Engine.configure({ landscape: kind, preserveStart });
    this.publishSnapshot();
    this.running = kind !== 'step-staircase';
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  setLearningRate(lr: number): void {
    if (this.activeChapterId !== '02') return;
    this.ch02Engine.setLearningRate(lr);
    this.ch02Engine.reset();
    this.publishSnapshot();
    this.running = this.ch02Engine.landscape !== 'step-staircase';
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  toggleRacer(racerId: OptimizerRacerId): void {
    if (this.activeChapterId !== '02') return;
    const cur = new Set(this.ch02Engine.activeRacers);
    if (cur.has(racerId)) {
      if (cur.size <= 1) return; // keep at least 1 active racer
      cur.delete(racerId);
    } else {
      cur.add(racerId);
    }
    const ordered = ALL_RACERS.filter((id) => cur.has(id));
    this.ch02Engine.setActiveRacers(ordered);
    this.publishSnapshot();
    this.running = true;
    this.renderContextControls();
    this.syncPlaybackHud();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.hudEl.removeEventListener('click', this.onHudClick);
    this.hudEl.removeEventListener('input', this.onHudInput);
    this.cardEl.removeEventListener('scroll', this.onCardScroll, { capture: true });
    window.removeEventListener('keydown', this.onKeyDown);
    this.explainTip.dispose();
    this.scene.dispose();
    this.foldView = null;
    this.lossView = null;
    this.backpropView = null;
    this.root.replaceChildren();
  }

  private mountChapterScene(chapterId: ChapterId): void {
    this.foldView = null;
    this.lossView = null;
    this.backpropView = null;
    this.explainTip.hide();

    if (chapterId === '01') {
      this.foldView = new SpaceFoldView({
        onLinearWeightsDrag: (w1, w2, bias) => {
          this.running = false;
          this.ch01Engine.setLinearWeights(w1, w2, bias);
          this.publishSnapshot();
          this.syncPlaybackHud();
        },
      });
      this.scene.mountScene(this.foldView);
    } else if (chapterId === '02') {
      this.lossView = new LossLandscapeView({
        onStartWeightDrag: (w1, w2) => {
          this.running = false;
          this.ch02Engine.setStartWeights(w1, w2);
          this.publishSnapshot();
          this.syncPlaybackHud();
        },
      });
      this.scene.mountScene(this.lossView);
    } else {
      this.backpropView = new BackpropView({
        onGraphHover: (id, clientX, clientY) => {
          if (id === null) {
            this.explainTip.hideUnpinnedVirtual();
            return;
          }
          if (this.explainTip.isPinned) return;
          const info = formatBackpropInspectPopup(id, this.latestCh03Snapshot);
          if (info) {
            this.explainTip.showVirtual({
              id,
              heading: info.heading,
              body: info.body,
              clientX,
              clientY,
              sceneKey: info.sceneKey,
              pinned: false,
            });
          }
        },
        onGraphClick: (id, clientX, clientY) => {
          if (id === null) {
            if (this.explainTip.virtualId !== null) {
              this.explainTip.hide();
            }
            return;
          }
          if (id.startsWith('corner:')) {
            const idx = Number(id.slice(7));
            if (Number.isFinite(idx)) this.setSelectedSample(idx);
          }
          if (this.explainTip.virtualId === id && this.explainTip.isPinned) {
            this.explainTip.hide();
            return;
          }
          const info = formatBackpropInspectPopup(id, this.latestCh03Snapshot);
          if (info) {
            this.explainTip.showVirtual({
              id,
              heading: info.heading,
              body: info.body,
              clientX,
              clientY,
              sceneKey: info.sceneKey,
              pinned: true,
            });
          }
        },
        onWeightHandleDrag: (edgeId, value) => {
          this.setBackpropWeight(edgeId, value);
        },
        onDriveHandleDrag: (drive) => {
          this.setSaturationDrive(drive);
        },
      });
      this.scene.mountScene(this.backpropView);
    }
    this.syncChapterTabs();
  }

  private renderBeatTabStrip(): void {
    const beats = beatsForChapter(this.activeChapterId);
    this.beatTabsEl.innerHTML = beats
      .map(
        (b) =>
          `<button type="button" data-beat-tab="${b.id}" title="${b.title}">
            <span class="beat-num">${b.code}</span>${b.shortLabel}
          </button>`,
      )
      .join('');
    this.syncBeatTabs();
  }

  private stepActiveEngine(): void {
    if (this.activeChapterId === '01') {
      this.ch01Engine.trainStep();
    } else if (this.activeChapterId === '02') {
      this.ch02Engine.trainStep();
    } else {
      this.ch03Engine.trainStep();
    }
  }

  private frameActiveChapterView(preset: ViewPreset): void {
    if (this.activeChapterId === '01') {
      if (preset === 'top') {
        this.scene.focusPoint(0, 0.1, 0, 1.08);
      } else {
        const yFocus = (this.foldView?.getFoldMorph() ?? 0) > 0.25 ? 1.65 : 0.4;
        this.scene.focusPoint(0, yFocus, 0, 1.05);
      }
      return;
    }

    if (this.activeChapterId === '03') {
      const isDeep =
        this.activeBeat.id === '05-deep' ||
        this.activeBeat.id === '06-skip' ||
        this.activeBeat.id === '07-norm';
      if (isDeep) {
        this.scene.focusPoint(0.15, preset === 'top' ? 0.2 : 1.45, 0.05, 0.92);
      } else {
        this.scene.focusPoint(0.45, preset === 'top' ? 0.2 : 1.55, 0.05, 0.88);
      }
      return;
    }

    // Chapter 02 frames both Weight-Space mountain (X=-1.35) and Coupled Data-Space plate (X=+4.65)
    if (preset === 'top') {
      this.scene.focusPoint(0.95, 0.1, 0, 0.92);
    } else if (preset === 'front') {
      this.scene.focusPoint(0.85, 1.5, 0, 0.9);
    } else {
      this.scene.focusPoint(0.75, 1.35, 0, 0.92);
    }
  }

  private applyBeatSetup(
    beat: ChapterBeatSpec,
    opts: { readonly immediate: boolean; readonly preserveView: boolean },
  ): void {
    this.stepAccumulatorSec = 0;

    if (this.activeChapterId === '01') {
      this.applyChapter01Beat(beat.id as Chapter01BeatId, opts);
    } else if (this.activeChapterId === '02') {
      this.applyChapter02Beat(beat.id as Chapter02BeatId, opts);
    } else {
      this.applyChapter03Beat(beat.id as Chapter03BeatId, opts);
    }

    this.publishSnapshot();
    this.renderNarrativeCard();
    this.renderContextControls();
    this.renderViewRow();

    const nextView = opts.preserveView ? this.activeView : beat.defaultView;
    this.activeView = nextView;
    this.scene.setView(nextView);
    this.frameActiveChapterView(nextView);
    this.syncChapterTabs();
    this.syncBeatTabs();
    this.syncViewButtons();
    this.syncPlaybackHud();
  }

  private applyChapter01Beat(
    id: Chapter01BeatId,
    opts: { readonly immediate: boolean },
  ): void {
    if (id === '01-linear') {
      this.foldRevealActive = false;
      this.manualFoldValue = 0;
      this.foldView?.setShowHinges(false);
      this.foldView?.setFoldMorph(0, true);
      this.ch01Engine.configure({ mode: 'perceptron', dataset: 'or', seed: this.baseSeed });
      this.running = false;
    } else if (id === '02-xor') {
      this.foldRevealActive = false;
      this.manualFoldValue = 0;
      this.foldView?.setShowHinges(false);
      this.foldView?.setFoldMorph(0, true);
      this.ch01Engine.configure({ mode: 'perceptron', dataset: 'xor-corners', seed: this.baseSeed });
      this.running = false;
    } else if (id === '03-fold') {
      this.foldView?.setShowHinges(false);
      this.ch01Engine.configure({
        mode: 'mlp-fold',
        dataset: 'xor-cloud',
        activation: 'tanh',
        hiddenUnits: 3,
        seed: this.baseSeed,
      });
      if (opts.immediate) {
        this.foldRevealActive = false;
        this.manualFoldValue = 1;
        this.foldView?.setFoldMorph(1, true);
        this.running = false;
      } else {
        this.foldView?.setFoldMorph(0, true);
        this.manualFoldValue = 0;
        this.foldRevealActive = true;
        this.running = true;
      }
    } else {
      this.foldRevealActive = false;
      this.manualFoldValue = 1;
      this.foldView?.setShowHinges(true);
      this.foldView?.setFoldMorph(1, opts.immediate);
      const keepMlpDataset =
        this.ch01Engine.dataset === 'rings' || this.ch01Engine.dataset === 'xor-cloud'
          ? this.ch01Engine.dataset
          : 'rings';
      this.ch01Engine.configure({
        mode: 'mlp-fold',
        dataset: keepMlpDataset,
        activation: 'relu',
        hiddenUnits: 3,
        seed: this.baseSeed,
      });
      this.running = !opts.immediate;
    }
  }

  private applyChapter02Beat(
    id: Chapter02BeatId,
    opts: { readonly immediate: boolean },
  ): void {
    this.foldRevealActive = false;
    this.manualFoldValue = 1;
    this.lossView?.setReliefMorph(1, true);

    if (id === '01-staircase') {
      this.ch02Engine.configure({
        landscape: 'step-staircase',
        activeRacers: ['sgd'],
        startW1: -1.35,
        startW2: 1.25,
      });
      this.running = false;
    } else if (id === '02-bowl') {
      this.ch02Engine.configure({
        landscape: 'smooth-bowl',
        learningRate: 0.32,
        activeRacers: ['sgd'],
        startW1: -1.45,
        startW2: 1.35,
      });
      this.running = !opts.immediate;
    } else if (id === '03-ravine') {
      this.ch02Engine.configure({
        landscape: 'ravine',
        learningRate: 0.148,
        activeRacers: ['sgd'],
        startW1: -1.55,
        startW2: 1.15,
      });
      this.running = !opts.immediate;
    } else {
      this.ch02Engine.configure({
        landscape: 'ravine',
        learningRate: 0.148,
        activeRacers: ALL_RACERS,
        startW1: -1.55,
        startW2: 1.15,
      });
      this.running = !opts.immediate;
    }
  }

  private applyChapter03Beat(
    id: Chapter03BeatId,
    opts: { readonly immediate: boolean },
  ): void {
    this.foldRevealActive = false;
    if (id === '01-credit') {
      this.backpropView?.setHandleMode('weights');
      this.ch03Engine.configure({
        mode: 'single-sample',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'both',
        saturationDrive: 0,
        layerNorm: false,
        resetWeights: true,
      });
      this.running = false;
    } else if (id === '02-chain') {
      this.backpropView?.setHandleMode('weights');
      this.ch03Engine.configure({
        mode: 'single-sample',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'backward',
        saturationDrive: 0,
        layerNorm: false,
        resetWeights: true,
      });
      this.running = false;
    } else if (id === '03-vanish') {
      this.backpropView?.setHandleMode('drive');
      this.ch03Engine.configure({
        mode: 'single-sample',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'both',
        saturationDrive: 3.1,
        layerNorm: false,
        resetWeights: true,
      });
      this.running = false;
    } else if (id === '04-xor-backprop') {
      this.backpropView?.setHandleMode('none');
      this.ch03Engine.configure({
        mode: 'xor-batch',
        activation: 'tanh',
        selectedSample: 3,
        passMode: 'both',
        saturationDrive: 0,
        layerNorm: false,
        resetWeights: true,
      });
      this.running = !opts.immediate;
    } else if (id === '05-deep') {
      this.backpropView?.setHandleMode('none');
      this.ch03Engine.configure({
        mode: 'deep-chain',
        deepActivation: 'sigmoid',
        deepWeightScale: 1.0,
        skipConnections: false,
        layerNorm: false,
        clipGradients: false,
        resetWeights: true,
      });
      this.running = false;
    } else if (id === '06-skip') {
      this.backpropView?.setHandleMode('none');
      this.ch03Engine.configure({
        mode: 'deep-chain',
        deepActivation: 'sigmoid',
        deepWeightScale: 1.0,
        skipConnections: true,
        layerNorm: false,
        clipGradients: false,
        resetWeights: true,
      });
      this.running = false;
    } else {
      this.backpropView?.setHandleMode('none');
      this.ch03Engine.configure({
        mode: 'deep-chain',
        deepActivation: 'relu',
        deepWeightScale: 1.65,
        skipConnections: true,
        layerNorm: true,
        clipGradients: false,
        resetWeights: true,
      });
      this.running = false;
    }
  }

  private publishSnapshot(): void {
    const beats = beatsForChapter(this.activeChapterId);
    const beatIdx = beats.findIndex((b) => b.id === this.activeBeat.id);

    if (this.activeChapterId === '01') {
      this.latestCh01Snapshot = this.ch01Engine.snapshot();
      this.foldView?.apply(this.latestCh01Snapshot);
      this.stepOutEl.textContent = String(this.latestCh01Snapshot.step).padStart(3, '0');
      this.metricLabelEl.textContent = 'ACC';
      const pct = Math.round(this.latestCh01Snapshot.accuracy * 100);
      this.accOutEl.textContent = `${pct}%`;
      this.accOutEl.classList.toggle('is-solved', this.latestCh01Snapshot.errorCount === 0);

      const readyForNext =
        (this.activeBeat.id === '01-linear' && this.latestCh01Snapshot.errorCount === 0) ||
        (this.activeBeat.id === '02-xor' && this.latestCh01Snapshot.step >= 4) ||
        (this.activeBeat.id === '03-fold' && this.latestCh01Snapshot.errorCount === 0) ||
        (this.activeBeat.id === '04-toy' && this.latestCh01Snapshot.errorCount === 0);
      this.nextBeatBtn.classList.toggle('is-ready', readyForNext);
      this.syncLiveHint();
      return;
    }

    if (this.activeChapterId === '02') {
      // Chapter 02 telemetry
      this.latestCh02Snapshot = this.ch02Engine.snapshot();
      this.lossView?.apply(this.latestCh02Snapshot);
      this.stepOutEl.textContent = String(this.latestCh02Snapshot.step).padStart(3, '0');
      this.metricLabelEl.textContent = 'LOSS';
      this.accOutEl.textContent = this.latestCh02Snapshot.primaryLoss.toFixed(3);
      this.accOutEl.classList.toggle('is-solved', this.latestCh02Snapshot.converged);

      const readyForNext =
        (this.activeBeat.id === '01-staircase' && this.latestCh02Snapshot.converged) ||
        (this.activeBeat.id === '02-bowl' && this.latestCh02Snapshot.step >= 10) ||
        (this.activeBeat.id === '03-ravine' && this.latestCh02Snapshot.step >= 12) ||
        (this.activeBeat.id === '04-optimizers' && this.latestCh02Snapshot.step >= 12);
      this.nextBeatBtn.classList.toggle('is-ready', readyForNext);
      this.syncLiveHint();
      return;
    }

    // Chapter 03 telemetry
    this.latestCh03Snapshot = this.ch03Engine.snapshot();
    this.backpropView?.apply(this.latestCh03Snapshot);
    this.stepOutEl.textContent = String(this.latestCh03Snapshot.step).padStart(3, '0');
    if (this.ch03Engine.mode === 'xor-batch') {
      this.metricLabelEl.textContent = 'ACC';
      this.accOutEl.textContent = `${Math.round(this.latestCh03Snapshot.batchAccuracy * 100)}%`;
      this.accOutEl.classList.toggle('is-solved', this.latestCh03Snapshot.errorCount === 0);
    } else if (this.ch03Engine.mode === 'deep-chain') {
      this.metricLabelEl.textContent = 'LOSS';
      this.accOutEl.textContent = this.latestCh03Snapshot.deepLoss.toFixed(3);
      this.accOutEl.classList.toggle('is-solved', this.latestCh03Snapshot.deepConverged);
    } else {
      this.metricLabelEl.textContent = 'LOSS';
      this.accOutEl.textContent = this.latestCh03Snapshot.loss.toFixed(3);
      this.accOutEl.classList.toggle('is-solved', this.latestCh03Snapshot.converged);
    }

    const activeVirtualId = this.explainTip.virtualId;
    if (activeVirtualId) {
      const info = formatBackpropInspectPopup(activeVirtualId, this.latestCh03Snapshot);
      if (info) {
        this.explainTip.updateVirtualContent(activeVirtualId, info.heading, info.body);
      }
    }

    const readyForNext =
      beatIdx < beats.length - 1 &&
      ((this.activeBeat.id === '01-credit' && this.latestCh03Snapshot.step >= 1) ||
        (this.activeBeat.id === '02-chain' && this.latestCh03Snapshot.step >= 1) ||
        (this.activeBeat.id === '03-vanish' && this.latestCh03Snapshot.h1Saturated) ||
        (this.activeBeat.id === '04-xor-backprop' && this.latestCh03Snapshot.errorCount === 0) ||
        (this.activeBeat.id === '05-deep' &&
          this.latestCh03Snapshot.deepLayers[0]?.status === 'frozen'));
    this.nextBeatBtn.classList.toggle('is-ready', readyForNext);
    this.syncLiveHint();
  }

  private syncLiveHint(): void {
    let text = '';
    let tone: 'info' | 'warn' | 'good' = 'info';

    if (this.activeChapterId === '01') {
      const s = this.latestCh01Snapshot;
      if (this.activeBeat.id === '02-xor' && s.step >= 4 && s.accuracy <= 0.75) {
        text = 'Stuck at ≤75%: every straight cut that fixes one corner breaks the opposite diagonal.';
        tone = 'warn';
      } else if (this.activeBeat.id === '01-linear' && s.errorCount === 0) {
        text = '100% separated — one straight line is enough for linearly separable gates.';
        tone = 'good';
      } else if (
        (this.activeBeat.id === '03-fold' || this.activeBeat.id === '04-toy') &&
        s.errorCount === 0
      ) {
        text = 'Solved! A flat 3D cut projects back down onto the floor as a curved boundary.';
        tone = 'good';
      }
    } else if (this.activeChapterId === '02') {
      const s = this.latestCh02Snapshot;
      if (s.racers.some((r) => r.diverged)) {
        text = 'Overshot the valley! Learning rate η is too large for this curvature.';
        tone = 'warn';
      } else if (s.stalledOnPlateau) {
        text = 'Stuck at ∇L = 0 — flat step terraces give calculus no downhill direction.';
        tone = 'warn';
      } else if (s.converged) {
        text = 'Converged at the bottom of the valley (∇L ≈ 0).';
        tone = 'good';
      }
    } else {
      const s = this.latestCh03Snapshot;
      if (this.activeBeat.id === '03-vanish' && s.h1Saturated) {
        text =
          s.activation === 'tanh'
            ? 'h₁ saturated (tanh′ ≈ 0): blame drops to a trickle before reaching w₁₁ and w₁₂.'
            : 'Dead ReLU (z₁ ≤ 0): slope is exactly 0 — backward gradient stops cold at h₁.';
        tone = 'warn';
      } else if (this.activeBeat.id === '04-xor-backprop' && s.errorCount === 0) {
        text = 'Backprop solved XOR (100%): look at the carved diagonal band on the 2D plate.';
        tone = 'good';
      } else if (s.mode === 'deep-chain') {
        if (this.activeBeat.id === '07-norm' && s.layerNorm && s.skipConnections) {
          text = 'Pre-Norm + Skip block stable: both forward activations (green) and backward gradients (magenta) stay bounded.';
          tone = 'good';
        } else if (!s.layerNorm && s.deepLayers.some((l) => l.actBlowup)) {
          text = 'Forward activation blowup! Adding +x without Pre-Norm compounded signals past 200×.';
          tone = 'warn';
        } else if (s.skipConnections && s.deepGradRatio > 0.35) {
          text = `Skip highway active: L₁/L₆ blame ratio jumped to ${s.deepGradRatio.toFixed(2)}×!`;
          tone = 'good';
        } else if (s.deepLayers.some((l) => l.status === 'exploding')) {
          text = s.clipGradients
            ? `Exploding gradient caught! Clipping scaled updates by ${s.deepClipScale.toFixed(2)}×.`
            : 'Exploding gradient across layers — toggle CLIP ∇ or lower init scale.';
          tone = 'warn';
        } else if (s.deepLayers[0]?.status === 'frozen') {
          text = `Vanishing gradient: Layer 1 blame collapsed to ${s.deepGradRatio.toExponential(1)}× of Layer 6.`;
          tone = 'warn';
        }
      }
    }

    if (text) {
      this.liveHintEl.textContent = text;
      this.liveHintEl.dataset.tone = tone;
      this.liveHintEl.hidden = false;
    } else {
      this.liveHintEl.textContent = '';
      this.liveHintEl.hidden = true;
    }
  }

  private renderNarrativeCard(): void {
    const beats = beatsForChapter(this.activeChapterId);
    const b = this.activeBeat;
    const idx = beats.findIndex((item) => item.id === b.id);
    const chMeta = MONOGRAPH_CHAPTERS.find((c) => c.id === this.activeChapterId)!;

    this.explainTip.hide();
    this.eraEl.textContent = `${chMeta.dwg} · ${b.era}`;
    this.titleEl.textContent = b.title;
    if (b.lede) {
      this.ledeEl.textContent = b.lede;
      this.ledeEl.hidden = false;
    } else {
      this.ledeEl.textContent = '';
      this.ledeEl.hidden = true;
    }

    if (b.equationParts && b.equationParts.length > 0) {
      this.equationEl.dataset.hasParts = 'true';
      this.equationEl.replaceChildren(
        ...b.equationParts.map((part) => {
          if (!part.gloss) {
            return document.createTextNode(part.text);
          }
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'eq-sym';
          btn.textContent = part.text;
          btn.dataset.tipHeading = part.label ?? part.text;
          btn.dataset.tipBody = part.gloss;
          if (part.sceneKey) btn.dataset.tipScene = part.sceneKey;
          btn.setAttribute('aria-expanded', 'false');
          return btn;
        }),
      );
    } else {
      this.equationEl.dataset.hasParts = 'false';
      this.equationEl.textContent = b.equation;
    }

    this.proseEl.replaceChildren(
      ...b.narrative.map((para) => {
        const p = document.createElement('p');
        for (const seg of parseGlossaryMarkup(para)) {
          if (seg.kind === 'text') {
            p.appendChild(document.createTextNode(seg.text));
          } else {
            const entry = getGlossaryEntry(seg.id);
            if (!entry) {
              p.appendChild(document.createTextNode(seg.text));
            } else {
              const btn = document.createElement('button');
              btn.type = 'button';
              btn.className = 'glossary-term';
              btn.textContent = seg.text;
              btn.dataset.tipHeading = entry.term;
              btn.dataset.tipBody = entry.definition;
              btn.setAttribute('aria-expanded', 'false');
              p.appendChild(btn);
            }
          }
        }
        return p;
      }),
    );
    this.promptEl.textContent = b.prompt;
    this.cardBodyEl.scrollTop = 0;
    this.cardMainEl.scrollTop = 0;
    this.beatProgressEl.textContent = `CH.${this.activeChapterId} · ${idx + 1}/${beats.length}`;

    const hasPrevChapter =
      (this.activeChapterId === '02' || this.activeChapterId === '03') && idx === 0;
    const hasNextChapter =
      (this.activeChapterId === '01' || this.activeChapterId === '02') &&
      idx === beats.length - 1;

    this.prevBeatBtn.disabled = idx <= 0 && !hasPrevChapter;
    this.prevBeatBtn.textContent =
      hasPrevChapter
        ? this.activeChapterId === '02'
          ? '◂ CH.01'
          : '◂ CH.02'
        : '◂ PREV';

    this.nextBeatBtn.disabled = idx >= beats.length - 1 && !hasNextChapter;
    this.nextBeatBtn.textContent =
      hasNextChapter
        ? this.activeChapterId === '01'
          ? 'CH.02: LOSS ▸'
          : 'CH.03: BACKPROP ▸'
        : 'NEXT ▸';

    if (b.digression) {
      this.digressionBtn.textContent = b.digression.buttonLabel;
      this.digressionBtn.hidden = false;
      this.renderDigression(b.digression);
    } else {
      this.digressionBtn.hidden = true;
      this.setDigressionOpen(false);
    }
  }

  private renderContextControls(): void {
    if (this.activeChapterId === '01') {
      this.renderChapter01Controls();
    } else if (this.activeChapterId === '02') {
      this.renderChapter02Controls();
    } else {
      this.renderChapter03Controls();
    }
  }

  private renderChapter01Controls(): void {
    const b = this.activeBeat;
    const ds = this.ch01Engine.dataset;
    const act = this.ch01Engine.activation;
    const units = this.ch01Engine.hiddenUnits;

    if (b.id === '01-linear') {
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-row">
          <span class="toy-label">GATE</span>
          <button type="button" data-ch-dataset="or" class="${ds === 'or' ? 'active' : ''}">OR GATE</button>
          <button type="button" data-ch-dataset="and" class="${ds === 'and' ? 'active' : ''}">AND GATE</button>
          <button type="button" data-ch-dataset="linear-blobs" class="${ds === 'linear-blobs' ? 'active' : ''}">28-PT CLOUD</button>
        </div>
      `;
      return;
    }

    if (b.id === '02-xor') {
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-row">
          <span class="toy-label">XOR</span>
          <button type="button" data-ch-dataset="xor-corners" class="${ds === 'xor-corners' ? 'active' : ''}">4 CORNERS</button>
          <button type="button" data-ch-dataset="xor-cloud" class="${ds === 'xor-cloud' ? 'active' : ''}">QUADRANT CLOUD</button>
          <button type="button" class="breakthrough-chip" data-beat-jump="03-fold">FOLD INTO 3D ▸</button>
        </div>
      `;
      return;
    }

    if (b.id === '03-fold') {
      const pct = Math.round(this.manualFoldValue * 100);
      this.contextControlsEl.innerHTML = /* html */ `
        <label class="toy-slider">
          <span class="toy-label">SPACE FOLD</span>
          <span class="fold-end">2D</span>
          <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
          <span class="fold-end">3D</span>
          <output data-ch-field="foldOut">${pct}%</output>
        </label>
      `;
      return;
    }

    const pct = Math.round(this.manualFoldValue * 100);
    this.contextControlsEl.innerHTML = /* html */ `
      <label class="toy-slider">
        <span class="toy-label">SPACE FOLD</span>
        <span class="fold-end">2D</span>
        <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
        <span class="fold-end">3D</span>
        <output data-ch-field="foldOut">${pct}%</output>
      </label>
      <div class="toy-grid-rows">
        <div class="toy-row">
          <span class="toy-label">DATA</span>
          <button type="button" data-ch-dataset="rings" class="${ds === 'rings' ? 'active' : ''}">CONCENTRIC RINGS</button>
          <button type="button" data-ch-dataset="xor-cloud" class="${ds === 'xor-cloud' ? 'active' : ''}">XOR QUADRANTS</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">CREASE</span>
          <button type="button" data-ch-act="relu" class="${act === 'relu' ? 'active' : ''}">RELU (ORIGAMI)</button>
          <button type="button" data-ch-act="tanh" class="${act === 'tanh' ? 'active' : ''}">TANH (SMOOTH)</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">UNITS</span>
          <button type="button" data-ch-units="3" class="${units === 3 ? 'active' : ''}" title="3 literal neuron axes (3-sided triangle tent)">3 (3¹)</button>
          <button type="button" data-ch-units="9" class="${units === 9 ? 'active' : ''}" title="9 creases projected into 3D output-aligned slice">9 (3²)</button>
          <button type="button" data-ch-units="81" class="${units === 81 ? 'active' : ''}" title="81 micro-creases sculpting a smooth dome">81 (9²)</button>
        </div>
      </div>
    `;
  }

  private renderChapter02Controls(): void {
    const b = this.activeBeat;
    const land = this.ch02Engine.landscape;
    const lr = this.ch02Engine.learningRate;
    const pct = Math.round(this.manualFoldValue * 100);

    if (b.id === '01-staircase') {
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-row">
          <span class="toy-label">SURFACE</span>
          <button type="button" data-ch-landscape="step-staircase" class="${land === 'step-staircase' ? 'active' : ''}">0-1 STEP STAIRCASE (1958)</button>
          <button type="button" data-ch-landscape="smooth-bowl" class="${land === 'smooth-bowl' ? 'active' : 'breakthrough-chip'}">SMOOTH MSE BOWL (ADALINE 1960)</button>
        </div>
      `;
      return;
    }

    if (b.id === '02-bowl') {
      const near = (target: number) => Math.abs(lr - target) < 0.025;
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-row">
          <span class="toy-label">STEP SIZE</span>
          <button type="button" data-ch-lr="0.08" class="${near(0.08) ? 'active' : ''}">CREEP (0.08)</button>
          <button type="button" data-ch-lr="0.32" class="${near(0.32) ? 'active' : ''}">IDEAL (0.32)</button>
          <button type="button" data-ch-lr="0.94" class="${near(0.94) ? 'active' : ''}">ZIG-ZAG (0.94)</button>
          <button type="button" data-ch-lr="1.12" class="${near(1.12) ? 'active' : ''}">EXPLODE (1.12)</button>
        </div>
        <label class="toy-slider">
          <span class="toy-label">LR (η)</span>
          <span class="fold-end">0.02</span>
          <input type="range" data-ch-input="learningRate" min="0.02" max="1.18" step="0.01" value="${lr.toFixed(2)}" />
          <span class="fold-end">1.18</span>
          <output data-ch-field="lrOut">${lr.toFixed(2)}</output>
        </label>
      `;
      return;
    }

    if (b.id === '03-ravine') {
      this.contextControlsEl.innerHTML = /* html */ `
        <label class="toy-slider">
          <span class="toy-label">RELIEF</span>
          <span class="fold-end">2D</span>
          <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
          <span class="fold-end">3D</span>
          <output data-ch-field="foldOut">${pct}%</output>
        </label>
        <div class="toy-row">
          <span class="toy-label">SGD LR</span>
          <button type="button" data-ch-lr="0.04" class="${Math.abs(lr - 0.04) < 0.012 ? 'active' : ''}">CRAWL (0.04)</button>
          <button type="button" data-ch-lr="0.148" class="${Math.abs(lr - 0.148) < 0.012 ? 'active' : ''}">WALL BOUNCE (0.15)</button>
          <button type="button" data-ch-lr="0.162" class="${Math.abs(lr - 0.162) < 0.012 ? 'active' : ''}">DIVERGE (0.16)</button>
          <button type="button" class="breakthrough-chip" data-beat-jump="04-optimizers">RACE MOMENTUM & ADAM ▸</button>
        </div>
      `;
      return;
    }

    // Beat 04: Full 3D Landscape & 4-Optimizer Race Toy
    const racers = new Set(this.ch02Engine.activeRacers);
    this.contextControlsEl.innerHTML = /* html */ `
      <label class="toy-slider">
        <span class="toy-label">RELIEF</span>
        <span class="fold-end">2D</span>
        <input type="range" data-ch-input="foldMorph" min="0" max="1" step="0.01" value="${this.manualFoldValue.toFixed(2)}" />
        <span class="fold-end">3D</span>
        <output data-ch-field="foldOut">${pct}%</output>
      </label>
      <div class="toy-grid-rows">
        <div class="toy-row">
          <span class="toy-label">TERRAIN</span>
          <button type="button" data-ch-landscape="ravine" class="${land === 'ravine' ? 'active' : ''}">RAVINE</button>
          <button type="button" data-ch-landscape="saddle" class="${land === 'saddle' ? 'active' : ''}">SADDLE RIDGE</button>
          <button type="button" data-ch-landscape="banana" class="${land === 'banana' ? 'active' : ''}">ROSENBROCK</button>
          <button type="button" data-ch-landscape="dual-minima" class="${land === 'dual-minima' ? 'active' : ''}">DUAL BASINS</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">RACERS</span>
          <button type="button" data-ch-racer="sgd" class="racer-chip racer-amber ${racers.has('sgd') ? 'active' : ''}">SGD</button>
          <button type="button" data-ch-racer="momentum" class="racer-chip racer-cyan ${racers.has('momentum') ? 'active' : ''}">MOMENTUM</button>
          <button type="button" data-ch-racer="rmsprop" class="racer-chip racer-phosphor ${racers.has('rmsprop') ? 'active' : ''}">RMSPROP</button>
          <button type="button" data-ch-racer="adam" class="racer-chip racer-magenta ${racers.has('adam') ? 'active' : ''}">ADAM</button>
        </div>
        <label class="toy-slider">
          <span class="toy-label">LR (η)</span>
          <span class="fold-end">0.02</span>
          <input type="range" data-ch-input="learningRate" min="0.02" max="0.65" step="0.01" value="${lr.toFixed(2)}" />
          <span class="fold-end">0.65</span>
          <output data-ch-field="lrOut">${lr.toFixed(2)}</output>
        </label>
      </div>
    `;
  }

  private renderChapter03Controls(): void {
    const b = this.activeBeat;
    const snap = this.latestCh03Snapshot;
    const sample = snap.selectedSample;
    const pass = snap.passMode;
    const act = snap.activation;
    const drive = snap.saturationDrive;

    const cornerButtons = XOR_SAMPLES.map(
      (s) =>
        `<button type="button" data-ch-sample="${s.index}" class="${sample === s.index ? 'active' : ''}">${s.label}</button>`,
    ).join('');

    if (b.id === '01-credit') {
      const w11 = snap.edges.w11.weight;
      const v1 = snap.edges.v1.weight;
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">CORNER</span>
            ${cornerButtons}
            <button type="button" class="breakthrough-chip" data-chapter-action="trace-wave">⚡ TRACE WAVE</button>
          </div>
          <label class="toy-slider">
            <span class="toy-label">w₁₁</span>
            <span class="fold-end">-1.5</span>
            <input type="range" data-ch-edge="w11" min="-1.5" max="1.5" step="0.02" value="${w11.toFixed(2)}" />
            <span class="fold-end">+1.5</span>
            <output data-ch-field="edgeOut-w11">${w11.toFixed(2)}</output>
          </label>
          <label class="toy-slider">
            <span class="toy-label">v₁</span>
            <span class="fold-end">-1.5</span>
            <input type="range" data-ch-edge="v1" min="-1.5" max="1.5" step="0.02" value="${v1.toFixed(2)}" />
            <span class="fold-end">+1.5</span>
            <output data-ch-field="edgeOut-v1">${v1.toFixed(2)}</output>
          </label>
        </div>
      `;
      return;
    }

    if (b.id === '02-chain') {
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">RAILS</span>
            <button type="button" data-ch-pass="both" class="${pass === 'both' ? 'active' : ''}">BOTH</button>
            <button type="button" data-ch-pass="forward" class="${pass === 'forward' ? 'active' : ''}">FORWARD</button>
            <button type="button" data-ch-pass="backward" class="${pass === 'backward' ? 'active' : ''}">BACKWARD</button>
            <button type="button" class="breakthrough-chip" data-chapter-action="trace-wave">⚡ TRACE WAVE</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">CORNER</span>
            ${cornerButtons}
            <button type="button" class="breakthrough-chip" data-beat-jump="03-vanish">TEST SATURATION ▸</button>
          </div>
        </div>
      `;
      return;
    }

    if (b.id === '03-vanish') {
      const near = (t: number) => Math.abs(drive - t) < 0.08;
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">UNIT</span>
            <button type="button" data-ch-bp-act="tanh" class="${act === 'tanh' ? 'active' : ''}">TANH</button>
            <button type="button" data-ch-bp-act="relu" class="${act === 'relu' ? 'active' : ''}">RELU</button>
            <button type="button" data-ch-drive="0" class="${near(0) ? 'active' : ''}">ACTIVE (0.0)</button>
            <button type="button" data-ch-drive="3.1" class="${near(3.1) ? 'active' : ''}">SAT (+3.1)</button>
            <button type="button" data-ch-drive="-1.4" class="${near(-1.4) ? 'active' : ''}">DEAD (−1.4)</button>
            <button type="button" class="breakthrough-chip" data-chapter-action="trace-wave">⚡ TRACE WAVE</button>
          </div>
          <label class="toy-slider">
            <span class="toy-label">DRIVE z₁</span>
            <span class="fold-end">-2.0</span>
            <input type="range" data-ch-input="saturationDrive" min="-2.0" max="3.5" step="0.05" value="${drive.toFixed(2)}" />
            <span class="fold-end">+3.5</span>
            <output data-ch-field="driveOut">${drive.toFixed(2)}</output>
          </label>
        </div>
      `;
      return;
    }

    if (b.id === '05-deep') {
      const da = snap.deepActivation;
      const sc = snap.deepWeightScale;
      const nearS = (t: number) => Math.abs(sc - t) < 0.05;
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">UNIT</span>
            <button type="button" data-ch-deep-act="sigmoid" class="${da === 'sigmoid' ? 'active' : ''}">SIGMOID</button>
            <button type="button" data-ch-deep-act="tanh" class="${da === 'tanh' ? 'active' : ''}">TANH</button>
            <button type="button" data-ch-deep-act="relu" class="${da === 'relu' ? 'active' : ''}">RELU</button>
            <button type="button" data-chapter-action="toggle-clip" class="${snap.clipGradients ? 'active' : ''}">CLIP ∇</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">INIT SCALE</span>
            <button type="button" data-ch-deep-scale="0.55" class="${nearS(0.55) ? 'active' : ''}">TINY 0.55×</button>
            <button type="button" data-ch-deep-scale="1.12" class="${nearS(1.12) ? 'active' : ''}">BALANCED 1.12×</button>
            <button type="button" data-ch-deep-scale="1.65" class="${nearS(1.65) ? 'active' : ''}">WIDE 1.65×</button>
            <button type="button" class="breakthrough-chip" data-beat-jump="06-skip">ADD +x SKIP RAILS ▸</button>
          </div>
        </div>
      `;
      return;
    }

    if (b.id === '06-skip') {
      const skip = snap.skipConnections;
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">HIGHWAY</span>
            <button type="button" data-ch-skip="on" class="${skip ? 'active' : ''}">+x SKIP RAILS ON</button>
            <button type="button" data-ch-skip="off" class="${!skip ? 'active' : ''}">NO SKIPS (PLAIN)</button>
            <button type="button" data-chapter-action="toggle-clip" class="${snap.clipGradients ? 'active' : ''}">CLIP ∇</button>
            <button type="button" class="breakthrough-chip" data-beat-jump="07-norm">ADD PRE-NORM ▸</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">STRESS TEST</span>
            <button type="button" data-ch-deep-preset="sigmoid-1" class="${snap.deepActivation === 'sigmoid' ? 'active' : ''}">6-LAYER SIGMOID</button>
            <button type="button" data-ch-deep-preset="tanh-tiny" class="${snap.deepActivation === 'tanh' && Math.abs(snap.deepWeightScale - 0.55) < 0.05 ? 'active' : ''}">TINY TANH (0.55×)</button>
            <button type="button" data-ch-deep-preset="relu-1" class="${snap.deepActivation === 'relu' && Math.abs(snap.deepWeightScale - 1.0) < 0.05 ? 'active' : ''}">DEEP RELU (1.0×)</button>
          </div>
        </div>
      `;
      return;
    }

    if (b.id === '07-norm') {
      const ln = snap.layerNorm;
      const skip = snap.skipConnections;
      this.contextControlsEl.innerHTML = /* html */ `
        <div class="toy-grid-rows">
          <div class="toy-row">
            <span class="toy-label">BLOCK</span>
            <button type="button" data-ch-norm="on" class="${ln ? 'active' : ''}">PRE-NORM ON</button>
            <button type="button" data-ch-norm="off" class="${!ln ? 'active' : ''}">PRE-NORM OFF</button>
            <button type="button" data-chapter-action="toggle-skip" class="${skip ? 'active' : ''}">+x SKIP ${skip ? 'ON' : 'OFF'}</button>
            <button type="button" data-chapter-action="toggle-clip" class="${snap.clipGradients ? 'active' : ''}">CLIP ∇</button>
          </div>
          <div class="toy-row">
            <span class="toy-label">SCENARIO</span>
            <button type="button" data-ch-deep-preset="relu-wide" class="${snap.deepActivation === 'relu' && Math.abs(snap.deepWeightScale - 1.65) < 0.05 ? 'active' : ''}">WIDE RELU 1.65×</button>
            <button type="button" data-ch-deep-preset="sigmoid-1" class="${snap.deepActivation === 'sigmoid' ? 'active' : ''}">6-LAYER SIGMOID</button>
            <button type="button" data-ch-deep-preset="tanh-bal" class="${snap.deepActivation === 'tanh' && Math.abs(snap.deepWeightScale - 1.12) < 0.05 ? 'active' : ''}">BALANCED TANH</button>
          </div>
        </div>
      `;
      return;
    }

    // Beat 04: XOR batch training
    this.contextControlsEl.innerHTML = /* html */ `
      <div class="toy-grid-rows">
        <div class="toy-row">
          <span class="toy-label">UNIT</span>
          <button type="button" data-ch-bp-act="tanh" class="${act === 'tanh' ? 'active' : ''}">TANH</button>
          <button type="button" data-ch-bp-act="relu" class="${act === 'relu' ? 'active' : ''}">RELU</button>
          <span class="toy-label">RAILS</span>
          <button type="button" data-ch-pass="both" class="${pass === 'both' ? 'active' : ''}">BOTH</button>
          <button type="button" data-ch-pass="forward" class="${pass === 'forward' ? 'active' : ''}">FWD</button>
          <button type="button" data-ch-pass="backward" class="${pass === 'backward' ? 'active' : ''}">BWD</button>
        </div>
        <div class="toy-row">
          <span class="toy-label">INSPECT</span>
          ${cornerButtons}
        </div>
      </div>
    `;
  }

  private renderViewRow(): void {
    const is3DBeat =
      this.activeChapterId === '02' ||
      this.activeChapterId === '03' ||
      this.activeBeat.id === '03-fold' ||
      this.activeBeat.id === '04-toy';
    const presets: readonly ViewPreset[] = is3DBeat
      ? ['iso', 'top', 'front', 'side']
      : ['top', 'iso'];

    this.viewsRowEl.innerHTML =
      presets
        .map(
          (v) =>
            `<button type="button" data-ch-view="${v}" title="Camera preset: ${v.toUpperCase()}">${v.toUpperCase()}</button>`,
        )
        .join('') +
      (is3DBeat
        ? `<button type="button" data-chapter-action="orbit" class="${this.orbitEnabled ? 'active' : ''}" title="Slow turntable orbit (O)">ORBIT</button>`
        : '');
  }

  private syncChapterTabs(): void {
    this.chapterTabsEl
      .querySelectorAll<HTMLButtonElement>('button[data-chapter-tab]')
      .forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.chapterTab === this.activeChapterId);
      });
  }

  private syncBeatTabs(): void {
    this.beatTabsEl.querySelectorAll<HTMLButtonElement>('button[data-beat-tab]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.beatTab === this.activeBeat.id);
    });
  }

  private syncViewButtons(): void {
    this.viewsRowEl.querySelectorAll<HTMLButtonElement>('button[data-ch-view]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.chView === this.activeView);
    });
    const orbitBtn = this.viewsRowEl.querySelector<HTMLButtonElement>(
      'button[data-chapter-action="orbit"]',
    );
    orbitBtn?.classList.toggle('active', this.orbitEnabled);
  }

  private syncPlaybackHud(): void {
    this.playBtn.textContent = this.running ? 'HALT' : 'RUN';
    this.playBtn.classList.toggle('active', this.running);
  }

  private readonly onFrame = (nowMs: number): void => {
    if (this.disposed) return;
    const rawDt = Math.max(0, (nowMs - this.lastFrameMs) / 1000);
    const dt = Math.min(rawDt, 0.1);
    this.lastFrameMs = nowMs;

    if (this.foldRevealActive && this.activeChapterId === '01') {
      const next = Math.min(1, this.manualFoldValue + dt * FOLD_REVEAL_RATE_PER_SEC);
      this.manualFoldValue = next;
      this.foldView?.setFoldMorph(next, false);
      const slider = this.contextControlsEl.querySelector<HTMLInputElement>(
        'input[data-ch-input="foldMorph"]',
      );
      const out = this.contextControlsEl.querySelector<HTMLElement>(
        'output[data-ch-field="foldOut"]',
      );
      if (slider && document.activeElement !== slider) slider.value = next.toFixed(2);
      if (out) out.textContent = `${Math.round(next * 100)}%`;
      if (next >= 1) this.foldRevealActive = false;
    }

    if (this.running) {
      const stepInterval =
        this.activeChapterId === '02'
          ? LANDSCAPE_STEP_INTERVAL_SEC
          : this.activeChapterId === '03'
            ? BACKPROP_STEP_INTERVAL_SEC
            : this.ch01Engine.mode === 'perceptron'
              ? PERCEPTRON_STEP_INTERVAL_SEC
              : MLP_STEP_INTERVAL_SEC;
      this.stepAccumulatorSec += dt;
      let stepped = false;
      let guard = 0;
      while (this.stepAccumulatorSec >= stepInterval && guard < 4) {
        this.stepAccumulatorSec -= stepInterval;
        this.stepActiveEngine();
        stepped = true;
        guard++;
      }
      if (stepped) {
        this.publishSnapshot();
        const shouldAutoHalt =
          this.activeChapterId === '01'
            ? this.latestCh01Snapshot.converged
            : this.activeChapterId === '02'
              ? this.latestCh02Snapshot.converged ||
                this.latestCh02Snapshot.stalledOnPlateau ||
                this.latestCh02Snapshot.racers.every((r) => r.diverged)
              : this.latestCh03Snapshot.converged;
        if (shouldAutoHalt) {
          this.running = false;
          this.syncPlaybackHud();
        }
      }
    }

    this.scene.update(dt);
    this.scene.render();
    this.rafId = requestAnimationFrame(this.onFrame);
  };

  private readonly onHudClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button');
    if (!btn) return;
    btn.blur();

    const chapterTab = btn.dataset.chapterTab as ChapterId | undefined;
    if (chapterTab === '01' || chapterTab === '02' || chapterTab === '03') {
      if (chapterTab !== this.activeChapterId) {
        this.selectChapter(chapterTab);
      }
      return;
    }

    const beatTab = btn.dataset.beatTab as ChapterBeatId | undefined;
    if (beatTab) {
      this.selectBeat(beatTab);
      return;
    }

    const beatJump = btn.dataset.beatJump as ChapterBeatId | undefined;
    if (beatJump) {
      this.selectBeat(beatJump);
      return;
    }

    const dataset = btn.dataset.chDataset as Chapter01Dataset | undefined;
    if (dataset) {
      this.setDataset(dataset);
      return;
    }

    const act = btn.dataset.chAct as FoldActivation | undefined;
    if (act) {
      this.setActivation(act);
      return;
    }

    const unitsStr = btn.dataset.chUnits;
    if (unitsStr === '3' || unitsStr === '9' || unitsStr === '81') {
      this.setHiddenUnits(Number(unitsStr) as HiddenUnitCount);
      return;
    }

    const landscape = btn.dataset.chLandscape as LandscapeKind | undefined;
    if (landscape) {
      this.setLandscape(landscape);
      return;
    }

    const lrStr = btn.dataset.chLr;
    if (lrStr !== undefined) {
      const parsed = Number(lrStr);
      if (Number.isFinite(parsed)) this.setLearningRate(parsed);
      return;
    }

    const racerId = btn.dataset.chRacer as OptimizerRacerId | undefined;
    if (racerId) {
      this.toggleRacer(racerId);
      return;
    }

    const sampleStr = btn.dataset.chSample;
    if (sampleStr !== undefined) {
      const parsed = Number(sampleStr);
      if (Number.isFinite(parsed)) this.setSelectedSample(parsed);
      return;
    }

    const passMode = btn.dataset.chPass as BackpropPassMode | undefined;
    if (passMode) {
      this.setPassMode(passMode);
      return;
    }

    const bpAct = btn.dataset.chBpAct as FoldActivation | undefined;
    if (bpAct) {
      this.setBackpropActivation(bpAct);
      return;
    }

    const driveStr = btn.dataset.chDrive;
    if (driveStr !== undefined) {
      const parsed = Number(driveStr);
      if (Number.isFinite(parsed)) this.setSaturationDrive(parsed);
      return;
    }

    const deepAct = btn.dataset.chDeepAct as DeepActivation | undefined;
    if (deepAct) {
      this.setDeepActivation(deepAct);
      return;
    }

    const deepScaleStr = btn.dataset.chDeepScale;
    if (deepScaleStr !== undefined) {
      const parsed = Number(deepScaleStr);
      if (Number.isFinite(parsed)) this.setDeepWeightScale(parsed);
      return;
    }

    const skipStr = btn.dataset.chSkip;
    if (skipStr === 'on' || skipStr === 'off') {
      this.setSkipConnections(skipStr === 'on');
      return;
    }

    const normStr = btn.dataset.chNorm;
    if (normStr === 'on' || normStr === 'off') {
      this.setLayerNorm(normStr === 'on');
      return;
    }

    const deepPreset = btn.dataset.chDeepPreset;
    if (deepPreset) {
      this.running = false;
      if (deepPreset === 'sigmoid-1') {
        this.ch03Engine.configure({ deepActivation: 'sigmoid', deepWeightScale: 1.0, resetWeights: true });
      } else if (deepPreset === 'tanh-tiny') {
        this.ch03Engine.configure({ deepActivation: 'tanh', deepWeightScale: 0.55, resetWeights: true });
      } else if (deepPreset === 'tanh-bal') {
        this.ch03Engine.configure({ deepActivation: 'tanh', deepWeightScale: 1.12, resetWeights: true });
      } else if (deepPreset === 'relu-1') {
        this.ch03Engine.configure({ deepActivation: 'relu', deepWeightScale: 1.0, resetWeights: true });
      } else if (deepPreset === 'relu-wide') {
        this.ch03Engine.configure({ deepActivation: 'relu', deepWeightScale: 1.65, resetWeights: true });
      }
      this.publishSnapshot();
      this.renderContextControls();
      this.syncPlaybackHud();
      return;
    }

    const view = btn.dataset.chView as ViewPreset | undefined;
    if (view) {
      this.setView(view);
      return;
    }

    const action = btn.dataset.chapterAction;
    if (action === 'play') {
      this.setRunning(!this.running);
    } else if (action === 'step') {
      this.stepOnce();
    } else if (action === 'reset') {
      this.reset();
    } else if (action === 'prev-beat') {
      this.stepBeatNavigation(-1);
    } else if (action === 'next-beat') {
      this.stepBeatNavigation(1);
    } else if (action === 'toggle-card') {
      this.setCardCollapsed(!this.cardCollapsed);
    } else if (action === 'orbit') {
      this.orbitEnabled = !this.orbitEnabled;
      this.scene.setOption('orbit', this.orbitEnabled);
      this.syncViewButtons();
    } else if (action === 'bloom') {
      this.bloomEnabled = !this.bloomEnabled;
      this.scene.setOption('bloom', this.bloomEnabled);
      btn.classList.toggle('active', this.bloomEnabled);
    } else if (action === 'keys') {
      this.showKeys = !this.showKeys;
      this.keysBannerEl.hidden = !this.showKeys;
      btn.classList.toggle('active', this.showKeys);
    } else if (action === 'glossary') {
      this.setGlossaryOpen(!this.showGlossary);
    } else if (action === 'close-glossary') {
      this.setGlossaryOpen(false);
    } else if (action === 'digression') {
      this.setDigressionOpen(!this.showDigression);
    } else if (action === 'close-digression') {
      this.setDigressionOpen(false);
    } else if (action === 'trace-wave') {
      this.backpropView?.triggerWave(2.0);
    } else if (action === 'toggle-clip') {
      this.setClipGradients(!this.ch03Engine.clipGradients);
    } else if (action === 'toggle-skip') {
      this.setSkipConnections(!this.ch03Engine.skipConnections);
    } else if (action === 'open-lab') {
      this.onOpenLabCallback?.();
    }
  };

  /** Collapsed keeps the title, lede, live hint and PREV/NEXT; only the detail text folds away. */
  private setCardCollapsed(collapsed: boolean): void {
    this.cardCollapsed = collapsed;
    this.cardBodyEl.hidden = collapsed;
    this.cardEl.classList.toggle('is-collapsed', collapsed);
    this.collapseCardBtn.textContent = collapsed ? '+' : '−';
    this.collapseCardBtn.setAttribute('aria-expanded', String(!collapsed));
    if (collapsed) this.explainTip.hide();
  }

  private setGlossaryOpen(open: boolean): void {
    this.showGlossary = open;
    this.glossaryEl.hidden = !open;
    this.glossaryBtn.classList.toggle('active', open);
    this.glossaryBtn.setAttribute('aria-expanded', String(open));
    if (open) {
      this.setDigressionOpen(false);
      this.renderGlossaryList(this.glossaryFilterEl.value);
    }
    this.syncDrawerFlag();
  }

  private setDigressionOpen(open: boolean): void {
    this.showDigression = open && Boolean(this.activeBeat.digression);
    this.digressionEl.hidden = !this.showDigression;
    this.digressionBtn.classList.toggle('active', this.showDigression);
    this.digressionBtn.setAttribute('aria-expanded', String(this.showDigression));
    if (this.showDigression) {
      this.setGlossaryOpen(false);
    }
    this.syncDrawerFlag();
  }

  /** On a phone an open drawer takes the card's grid cell (see `.has-drawer` in style.css). */
  private syncDrawerFlag(): void {
    const open = this.showGlossary || this.showDigression;
    this.hudEl.classList.toggle('has-drawer', open);
    // The card disappears with its terms, so a tip anchored to one of them has to go too.
    const cardHidden =
      open && typeof window.matchMedia === 'function' && window.matchMedia(PHONE_SCREEN_QUERY).matches;
    if (cardHidden && this.explainTip.virtualId === null) this.explainTip.hide();
  }

  private renderDigression(d: ChapterDigression): void {
    this.digressionEraEl.textContent = d.era;
    this.digressionTitleEl.textContent = d.title;
    if (d.equation) {
      this.digressionEqEl.textContent = d.equation;
      this.digressionEqEl.hidden = false;
    } else {
      this.digressionEqEl.hidden = true;
    }
    this.digressionBodyEl.replaceChildren(
      ...d.sections.map((sec) => {
        const block = document.createElement('div');
        block.className = 'chapter-digression-section';
        const h3 = document.createElement('h3');
        h3.textContent = sec.heading;
        const p = document.createElement('p');
        p.textContent = sec.body;
        block.append(h3, p);
        return block;
      }),
    );
  }

  private renderGlossaryList(filter = ''): void {
    const query = filter.trim().toLowerCase();
    const all = listGlossaryEntries();
    const matched = query
      ? all.filter(
          (entry) =>
            entry.term.toLowerCase().includes(query) ||
            entry.definition.toLowerCase().includes(query),
        )
      : all;

    this.glossaryCountEl.textContent = query
      ? `${matched.length}/${all.length}`
      : `${all.length} TERMS`;

    if (matched.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'chapter-glossary-empty';
      empty.textContent = 'No matching terms.';
      this.glossaryListEl.replaceChildren(empty);
      return;
    }

    this.glossaryListEl.replaceChildren(
      ...matched.map((entry) => {
        const item = document.createElement('div');
        item.className = 'chapter-glossary-item';
        const dt = document.createElement('dt');
        dt.textContent = entry.term;
        const dd = document.createElement('dd');
        dd.textContent = entry.definition;
        item.append(dt, dd);
        return item;
      }),
    );
  }

  private stepBeatNavigation(delta: -1 | 1): void {
    const beats = beatsForChapter(this.activeChapterId);
    const idx = beats.findIndex((b) => b.id === this.activeBeat.id);
    const nextIdx = idx + delta;
    if (nextIdx >= 0 && nextIdx < beats.length) {
      this.selectBeat(beats[nextIdx].id);
      return;
    }
    if (delta === 1 && this.activeChapterId === '01') {
      this.selectChapter('02', CHAPTER_02_BEATS[0].id);
    } else if (delta === 1 && this.activeChapterId === '02') {
      this.selectChapter('03', CHAPTER_03_BEATS[0].id);
    } else if (delta === -1 && this.activeChapterId === '02') {
      this.selectChapter('01', CHAPTER_01_BEATS[CHAPTER_01_BEATS.length - 1].id);
    } else if (delta === -1 && this.activeChapterId === '03') {
      this.selectChapter('02', CHAPTER_02_BEATS[CHAPTER_02_BEATS.length - 1].id);
    }
  }

  /** A tip is anchored to where its term was when opened; scrolling the card would strand it. */
  private readonly onCardScroll = (): void => {
    if (this.explainTip.virtualId === null) this.explainTip.hide();
  };

  private readonly onHudInput = (e: Event): void => {
    const input = e.target;
    if (!(input instanceof HTMLInputElement)) return;
    if (input.dataset.chInput === 'foldMorph') {
      this.setFoldMorph(Number(input.value), false);
    } else if (input.dataset.chInput === 'learningRate') {
      const lr = Number(input.value);
      if (Number.isFinite(lr) && lr > 0) {
        this.ch02Engine.setLearningRate(lr);
        const out = this.contextControlsEl.querySelector<HTMLElement>(
          'output[data-ch-field="lrOut"]',
        );
        if (out) out.textContent = lr.toFixed(2);
        this.publishSnapshot();
      }
    } else if (input.dataset.chInput === 'saturationDrive') {
      const drive = Number(input.value);
      if (Number.isFinite(drive)) {
        this.running = false;
        this.ch03Engine.setSaturationDrive(drive);
        const out = this.contextControlsEl.querySelector<HTMLElement>(
          'output[data-ch-field="driveOut"]',
        );
        if (out) out.textContent = drive.toFixed(2);
        this.publishSnapshot();
        this.syncPlaybackHud();
      }
    } else if (input.dataset.chEdge) {
      const edgeId = input.dataset.chEdge as BackpropEdgeId;
      const val = Number(input.value);
      if (Number.isFinite(val)) {
        this.running = false;
        this.ch03Engine.setWeight(edgeId, val);
        const out = this.contextControlsEl.querySelector<HTMLElement>(
          `output[data-ch-field="edgeOut-${edgeId}"]`,
        );
        if (out) out.textContent = val.toFixed(2);
        this.publishSnapshot();
        this.syncPlaybackHud();
      }
    } else if (input.dataset.chInput === 'glossaryFilter') {
      this.renderGlossaryList(input.value);
    }
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (e.key === 'Escape' && (this.showGlossary || this.showDigression)) {
      this.setGlossaryOpen(false);
      this.setDigressionOpen(false);
      return;
    }
    if (
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLSelectElement ||
      e.target instanceof HTMLTextAreaElement ||
      e.ctrlKey ||
      e.metaKey ||
      e.altKey
    ) {
      return;
    }
    const key = e.key.toLowerCase();
    if (key === ' ') {
      e.preventDefault();
      this.setRunning(!this.running);
    } else if (key === '.' || key === 's') {
      this.stepOnce();
    } else if (key === 'r') {
      this.reset();
    } else if (key === '[') {
      this.stepBeatNavigation(-1);
    } else if (key === ']') {
      this.stepBeatNavigation(1);
    } else if (key === '1') {
      this.setView('iso');
    } else if (key === '2') {
      this.setView('top');
    } else if (key === '3') {
      this.setView('front');
    } else if (key === '4') {
      this.setView('side');
    } else if (key === 'o') {
      this.orbitEnabled = !this.orbitEnabled;
      this.scene.setOption('orbit', this.orbitEnabled);
      this.syncViewButtons();
    } else if (key === 'b') {
      this.bloomEnabled = !this.bloomEnabled;
      this.scene.setOption('bloom', this.bloomEnabled);
      const bloomBtn = this.topSwitchEl.querySelector<HTMLButtonElement>(
        '[data-chapter-action="bloom"]',
      );
      bloomBtn?.classList.toggle('active', this.bloomEnabled);
    } else if (key === 'g') {
      this.setGlossaryOpen(!this.showGlossary);
    }
  };

  private query<T extends HTMLElement>(parent: HTMLElement, selector: string): T {
    const el = parent.querySelector<T>(selector);
    if (!el) throw new Error(`Missing chapter HUD element: ${selector}`);
    return el;
  }
}

export function beatsForChapter(chapterId: ChapterId): readonly ChapterBeatSpec[] {
  if (chapterId === '02') return CHAPTER_02_BEATS;
  if (chapterId === '03') return CHAPTER_03_BEATS;
  return CHAPTER_01_BEATS;
}

export function inferChapterFromBeat(beatId: ChapterBeatId | undefined): ChapterId | undefined {
  if (!beatId) return undefined;
  if (CHAPTER_03_BEATS.some((b) => b.id === beatId)) return '03';
  if (CHAPTER_02_BEATS.some((b) => b.id === beatId)) return '02';
  if (CHAPTER_01_BEATS.some((b) => b.id === beatId)) return '01';
  return undefined;
}
