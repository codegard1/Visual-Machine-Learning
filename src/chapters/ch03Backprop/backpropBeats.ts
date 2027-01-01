import type { Chapter03BeatId, ChapterBeatSpec, ChapterDigression } from '../types';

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
      'SCRUB DRIVE z₁ between ACTIVE (0.0) and SATURATED (+3.1). Then switch to RELU, press OFF (−1.4) and hit TRACE WAVE to watch the blame pulse stop at h₁.',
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
    lede: 'Stack six layers and the backward pass multiplies by one local slope per layer. The product can starve Layer 1 or swamp it.',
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
        label: 'Layer-by-layer product',
        gloss: 'Five factors carry the gradient from Layer 6 back to Layer 1. On this sigmoid chain each is about 0.22, and 0.22⁵ ≈ 0.0005. Factors above 1 grow it just as fast.',
        sceneKey: 'deep-skyline',
      },
    ],
    narrative: [
      'A sigmoid multiplies the gradient by σ′ ≤ 0.25 at every layer: Layer 1 gets about 0.0005× the gradient Layer 6 gets, a [[vanishing gradient|vanishing-gradient]]. RUN leaves the loss at 0.211.',
      'On WIDE RELU Layer 1 gets 7.76×: an [[exploding gradient|exploding-gradient]]. [[Xavier / He initialization|xavier-he-init]] picks the scale that holds the gradient: MID for ReLU, WIDE for tanh. [[Gradient clipping|gradient-clipping]] caps the step.',
    ],
    prompt:
      'SWITCH UNIT AND INIT SCALE and read the ratio below. RUN WIDE RELU with CLIP ∇ off: every unit switches off and the loss sticks at 0.211. With CLIP ∇ on it trains in 543 steps.',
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
      'Even on the exact same 6-layer sigmoid chain that froze Layer 1 in Beat 05, the +1 derivative term keeps Layer 1’s skyline bar alive: it now gets 1.70× the gradient Layer 6 gets, where it got 0.0005×.',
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
    lede: 'Skip rails keep the gradient alive, but with wide weights every +x block multiplies the signal. Pre-norm makes each block add to it instead.',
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
      'On WIDE RELU with [[skip|skip-connection]] rails each block multiplies its input by about 2.5: by Layer 6 the signal is 247 and the gradient 10,192, an [[exploding gradient|exploding-gradient]].',
      '[[LayerNorm / RMSNorm|layer-norm]] rescales each block’s input to size 1, so each block adds about 2 instead: Layer 6 reads 12.7 and the gradient 36. This is the block inside modern Transformers. It holds the size of the signal, not of the step.',
    ],
    prompt:
      'TOGGLE PRE-NORM OFF and read Layer 6: 247 where it was 12.7. Turn it back ON and RUN: the loss falls under 0.015 at step 1,332. With CLIP ∇ off it runs away by step 5.',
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
