# Visual-Machine-Learning

Yet another visualization of machine learning algorithms.

**VML // CAD-1** is a real-time isometric 3D telemetry dashboard that trains a
tiny character-level language model in the browser and visualizes every step
in a 1980s CAD-workstation aesthetic (vector linework, drafting grids,
phosphor/amber readouts). Pure TypeScript — no Python, no external assets.

## Quick start

```bash
npm install
npm run dev        # Vite dev server at http://localhost:5173
npm test           # Vitest unit tests (model, gradients, loop, store)
npm run build      # Type-check (tsc, strict) + production bundle in dist/
```

## Controls

| Input              | Action                                   |
| ------------------ | ---------------------------------------- |
| `SPACE` / RUN-HALT | Play / pause training                    |
| `.` or `S` / STEP  | Run exactly one SGD step (pauses first)  |
| `R` / RESET        | Re-initialize the model with a new seed  |
| LR slider          | Learning rate (log scale, 0.001 – 2)     |
| SPD slider         | SGD steps per animation frame (1 – 64)   |
| `1`–`4`            | ISO / TOP / FRONT / SIDE camera presets  |
| `G` `L` `P` `O`    | Toggle grid, weight links, pulses, orbit |
| Drag / wheel       | Rotate / zoom the orthographic camera    |

## The stage: swappable pipeline components

The right-hand `STAGE // PIPELINE` panel has one selector per pipeline slot, in
data-flow order. Swap a component and its 3D fixture changes in place while the
rest of the pipeline keeps running.

| Rail     | Slot        | Swap effect                                                        |
| -------- | ----------- | ------------------------------------------------------------------ |
| Forward  | CORPUS      | Restarts the run on a new dataset                                  |
| Forward  | EMBED PROBE | Mounts a probe fed by the live embedding table (observer only)     |
| Forward  | MODEL       | Mounts a different core architecture                               |
| Forward  | WEIGHT INIT | Restarts the run from a different draw (scaled, He, tiny, wide)    |
| Forward  | HIDDEN UNIT | Hot swap: keeps weights and step count                             |
| Backward | OPTIMIZER   | Hot swap; mounts a loss-slice race on the stage corpus/hidden unit |
| Backward | LR POLICY   | Hot swap: fixed, warmup, cosine, step decay, or the UCB1 bandit    |

- Hot swaps drop a marker on the metric trace, and the `SWAP ... Δ` readout
  shows the change in smoothed loss since the swap.
- Click a slot label to frame its fixture; the camera also reframes whenever a
  fixture is mounted or removed.
- A core opts into a slot by exposing a `select` hyperparameter with the slot's
  key (`src/model/pipelineStage.ts`). Slots a core does not expose render as
  fixed. Environments that do not plug into the pipeline live under `SANDBOX`.

## Game layer: duels and work orders

The `WORK ORDERS` panel (left column) turns stage experiments into a game.

- **Swap duels**: every hot swap forks a ghost run that keeps the previous
  component. Both train for 120 steps and are scored on the same held-out
  examples; the ghost's loss is drawn dashed on the metric trace. Lower loss
  wins, and the verdict pays XP toward a rank.
- **Campaign**: ten work orders on the Char-MLP stage (reach a loss within a
  step budget, or win duels, sometimes with a required component or slot). Stars reward speed or margin. Each order unlocks
  components; in campaign mode locked components cannot be mounted.
- **Field notes**: the panel keeps a W-L-D record and mean margin for each
  swap matchup you have tested, so results accumulate across runs.
- **Free play** (default) keeps every component available; duels and XP still
  run.
- Progress is stored in the browser (`localStorage`, key `vml.game.v1`).
- `COPY STAGE LINK` copies a URL such as `?stage=optimizer:adam,activation:relu`
  that reopens the app with those components mounted.

## Architecture

```
src/
├── main.ts            Composition root: loop → store → scene + HUD, RAF loop, HMR teardown
├── style.css          HUD theme (CSS custom properties mirror scene/palette.ts)
├── telemetry/
│   ├── types.ts       NetworkTopology, TrainingSnapshot, TrainingStatus, events
│   └── store.ts       TelemetryStore: subscribe / publish / setStatus / reset, capped loss history
├── model/
│   ├── rng.ts         Seeded PRNG (mulberry32 + Box–Muller)
│   ├── corpus.ts      Built-in corpus + character Vocabulary
│   ├── charModel.ts   MLP LM: embeddings → tanh → softmax, hand-written backprop
│   ├── trainer.ts     Minibatch SGD, probe example, top-k softmax, sampling → TrainingSnapshot
│   └── loop.ts        TrainingLoop: play / pause / step / reset / LR / steps-per-tick
├── scene/
│   ├── sceneController.ts  Renderer, resize observer, input, view options, dispose()
│   ├── cameraRig.ts        Orthographic camera, isometric/ortho presets, eased orbit & zoom
│   ├── cadGrid.ts          Floor grid, drafting walls, dashed axes, ticks, labels
│   ├── networkView.ts      Layer node panels (InstancedMesh), weight lines, activation pulses
│   ├── textSprite.ts       Canvas-texture monospace labels
│   ├── palette.ts          Theme colours
│   └── dispose.ts          GPU resource cleanup helper
└── hud/
    ├── hud.ts         Retro DOM overlay: telemetry, softmax top-k, sample, controls
    └── sparkline.ts   Cross-entropy trace on a 2D canvas
```

Data flows one way: `TrainingLoop` publishes `TrainingSnapshot`s into the
`TelemetryStore`; `SceneController` and `Hud` subscribe and render. The HUD
sends user intent back through the `HudActions` interface implemented in
`main.ts`. Modules only share types from `src/telemetry/types.ts`.

### Model

A Bengio-style MLP: the previous 3 characters are embedded (6-d each),
concatenated, passed through a 24-unit tanh layer and a softmax over the
vocabulary. Loss is mean cross-entropy over a 32-example minibatch, optimized
with plain SGD. Telemetry per step includes loss/EMA, learning rate, layer
activations for a probe example, full weight matrices with |w| statistics,
top-k next-token probabilities and a periodically refreshed sampled string.

### Resource lifecycle

- **Reset** emits a new topology; the scene disposes the old `NetworkView`
  (geometries, materials, sprite textures) and builds a fresh one.
- **Resize** only updates the renderer drawing buffer and camera frustum.
- **HMR / teardown** cancels the RAF loop, unsubscribes, and disposes the
  HUD listeners, scene, renderer and canvas.

### Extension points (Antigravity)

Search the code for `EXTENSION POINT (Antigravity)`. Key seams:

- `telemetry/types.ts`: add optional snapshot fields (gradients, attention, ...).
- `telemetry/store.ts`: replace with a reactive store or remote transport.
- `model/charModel.ts`: swap in a transformer / WebGPU implementation.
- `model/loop.ts`: move the trainer into a WebWorker.
- `scene/sceneController.ts`: add post-processing (bloom, CRT) passes.
- `hud/hud.ts`: add panels as independent `<section>`s.
- `main.ts`: the only place that binds concrete implementations together.
