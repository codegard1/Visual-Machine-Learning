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

- Cores that train on text show a `MODEL // SAMPLE` panel next to
  `CORPUS // STREAM`: the newest generated text on top, older samples fading
  below, with words that also occur in the corpus lit. On the Char-MLP the two
  panels are part of the network view and a dashed floor rail runs back to the
  sample panel from the softmax layer. Other cores mount them as a
  `CorpusStationView` in the pipeline's `corpus` slot (the Transformer does);
  a core only has to supply its corpus text, read position and latest sample.
- Hot swaps drop a marker on the metric trace, and the `SWAP ... Δ` readout
  shows the change in smoothed loss since the swap.
- Click a slot label to frame its fixture; the camera also reframes whenever a
  fixture is mounted or removed.
- A core opts into a slot by exposing a `select` hyperparameter with the slot's
  key (`src/model/pipelineStage.ts`). Slots a core does not expose render as
  fixed. Environments that do not plug into the pipeline live under `SANDBOX`.
- Slots by core: Char-MLP exposes all of them. MLP Fold, CNN, Transformer and
  VAE expose OPTIMIZER and LR POLICY (Adam is their baseline; no bandit); the
  Transformer also exposes CORPUS and MLP Fold exposes HIDDEN UNIT. On these
  cores a structural swap rebuilds the engine.
- Checkpoints record the mounted optimizer, hidden unit and LR policy, so
  scrubbing or reopening a saved run remounts the components that were active
  at that step.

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

## The Monograph

The app opens on the Monograph, an interactive book in six chapters (the perceptron and XOR,
loss and gradients, backpropagation, deep learning, AlexNet and the sliding window, language models
on letters). Each chapter is a sequence of beats with a live stage; `?chapter=4&beat=05-longer`
opens one directly. The CAD workstation described above is one click away (CAD LAB).

### The photo set (Chapter 01, REAL PHOTOS)

Chapter 01's last beat trains a perceptron on 1,000 small photographs of cats and dogs. The
photographs are **not in this repository or in the app bundle**. The beat fetches them from the
storage API (`GET /api/datasets/cats-dogs-16`, about 310 kB), which reads them
from MongoDB in production and from the git-ignored folder `data/datasets/` in development.
Until the set is installed the beat says so and the rest of the book works as usual.

```bash
# 1. Build the data set from a local copy of the source archive (Python 3, Pillow, NumPy).
#    The script also checks what the beat tells the reader, that no flat cut sorts the
#    training photos, and stops if that is not so.
python3 scripts/photo-set-build.py cats_and_dogs_filtered.zip cats-dogs-16.json

# 2. Install it for `npm run dev` (writes data/datasets/cats-dogs-16.json).
npm run dataset:import -- cats-dogs-16.json --local-only

# 3. Install it for the deployed site: the same command with the site's MongoDB settings.
MONGODB_URI='mongodb+srv://...' MONGODB_DB_NAME='vml_cad' npm run dataset:import -- cats-dogs-16.json
```

In PowerShell, set the two variables first:

```powershell
$env:MONGODB_URI = 'mongodb+srv://...'; $env:MONGODB_DB_NAME = 'vml_cad'
npm run dataset:import cats-dogs-16.json
```

The local copy is always written first. If the MongoDB step then fails (a rejected password, an
address missing from the Atlas Network Access list), the command says which in one line and exits
with status 1; `npm run dev` already has the photographs.

Step 3 stores one document in the `datasets` collection. The deployed function answers for it
without a sign-in (the book is public), read-only, rate-limited per address, and keeps it in
memory between requests. See `THIRD_PARTY_NOTICES.md` for where the photographs come from and
what is not yet known about their licence.

### The word list (Chapter 06)

Chapter 06 trains its models in the browser on 8,000 English words. The list is part of the
chapter's own code (24,309 words, about 30 kB compressed), so nothing has to be installed. It comes
from SCOWL, whose terms allow reuse: see `THIRD_PARTY_NOTICES.md`. To build it again, unpack the
archive named there and run:

```bash
python3 -I scripts/word-list-build.py scowl-2020.12.07 src/chapters/ch06LanguageModels/wordData.ts
```

A different list changes the numbers in the chapter's text. `npx tsx
scripts/language-models-measure.ts` prints them over ten random starts, and
`languageModels.claims.test.ts` says which sentences no longer hold.

## Architecture

```
src/
├── main.ts            Entry point: parses URL options and mounts the Monograph, the CAD Lab or the workbench
├── deferredMode.ts    Fetches the CAD Lab's code when the Lab is first opened (loading and failure notices)
├── workstation.ts     The CAD Lab's composition root: simulation loop, scene, HUD panels, stage swaps, game layer, persistence
├── style.css          HUD theme (CSS custom properties mirror scene/palette.ts)
├── telemetry/         Shared types (descriptors, snapshots, hyperparameter specs) and the TelemetryStore
├── model/
│   ├── registry.ts        AlgorithmRegistry: descriptor + engine + scene + summarizer per algorithm
│   ├── simulationLoop.ts  Play / pause / step / reset for any AlgorithmEngine
│   ├── pipelineStage.ts   Stage slots (corpus, probe, model, init, unit, optimizer, LR policy) and the slot contract
│   ├── trainer.ts         Char-MLP trainer: optimizers, hidden units, LR schedules, bandit LR, weight inits
│   ├── charModel.ts       Char-MLP forward pass and hand-written backprop
│   ├── slotOptimizer.ts   Swappable update rule + LR schedule shared by the MLP, CNN, Transformer and VAE cores
│   ├── swapDuel.ts        Ghost fork that scores a swap against the component it replaced
│   ├── stageRecord.ts     Records the mounted components in each checkpoint
│   ├── baselineBridge.ts  Sidecar fixtures: optimizer race, live embedding probes
│   ├── corpus.ts, rng.ts  Corpus catalog and vocabulary; seeded PRNG
│   └── wave1..wave4/      Engines: classic ML, kernels and trees, neural cores, RL
├── game/              Work orders (missions.ts) and persisted progress, ranks, field notes (progress.ts)
├── scene/             three.js views: pipelineScene (slot layout), networkView, cameraRig, per-algorithm fixtures
├── hud/               DOM panels: pipelineConfigurator, gamePanel, inspectors, runScrubber, comparisonPanel
├── chapters/          The Monograph: the chapter shell, one module per chapter, beat text and glossary
├── datasets/          Data the app fetches instead of bundling (the photo-set format and loader)
├── storage/           Run and checkpoint repositories (memory, SQLite, MongoDB, HTTP client)
├── server/            Storage API middleware, request guards and data-set storage
├── auth/              Identity client for the hosted storage backend
└── bench/, fixtures/  Component workbench and its sample data
```

Data flows one way: the `SimulationLoop` steps the active engine and publishes
snapshots; the `Workstation` forwards them to the mounted scene and the HUD
panels. Panels send user intent back through small action interfaces
implemented in `workstation.ts`. Engines know nothing about the scene or HUD.

### Model

The default core is a Bengio-style MLP: the previous 3 characters are embedded
(6-d each), concatenated, passed through one to three 24-unit hidden layers
and a softmax over the vocabulary. Loss is mean cross-entropy over a
32-example minibatch. Every stage slot changes one part of that loop; the
other pipeline cores (MLP Fold, CNN, Transformer, VAE) expose the slots listed
above.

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
- `workstation.ts`: the only place that binds concrete implementations together.

### Bundles

The production build has these application chunks, each under Vite's 500 kB warning: `index` (the
Monograph's shell, Chapter 01, every chapter's text and the shared scene code), one chunk for each
chapter from 02 onwards, and `workstation` (the CAD Lab), next to the two three.js chunks set up in
`vite.config.ts`. A chapter's chunk is fetched when the reader first goes to it
(`src/chapters/chapterCode.ts`). `main.ts` imports the Lab with a dynamic `import()`, so a reader
of the Monograph does not download it; pointing at the CAD LAB button starts the fetch.

The split holds only while the Monograph does not import Lab code. Two things undo it without any
error: importing anything from `workstation.ts` outside `main.ts`'s dynamic import, and importing a
value (not a type) through the `src/scene` barrel, which re-exports every Lab view. Import scene
modules by their own path (`scene/sceneController`, `scene/palette`, ...). `npm run build` prints
the chunk sizes, and `e2e/modeSplit.spec.ts` fails if the Monograph requests Lab code.
