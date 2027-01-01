---
name: vml-cad-fixtures
description: >-
  Style guide and implementation runbook for building deterministic telemetry
  fixtures, 3D CAD visualization scenes, self-contained algorithm animations,
  and HUD inspector panels in Visual-Machine-Learning (VML // CAD-1) using its
  1980s vector-workstation aesthetic.
---

# VML // CAD-1 Fixture & Visualization Style Guide

Use this skill when creating or updating:
- Deterministic `FixtureSequence<TPayload>` generators in `src/fixtures/`
- 3D `VisualizationScene<TPayload>` primitives in `src/scene/`
- Self-contained ML algorithm animations in `src/model/` + `src/model/registry.ts`
- Retro CAD HUD inspector or telemetry panels in `src/hud/`

For exact hex tokens, stage coordinates, Three.js material recipes, and CSS rules, see [cad-style-reference.md](./references/cad-style-reference.md).

This skill covers the CAD Lab (the workstation behind `CAD LAB ▸`). The Monograph, the interactive book the app opens on (`src/chapters/`), has its own runbook: [vml-monograph-chapters](../vml-monograph-chapters/SKILL.md). Its stages follow the aesthetic rules below.

## Aesthetic Rules (Summary)

1. **Single-source palette**: Use only `PALETTE` tokens from `src/scene/palette.ts` in 3D scenes and matching CSS custom properties in `src/style.css`. Never introduce un-themed colors or gradients. Mistakes (a misclassified point, a wrong tile) are `PALETTE.alert`; do not spend one of the four series colors on them.
2. **Vector / drafting-table 3D aesthetic**:
   - Unlit CAD primitives only (`MeshBasicMaterial`, `LineBasicMaterial`, `LineDashedMaterial`, `InstancedMesh`, `EdgesGeometry` brackets). Never add Three.js lights or PBR materials (`MeshStandardMaterial`, `MeshPhongMaterial`).
   - Pair translucent fills (`opacity: 0.10–0.16`, `depthWrite: false`) with crisp wireframe edges (`opacity: 0.45–0.75`).
   - Ground floating heads, centroids, and markers to the CAD floor (`y = 0.03`) with vertical drop-lines and contour/grid projections.
3. **CAD HUD typography**:
   - Monospace (`FONT_STACK`), uppercase labels, `//` section separators (`PANEL // SUBTITLE`), dashed section dividers, corner registration marks (`.panel`), and `tabular-nums` alignment for live metrics.

## Self-Contained Animation Checklist

When implementing or tuning a live algorithm visualization:

1. **Start far from optimum**: Use misaligned/adversarial initial weights, bunched origin centroids, or non-trivial synthetic data (ill-conditioned ravines, anisotropic clusters, interleaving moons) so convergence is visually unmistakable from step 0.
2. **Set deliberate pacing**: Configure `defaultStepIntervalSec` on the `AlgorithmEntry` in `src/model/registry.ts` using an exact stop from `SPEED_STOPS` (`src/model/speedScale.ts`, e.g., `0.125`, `0.25`, `0.5`) so convergence unfolds over ~4–10 seconds instead of finishing in < 0.2 s at 60 FPS.
3. **Interpolate smoothly in `update(dt)`**:
   - Cache previous target transforms across `apply(payload)` calls and lerp/slerp inside `update(dt)` without allocating GPU resources (`BufferGeometry`, `Material`, `Texture`).
   - Snap directly to target when `dt >= 0.2` or `payload.step === 0` so paused deterministic stepping (`WorkstationController` calls `scene.update(0.25)`) and screenshot tests remain exact.
4. **Expose algorithmic mechanics visually**: Render the math directly — gradient/velocity vectors, oriented covariance ellipses (`rotationY`), orthogonal projection drop-lines (`projectionTargets`), centroid trails, decision hyperplanes + floor probability grids, and highlight brackets on errors.
5. **Lifecycle & convergence**: Emit `converged: boolean` on snapshots and surface it through `AlgorithmTelemetrySummary.converged` so the workstation displays `CONVERGED` and can hold + auto-reseed (`LOOP`).

## Procedures

### 1. Deterministic Fixture Sequence (`src/fixtures/`)

1. Implement `FixtureSequence<TPayload>` (`src/fixtures/types.ts`) using `Rng` (`src/model/rng.ts`) with an explicit numeric `seed` parameter.
2. Precompute or compute `getStep(stepIndex)` **statelessly** (clamping `stepIndex` to `[0, stepCount - 1]`) and return fresh defensive copies (`.slice()`) of typed arrays so callers cannot mutate fixture state.
3. Keep all coordinates inside the CAD drafting envelope (`X, Z ∈ [-6, 6]`, `Y ∈ [0.03, 6]`).
4. Re-export the factory and preset types from `src/fixtures/index.ts`, wire them into `src/bench/registry.ts` for isolated `/?bench=<id>` inspection, and add determinism + finiteness tests in `src/fixtures/fixtures.test.ts`.

### 2. 3D `VisualizationScene` Primitive (`src/scene/`)

1. Implement `VisualizationScene<TPayload>` (`src/scene/types.ts`) with `readonly kind`, `readonly root = new THREE.Group()`, `apply(payload)`, `update(dt)`, `clearTransient()`, `setOption(key, value)`, and `dispose()`.
2. Support `links` (wireframes, tethers, grids, surfaces) and `pulses` (moving heads, brackets, labels, vectors) toggles via `setOption`.
3. Use `createTextSprite` / `createDynamicTextSprite` / `createFloorLabelStrip` (`src/scene/textSprite.ts`) for all labels. Two things to know about them:
   - They fall back to 1×1 `DataTexture`s only when `document` is undefined (plain Node tests). In a test file marked `// @vitest-environment happy-dom` there is a `document` but no 2D canvas, so they throw `2D canvas context unavailable` unless the test stubs `HTMLCanvasElement.prototype.getContext` (see `stubCanvas2d` in `src/chapters/chapterController.test.ts`).
   - `createDynamicTextSprite` was built for token readouts and draws an ordinary space as a visible `␣` and a newline as `⏎`. For a sentence, replace spaces with no-break spaces (`text.replace(/ /g, '\u00a0')`) before calling `setText`. Size the canvas for the longest text: anything wider than `widthPx` is clipped without warning.
4. Release every replaced or torn-down child with `disposeObject` (`src/scene/dispose.ts`), clear transient interpolation caches in `clearTransient()` and `dispose()`, and never allocate GPU objects inside `update(dt)`. `disposeObject` also releases every texture that is a property of a material under `root` (`map` and the like); only a texture attached to nothing there needs disposing by hand.
5. To make parts of a scene explain themselves under the pointer, implement the optional `pickInspectable(ray)`, `onInspectableHover(id, clientX, clientY)` and `onInspectableClick(...)` of `VisualizationSceneHandle` (`src/scene/types.ts`). Intersect the ray with the floor plane yourself and return a stable id such as `parcel:7`; return `null` for a ray that points away from the floor or while the content is hidden.

### 3. CAD HUD Panel (`src/hud/`)

1. Attach `.panel` to the root container so it inherits corner registration marks and backdrop styling, and scope custom selectors cleanly.
2. Use uppercase `h2` (`amber`) / `h3` (`cyan`) headings, `<span class="sep">//</span>`, `.probe` metadata strips, `.slider` controls, and `.widget-select` dropdowns.
3. Unbind all DOM listeners and clear `root.replaceChildren()` in `dispose()`.

## Verification

Use the Node version in `.nvmrc`. Run after changes:
1. `npm run typecheck` — strict TypeScript check of two projects (must exit 0). `tsconfig.json` covers `src` without Node types; `tsconfig.node.json` covers the paths that may use them (`src/storage`, `src/server`, `netlify`, `scripts`, `e2e`, the config files). A test that imports `node:fs` must live in one of those paths.
2. `npm test` — Vitest suite, verifying `assertSceneLifecycle`, `assertFiniteGeometry`, `trackDisposals`, and fixture bit-identity.
3. `npm run build` — production Vite build. Note the chunk sizes it prints and mention a change of more than a few kB. The CAD Lab (`workstation`) and the Monograph (`index`) are separate chunks and each must stay under 500 kB; see the chapters skill for what keeps them apart.
4. `npm run test:e2e` — Playwright, when the change is visible in the browser. Screenshot tests compare against `e2e/__snapshots__`; update them only for a change you intended (`npm run test:e2e:update`), one test at a time (`-g "<name>"`), and look at the new image before keeping it. The suite runs Chromium on the software GL driver everywhere, so a cloud container is a valid place to record goldens. That driver logs four "GPU stall due to ReadPixels" notices per browser process on whichever page draws first; `drawOffDriverStartupNotices` (`e2e/helpers/driverNotices.ts`) draws them off on a blank page; `openWorkbench` calls it, and a spec that collects console warnings itself must call it before its first navigation. Do not read the notices as an app fault and do not filter WebGL warnings to get a test green.
   - **Resource counts.** `getStats()` reports `renderer.info.memory`, which counts a texture or geometry from the first frame it is drawn in, not from when it is created. A count therefore depends on what has been in view (an axis label off screen in ISO is counted once SIDE has drawn it) and on model state (the shapes on stage change as a model trains). A leak check compares two moments in the same state: take the baseline after one full pass of whatever the test repeats (presets, an algorithm tour), or at a fixed step with the model halted, then require no growth on the second pass. Do not add slack to make such a check pass; slack hides a leak of that size.
   - **A stale golden is a review, not a formality.** Look at the old and the new image side by side and account for every difference before re-recording. Re-recording keeps whatever is on screen, defects included.
   - **Parameter labels.** The Lab's parameter form (`HyperparamForm`) gives all its rows one label column, as wide as the longest single word in any label; labels wrap at spaces. A label therefore cannot be clipped, but a long word takes its width from the controls, so keep each word of a hyperparameter `label` to about 14 characters. `e2e/workstation.spec.ts` audits every label of every model and select option, and fails if a label leaves its column or a control falls below 60 px.
5. Preview in browser via the isolated workbench (`/?bench=<id>&fixture=<preset>&step=<n>`) or main workstation (`/?algo=<id>`). Look at the result: a scene can pass every test and still be clipped, mislabeled or unreadable.
