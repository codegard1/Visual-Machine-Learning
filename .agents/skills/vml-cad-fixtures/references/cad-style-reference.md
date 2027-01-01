# VML // CAD-1 Style Reference

Authoritative visual, spatial, and lifecycle specifications extracted from `src/scene/palette.ts`, `src/scene/cadGrid.ts`, `src/scene/textSprite.ts`, `src/scene/dispose.ts`, `src/scene/testHelpers.ts`, and `src/style.css`.

## Color Palette

| Token | Hex / Value | 3D Role (`PALETTE`) | HUD CSS Var | Semantic Usage |
| :--- | :--- | :--- | :--- | :--- |
| Background | `#04070a` | `PALETTE.background` | `--bg` | Renderer clear color, page backdrop |
| Panel Fill | `rgba(4, 12, 10, 0.82)` | — | `--panel` | Translucent HUD panel background |
| Minor Grid | `#0c2a1f` | `PALETTE.gridMinor` | — | Sub-unit CAD floor grid lines |
| Major Grid | `#145c3d` | `PALETTE.gridMajor` | `--grid` | 5-unit CAD floor grid divisions |
| Drafting Wall | `#0a1f2a` | `PALETTE.wall` | — | Back XY (`z=-10`) and YZ (`x=-10`) walls |
| Frame | `#2f8f6a` | `PALETTE.frame` | `--line` | Panel borders, axis ticks, ghost baselines, low surface contour |
| Dim | `#1b3b30` | `PALETTE.dim` | `--dim` | Dashed dividers, low-confidence tethers, subtle borders |
| Phosphor | `#39ff9c` | `PALETTE.phosphor` | `--phosphor` | Class 0, Y axis, primary active state (`RUNNING`), registration corners |
| Amber | `#ffb02e` | `PALETTE.amber` | `--amber` | Class 1, X axis, `h2` headings, high loss surface, `CONVERGED` badge |
| Cyan | `#3ce6ff` | `PALETTE.cyan` | `--cyan` | Class 2, Z axis, `h3` headings, decision planes, highlight brackets, projections |
| Magenta | `#ff4fd8` | `PALETTE.magenta` | `--magenta` | Class 3, Adam / 4th series, secondary planes |
| Alert | `#ff3d5a` | `PALETTE.alert` | `--alert` | Mistakes only: misclassified lattice nodes, photos on the wrong side, wrong-side histogram bars |
| Readout Text | `#b8ffd9` | — | `--text` | Primary monospace HUD body text |

### Series & Label Indexing Order
Multi-class / multi-series scenes cycle through `['phosphor', 'amber', 'cyan', 'magenta']` (`0 -> phosphor`, `1 -> amber`, `2 -> cyan`, `3 -> magenta`, `-1 -> dim`).

---

## Stage Coordinates & Spatial Envelope

`createCadGrid(size = 20, divisions = 40, height = 8)` in `src/scene/cadGrid.ts` establishes:
- **Floor plane**: `y = 0`, spanning `[-10, 10]` on X and Z. Place floor overlays (contours, decision grids, floor label strips) at `y = 0.025–0.03` so they clear the major grid (`y = 0.002`) and ticks (`y = 0.01`) without z-fighting.
- **Drafting walls**: Vertical grids at `z = -10` and `x = -10`, rising to `y = 8`.
- **Axes**: `+X` (amber), `+Y` (phosphor), `+Z` (cyan) solid positive rays + dashed negative `-X`/`-Z` rays.
- **Recommended active payload envelope**: Keep scene content within `X, Z ∈ [-6, 6]` and `Y ∈ [0.03, 6]` so it frames cleanly under all `CameraRig` presets (`iso`, `top`, `front`, `side`).

---

## Three.js Material & Geometry Conventions

- **Materials**:
  - `THREE.MeshBasicMaterial`: `transparent: true`, `opacity: 0.10–0.16`, `depthWrite: false`, `side: THREE.DoubleSide` for surfaces/decision planes/tiles; solid `MeshBasicMaterial({ color })` for instanced point cubes and head markers.
  - `THREE.LineBasicMaterial`: `opacity: 0.30–0.75` (`transparent: true` when < 1) for wireframes, tethers, contours, trajectories, and ellipsoids.
  - `THREE.LineDashedMaterial`: `dashSize: 0.25, gapSize: 0.2` (remember `line.computeLineDistances()`).
- **Instancing & Brackets**:
  - Use `THREE.InstancedMesh` for point clouds and repeated markers (`frustumCulled = false` when updating instance matrices dynamically).
  - Highlight errors/targets with wireframe `EdgesGeometry(new THREE.BoxGeometry(...))` brackets that gently pulse in `update(dt)`.
- **Labels (`src/scene/textSprite.ts`)**:
  - `createTextSprite(text, color, worldHeight)` for static labels.
  - `createDynamicTextSprite(...)` when text updates frequently without reallocating textures.
  - `createFloorLabelStrip(...)` for aligned floor axis annotations.
  - All three helpers automatically substitute a 1×1 `DataTexture` when `document` is undefined (Vitest headless Node environment). Under happy-dom they need a stubbed 2D context instead.
  - `createDynamicTextSprite` renders a space as `␣`; pass no-break spaces for prose.

---

## HUD CSS & Layout Conventions (`src/style.css`)

- **Font stack**: `FONT_STACK = '"IBM Plex Mono", "Cascadia Mono", "Consolas", "Courier New", monospace'` (12px base, `font-variant-numeric: tabular-nums` on live readouts).
- **Panels**: `.panel` gives translucent dark backdrop, `1px solid var(--line)`, inner phosphor glow, and `::before`/`::after` corner registration marks.
- **Headers**:
  - `h2`: `11px`, uppercase, `letter-spacing: 0.14em`, `var(--amber)`, bottom `1px dashed var(--dim)`.
  - `h3`: `11px`, uppercase, `letter-spacing: 0.14em`, `var(--cyan)`.
  - Use `<span class="sep">//</span>` between title prefix and subject.
- **Controls**:
  - `.row button` for compact action/toggle chips (`&.active` turns phosphor).
  - `.slider` for `<input type="range">` + `<output>`.
  - `.widget-select` for dropdown hyperparameter selectors.

---

## GPU Resource Lifecycle & Testing Rules

1. **Zero GPU allocations in `update(dt)`**: Only mutate `position`, `rotation`, `quaternion`, `scale`, existing `InstancedMesh` matrices, or pre-allocated `BufferAttribute` arrays with `.needsUpdate = true`.
2. **Full cleanup**: Dispose replaced groups via `disposeObject(group)` (`src/scene/dispose.ts`) which disposes geometries, materials, attached textures, `InstancedMesh` instances, and detaches from parent.
3. **Mandatory test checks (`src/scene/testHelpers.ts`)**:
   - `assertSceneLifecycle(factory, payloads)` exercises `apply -> update -> clearTransient -> dispose` and verifies detachment.
   - `assertFiniteGeometry(root)` rejects any `NaN`/`Infinity` in transforms, `BufferAttribute`s, `instanceMatrix`, or `instanceColor`.
   - `trackDisposals(root)` wraps `.dispose()` on geometries, materials, and textures and asserts 0 leaks.
