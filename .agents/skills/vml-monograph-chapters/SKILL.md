---
name: vml-monograph-chapters
description: >-
  Runbook for adding or changing chapters and beats of the Monograph, the
  interactive book in Visual-Machine-Learning (src/chapters/): the
  ChapterModule contract, beat text and its claims, dock controls, the
  programmatic handle, data kept out of the repository, and the checks every
  beat must pass.
---

# Monograph Chapters & Beats

Use this skill when creating or updating:
- A beat or a chapter in `src/chapters/`
- A chapter's engine, stage view, dock controls or beat text
- Data a beat needs that is too large, or too uncertain in licence, to commit

The stage follows the CAD aesthetic in [vml-cad-fixtures](../vml-cad-fixtures/SKILL.md). This file covers what is particular to the book.

## Map

| Path | Holds |
| :--- | :--- |
| `src/chapters/chapterController.ts` | The shell: navigation, reading card, dock, RUN / STEP / RESET, NEXT. Knows nothing about any one chapter. |
| `src/chapters/chapterModule.ts` | `ChapterModule` (what a chapter implements) and `ChapterHost` (what the shell gives it). |
| `src/chapters/registry.ts` | Builds one module per chapter and assembles `window.__VML_CHAPTER__`. |
| `src/chapters/chapterCode.ts` | Fetches the code of Chapters 02 onwards the first time each is opened; `pendingChapter.ts` stands in until it arrives. |
| `src/chapters/types.ts` | `MONOGRAPH_CHAPTERS`, beat id unions, `ChapterBeatSpec`, `ChapterHandle`. |
| `src/chapters/chNN…/` | Per chapter: `…Beats.ts` (text), `…Engine.ts` (the model, no DOM, no three.js), `…View.ts` (the stage), `…Chapter.ts` (the module), one test file. |
| `src/chapters/beatRouter.ts` | `BeatRoutedChapter` and `StageSwitch`, for a beat staged by a module of its own. |
| `src/chapters/glossary.ts` | Terms that beat text links to with `[[term]]` or `[[shown text|term-id]]`. |
| `src/datasets/`, `src/server/datasets.ts` | Data fetched at run time instead of bundled. |

`/?chapter=4&beat=05-longer` opens a beat directly.

## Adding a beat to a chapter

1. Add the id to the chapter's union in `types.ts` (`Chapter04BeatId`). Ids are unique across the whole book, not only the chapter; a test in `registry.test.ts` enforces it.
2. Add the `ChapterBeatSpec` to the chapter's `…Beats.ts`: `lede` (one plain sentence), `equation` with `equationParts`, `narrative`, `prompt` (what to press and what to watch for), `defaultView`.
3. Handle the beat in the module: `applyBeat` (configure the engine, set `host.running`), `publish` (`readyForNext`), `liveHint`, `renderControls`, `focusFor`, `is3DBeat`. Search the module for the previous last beat's id: several branches compare against it.
4. Add the id to `BEATS` in `e2e/chapterLayout.spec.ts`, which checks at six viewports that no panel covers another.
5. Extend the chapter's walk in `chapterController.test.ts`.

A new chapter also needs an entry in `MONOGRAPH_CHAPTERS`, its `import()` in `chapterCode.ts`, a `deferred(...)` line in `createChapterModules`, and its handle members wired in `buildHandle`.

### Chapters arrive on demand

Only Chapter 01 and every chapter's beat text come with the page. The rest of a chapter is a chunk fetched when its tab is pointed at, when the last beat of the chapter before it opens, or when it is opened. Until then `PendingChapter` is on the stage: the card shows the text, and a failed fetch says so and lets the reader move on.

- In `registry.ts`, `chapterController.ts`, `types.ts` and the `…Beats.ts` files, import only types from Chapters 02 onwards. One value import puts the whole chapter back into `index`.
- Handle members read a chapter as `ch05()?.…`: it is undefined until its code is there.
- Unit tests that walk several chapters call `beforeAll(fetchAllChapters)`, after which chapters open synchronously. Browser tests wait for `window.__VML_CHAPTER__.chapterReady` after opening a chapter.

### A beat with its own engine and view

When a beat shares nothing with its chapter's engine (Chapter 01's photographs), write it as a `ChapterModule` of its own and register it as a guest: `new BeatRoutedChapter(host, BEATS, main, new Map([[beatId, guest]]))`. The router forwards every call to the module that owns `host.beatId` and mounts all the views as one `StageSwitch`, so the existing chapter module is not touched.

### A chapter whose beats draw different things

When the beats share an engine but not a drawing (Chapter 05: a wall of pictures, a hand sweep, a neighbour table, a layer diagram), keep one view with one `THREE.Group` per drawing and a `setLayout()` that shows one of them, and have `publish()` redraw only the group on the stage. Build every group once in the constructor so that switching beats allocates nothing. Test which groups are visible on each beat (`drawn()` in the Chapter 05 walk of `chapterController.test.ts`): a view that leaves every group switched on still passes a test that only asks the view which layout it thinks it has.

### A stage that moves in turns

Chapter 06's machine acts out each state as one turn: hands come down, values travel, bars take their height, an arm brings the letter. `MachineView.apply(frame, slow)` plays a turn slowly after STEP; during RUN turns are short and skip to the latest state, so the model never waits for the drawing. Keep these rules for any stage of this kind:

- Every moving part shows a number of the model. Nothing moves for decoration.
- Parts glide to a goal (`Boxes.aim`); lines are drawn afresh each frame into one buffer (`Strands`). A whole machine is then about a dozen draw calls, plus its labels.
- With `prefers-reduced-motion` every turn is shown finished at once.
- What the dock and the hint report may not run ahead of the stage: a word written by STEP is counted when its last letter is down.

## Writing a beat

- **Every number in beat text is measured.** Run the engine at the book's seed (`host.baseSeed`, 1958), over several random starts when the result varies, and write the range you saw ("eight to eleven of 23"), never the best run. Then pin the claim with a unit test that fails if the text stops being true (see the long-run test in `ch04DeepLearning/deepLearning.test.ts`).
- **A hint states what the data shows, not what the lesson expects.** If a hint says a model memorised its training set, compute that from the held-out count and say the opposite when the count says the opposite.
- **Hints and stage banners are computed in one pure module per chapter** (`landscapeHints.ts`, `backpropHints.ts`, `perceptronHints.ts`): a function from the snapshot to the sentence. The chapter module and the view only display what it returns. A hint keyed to a toggle or a beat id, and not to the numbers, will be on screen in a state where it is false. Each chapter has a `*.claims.test.ts` with a hint table: over every setting and every frame of a run, each sentence appears exactly when its condition holds, and the numbers in it are the snapshot's.
- **A run ends for a reason the hint can name.** Give every run a step budget and end states (trained, ran away, stuck, out of steps), have the engine stop stepping when it reaches one, and have the hint say which. A run that only stops on success runs for ever on the settings a beat exists to show failing.
- **Plant the fault.** For each rule a test is meant to pin, break the rule in the source, one at a time, and see the suite fail. A fault that passes means the test reads something other than what the reader sees.
- **The prompt must be on the card.** At 1280 × 720 a deep beat holds about two narrative paragraphs of five lines and a four-line prompt above a three-line hint. Prompts do not render `[[…]]` links: keep those in the narrative.
- **Say what limits the result.** If thirteen parcels hold fewer than ten sample points, the beat says so rather than letting the reader blame the network.
- **One word, one meaning.** When the pictures have a left half and a right half, a correct answer is "correct", on the stage, in the dock and in the hints alike. Read every label again once the beat's subject has its own vocabulary.
- Plain words, short sentences, no em-dashes. Define a term once and link it to the glossary; every `[[…]]` id must exist (`glossary.test.ts` checks).
- `readyForNext` lights NEXT when the reader has done what the beat is for. Never make it depend on something that can fail to arrive: a beat whose data is missing must still let the reader move on.

## Dock controls and the handle

- `renderControls()` returns HTML. Rows are `.toy-row` with a `.toy-label`; readouts are `.toy-score` carrying `data-ch-field="name"`; buttons carry a `data-ch-*` attribute that `handleClick` reads from `button.dataset`. Toggles set `aria-pressed`.
- `publish()` writes readouts through `host.controlsEl.querySelector('[data-ch-field="…"]')`. Call `host.renderControls()` only when the set of controls changes, and `host.syncPlayback()` after changing `host.running`.
- STEP and RUN call `publish()`, not `renderControls()`. A button whose `active` state follows something STEP changes (Chapter 05's LAYER buttons) has to be updated in `publish()` too, or it keeps showing where the reader started.
- Anything a test or a deep link needs goes on `ChapterHandle` as an optional member, wired in `registry.ts`. Handle methods must do nothing while their chapter or beat is not on screen; test that.
- Tooltips on stage objects: the view reports hovers (`pickInspectable`, `onInspectableHover`), the module answers with `host.explainTip.showVirtual({ id, heading, body, clientX, clientY })` and clears with `hideUnpinnedVirtual()`. Refresh a pinned tooltip in `publish()` with `updateVirtualContent`.

## Staying out of the CAD Lab's chunk

The Monograph and the CAD Lab build into separate chunks (`index` and `workstation`); `main.ts` fetches the Lab only when it is opened (`src/deferredMode.ts`). Nothing warns when chapter code pulls the Lab back in, so:

- Never import from `src/workstation.ts`, `src/model/registry.ts`, `src/hud/` or `src/game/` in `src/chapters/`. Small pure helpers such as `src/model/rng` are fine.
- Import scene values by their own module (`../../scene/palette`, `../../scene/textSprite`, `../scene/sceneController`), never through the `../../scene` barrel, which re-exports every Lab view. Type-only imports from the barrel cost nothing.
- After adding a chapter, read the chunk sizes `npm run build` prints. The new chapter must appear as a chunk of its own, and `index` must stay under 500 kB (289 kB when chapters were first loaded on demand; each chapter adds only its beat text).
- `e2e/modeSplit.spec.ts` checks in a browser that the book loads without requesting Lab code or the code of a chapter that is not open.

## Data that is committed

A list may live in the repository when its licence clearly allows it. Chapter 06's words do: the build script names the archive and its hash, `THIRD_PARTY_NOTICES.md` carries the notice the licence asks for, and the data sits in the chapter's own chunk. The site is public, so filter what a list, or a model trained on it, can put on the screen (`isTaboo` in `words.ts`).

## Data that is not committed

Photographs and other bulky or licence-uncertain data stay out of git and out of the bundle.

- Build a compact JSON document with a script in `scripts/` (`photo-set-build.py`), validate it with `parsePhotoSetDocument`, install it with `npm run dataset:import -- <file.json>`: always into the git-ignored `data/datasets/`, and into MongoDB when `MONGODB_URI` is set.
- The app fetches it from `GET /api/datasets/:id` (`loadPhotoSet`). The loader resolves `null` when the set is not installed, and the beat shows a plain "not installed" state with the install command. The book must work without the data.
- The production route is public and read-only: keep it rate-limited per address, cached in the function's memory, and never return a stored record without parsing it into a clean copy first.
- Tests never need the real data: `makeTestPhotoSet` (`src/datasets/photoSetTestKit.ts`) makes small sets with known properties, and browser tests answer the request with `page.route`.
- Record the source, and anything unverified about its licence, in `THIRD_PARTY_NOTICES.md` and in the pull request. Never put credentials in a script, a variable file or a test.

## Engines that are fast in the app and slow in the tests

Vitest reads an imported binding off its module every time it is used. An inner loop that counts to a constant imported from another file (`for (let k = 0; k < IMAGE_PIXELS; k++)`) ran ten times slower under test than in the app, and Chapter 05's measurement tests took 50 seconds until `convNetEngine.ts` took local copies (`const PIXELS = IMAGE_PIXELS`) for its hot loops. Constants declared in the same file do not have this cost. If a measurement test is slow, time training and scoring separately inside a test before changing the engine's arithmetic.

## Verification

1. `npm run typecheck`, `npm test`, `npm run build` (see the CAD skill for what each covers).
2. Browser: `npx playwright test e2e/chapterLayout.spec.ts e2e/<chapter>.spec.ts --trace off`. The layout audit must pass for every beat; add a spec for behaviour a unit test cannot see (RUN halting by itself, tooltips, the stage loading data).
   A check on `getStats()` counts must compare two moments in the same state, because the shapes a beat draws change as its model trains and a beat trains by itself from the moment it opens: halt it, `reset()`, halt again, and assert `step` is 0 before reading the counts (see `statsAtStepZero` in `e2e/chapter01.spec.ts`). The fixtures skill explains why.
3. Open the beat and look at it at 1280 × 720 in each state it can be in (untrained, mid-run, finished, data missing). Check that banners are not clipped and that every label says what the picture shows.
4. For logic a reader's conclusion depends on (scoring rules, readiness, what gets painted red), break it on purpose and confirm a test fails. A test suite that passes with the rule inverted is not testing the rule.
5. In the pull request, report measured effect sizes, what was not verified, and any licence question left open.
