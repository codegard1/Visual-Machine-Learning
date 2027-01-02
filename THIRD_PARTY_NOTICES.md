# Third-party notices

## The Baarle border data (Chapter 04)

`src/chapters/ch04DeepLearning/baarleMap.ts` holds 23 polygon outlines of the border between
Baarle-Hertog (Belgium) and Baarle-Nassau (the Netherlands). They were traced for this project
from one image in the companion repository of *The Welch Labs Illustrated Guide to AI*:

- Repository: <https://github.com/stephencwelch/ai_book> (commit `8909e65`)
- File: `data/Baarle-Nassau_-_Baarle-Hertog-en no legend.png`
- The colour thresholds that separate the two countries, the choice of map units, and the
  network that Chapter 04 trains (`BorderNetEngine`, after that repository's `BaarleNet`) follow
  its notebook `4_deep_learning.ipynb`. No code was copied: the network is reimplemented in
  TypeScript and the image itself is not included here, only outlines traced from it.

That repository is published under the MIT licence:

> MIT License
>
> Copyright (c) 2025 Stephen
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

### Open question: the map image's own licence

The image in that repository appears to be the Wikimedia Commons map
"Baarle-Nassau - Baarle-Hertog-en" by the user Tos, with the legend removed. Maps of that kind
on Wikimedia Commons are usually published under a Creative Commons Attribution-ShareAlike
licence, which asks for attribution and for derived works to be shared alike.

This has not been verified. The ai_book repository does not state where the image came from, and
the Commons page was not checked when the outlines were traced. Before this project is published
or distributed, someone should confirm the image's source and licence and, if it is CC BY-SA,
add the attribution it requires here and decide whether the traced outlines count as a derived
work. The outlines can also be replaced with ones traced from a source whose licence is known.

## The cats-and-dogs photo set (Chapter 01, REAL PHOTOS)

Chapter 01's last beat trains on 1,200 photographs of cats and dogs, each reduced to a
16 × 16 grey thumbnail. **The photographs are not in this repository and not in the app
bundle.** `scripts/photo-set-build.py` builds the thumbnails from an archive the person running
it supplies, and `npm run dataset:import` installs the result in a git-ignored local folder and,
for the deployed site, in the site's own MongoDB database. The app fetches it from there.

- Archive used: `cats_and_dogs_filtered.zip` (68,606,236 bytes, SHA-256
  `91af24e0be191e9380dafc8710d0933fa826ec8e51f26f85c1fddba4e8018e3f`), a 3,000-photo subset that
  Google distributes with its TensorFlow course material.
- That subset is drawn from the Kaggle "Dogs vs. Cats" competition data
  (<https://www.kaggle.com/competitions/dogs-vs-cats>), which came from the Asirra project of
  Microsoft Research with photographs supplied by Petfinder.com.
- The idea of showing a perceptron failing on cats and dogs follows section 1.5 of the notebook
  `1_perceptron_cats_vs_dogs.ipynb` in <https://github.com/stephencwelch/ai_book> (MIT, see
  above), which uses a different photo set. No code or data was copied from it.

### Open question: the photographs' licence

The terms under which these photographs may be redistributed have not been verified. The Kaggle
competition data is offered under that competition's rules, and the original Asirra photographs
were provided for research use; neither was checked here, and the Kaggle pages could not be
reached when this was written. That is one reason the photographs are kept out of the
repository. Serving the thumbnails from a public website is still a form of distribution, so
before the deployed site carries them someone should read the competition rules and decide
whether 16 × 16 grey thumbnails may be served, or swap in a photo set whose licence is known
(the build script takes any archive laid out as `train/cats`, `train/dogs`, `validation/cats`
and `validation/dogs`).

## The word list (Chapter 06)

`src/chapters/ch06LanguageModels/wordData.ts` holds 24,309 English words of three to eight
letters, taken from SCOWL (Spell Checker Oriented Word Lists) 2020.12.07 by Kevin Atkinson,
<http://wordlist.aspell.net/>.

- Archive used: `scowl_2020.12.07.orig.tar.gz` (2,569,810 bytes, SHA-256
  `5587667caa20c4891390c2d42dbb4d5c4c3f41bee77af1457ece3ba23fb859cc`), from
  <https://archive.ubuntu.com/ubuntu/pool/main/s/scowl/>.
- Parts used: the English and American word lists of levels 10, 20 and 35, which SCOWL calls its
  small size. `scripts/word-list-build.py` picks the words, leaves out slurs and swear words
  (SCOWL's own lists of them and a few more) and packs the rest. Those lists are stored here only
  as hashes.
- Changes: words outside the lengths above, and words with capitals, accents or apostrophes, are
  left out.

SCOWL's copyright file is included unchanged as `third_party/scowl/Copyright`. It asks that the
following notice travel with every copy:

> Copyright 2000-2018 by Kevin Atkinson
>
> Permission to use, copy, modify, distribute and sell these word
> lists, the associated scripts, the output created from the scripts,
> and its documentation for any purpose is hereby granted without fee,
> provided that the above copyright notice appears in all copies and
> that both that copyright notice and this permission notice appear in
> supporting documentation. Kevin Atkinson makes no representations
> about the suitability of this array for any purpose. It is provided
> "as is" without express or implied warranty.

According to that file, the sources of these levels are in the public domain (Moby Words II, Brian
Kelk's UK English wordlist, 12Dicts) or under permissive terms it quotes (WordNet, for
inflections; VarCon, for American spellings). Nothing here comes from the larger levels, which
draw on further sources.

## The style of Chapter 06's stage

The drawing style of Chapter 06, line-drawn hands that read letters on a board of dots, is after
the animations of the.poet.engineer. No code or artwork was copied; the machine, its parts and
what they show were made for this project.
