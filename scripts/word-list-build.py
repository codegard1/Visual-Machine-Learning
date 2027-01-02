#!/usr/bin/env python3
"""Builds the word list of Chapter 06 from SCOWL's small size.

Usage: python3 -I scripts/word-list-build.py <unpacked scowl folder> <output.ts>

Source: scowl_2020.12.07.orig.tar.gz (2,569,810 bytes, SHA-256
5587667caa20c4891390c2d42dbb4d5c4c3f41bee77af1457ece3ba23fb859cc), from
https://archive.ubuntu.com/ubuntu/pool/main/s/scowl/ . See THIRD_PARTY_NOTICES.md for its terms.

Takes the English and American lists of levels 10, 20 and 35 (SCOWL's "recommended small
size"), keeps plain lower-case words of 3 to 8 letters, and leaves out every word on SCOWL's own
lists of taboo words, or containing one of four letters or more, and a few more named below. Those lists are written out as
hashes only, so that the page can refuse the same words when a model spells one.
"""
import re
import sys
from pathlib import Path

LEVELS = (10, 20, 35)
KINDS = ("english-words", "american-words")
TABOO = ("offensive.1", "offensive.2", "profane.1", "profane.3")

# Slurs and words about sexual violence and self-harm that SCOWL's lists leave out.
ALSO = (
    "chink dyke gook kike lynch negro retard spic tranny "
    "incest molest porn rape rapes raped rapist raping slut whore suicide suicidal"
).split()


def words_in(path: Path) -> list[str]:
    return path.read_text(encoding="latin-1").split()


def fnv1a(word: str) -> int:
    value = 0x811C9DC5
    for char in word:
        value = ((value ^ ord(char)) * 0x01000193) & 0xFFFFFFFF
    return value


def main() -> None:
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    taboo = {w.lower() for name in TABOO for w in words_in(source / "misc" / name)}
    taboo |= set(ALSO)
    taboo = {w for w in taboo if re.fullmatch("[a-z]+", w)}
    # Not matched inside other words: "rape" would take out "grape" and "drape".
    inside = [w for w in taboo if len(w) >= 4 and w not in ("rape", "rapes", "raped", "spic")]
    found = {w for level in LEVELS for kind in KINDS for w in words_in(source / "final" / f"{kind}.{level}")}
    plain = sorted(w for w in found if re.fullmatch("[a-z]{3,8}", w))
    kept = [w for w in plain if w not in taboo and not any(t in w for t in inside)]

    # Each word is stored as how many letters it shares with the one before (0 to 7), then the rest.
    packed, previous = [], ""
    for word in kept:
        shared = 0
        while shared < min(len(word), len(previous), 7) and word[shared] == previous[shared]:
            shared += 1
        packed.append(f"{shared}{word[shared:]}")
        previous = word
    hashes = sorted({fnv1a(w) for w in taboo})
    text = "".join(packed)
    output.write_text(
        "/*\n"
        " * Written by scripts/word-list-build.py; do not edit by hand.\n"
        " *\n"
        " * English words of 3 to 8 letters from SCOWL 2020.12.07, size 35.\n"
        " * Copyright 2000-2018 by Kevin Atkinson. The permission notice that has to travel with\n"
        " * this list is in THIRD_PARTY_NOTICES.md and third_party/scowl/Copyright.\n"
        " */\n\n"
        f"export const WORD_COUNT = {len(kept)};\n\n"
        "/** Every word as the number of letters it shares with the word before it, then the rest. */\n"
        f"export const PACKED_WORDS =\n  '{text}';\n\n"
        "/** FNV-1a hashes of the words the book will not print. */\n"
        "export const TABOO_HASHES: readonly number[] = [\n"
        + "".join("  " + ", ".join(str(h) for h in hashes[i : i + 8]) + ",\n" for i in range(0, len(hashes), 8))
        + "];\n",
        encoding="utf-8",
    )
    print(f"{len(kept)} words kept, {len(plain) - len(kept)} left out, {len(text)} characters")


if __name__ == "__main__":
    main()
