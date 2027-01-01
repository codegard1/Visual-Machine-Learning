#!/usr/bin/env python3
"""Builds the cats-versus-dogs photo set that Chapter 01's last beat trains a perceptron on.

The photos are not kept in this repository. This script turns a local copy of the
"cats_and_dogs_filtered" archive (a 3,000-photo subset of the Kaggle Dogs vs. Cats data,
see THIRD_PARTY_NOTICES.md) into one small JSON document, which `npm run dataset:import`
then installs for local development and, when MONGODB_URI is set, in MongoDB.

    python3 scripts/photo-set-build.py cats_and_dogs_filtered.zip cats-dogs-16.json

Needs Python 3 with Pillow and NumPy. Each photo is cropped to its central square, turned
grey, shrunk to 16 x 16 pixels and stored at 64 grey levels, one character per pixel. The
first 1,000 photos (500 cats, 500 dogs, interleaved) are the ones the network learns from;
the last 200 (100 of each, from the archive's validation folder) are never shown to it.
"""
import io
import json
import sys
import zipfile

import numpy as np
from PIL import Image

SIZE = 16
TRAIN_PER_CLASS = 500
HELD_OUT_PER_CLASS = 100
# One character per pixel: 64 grey levels, darkest first.
ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'


def thumbnails(archive: zipfile.ZipFile, folder: str, wanted: int) -> list[np.ndarray]:
    names = sorted(n for n in archive.namelist() if f'/{folder}/' in n and n.lower().endswith('.jpg'))
    out: list[np.ndarray] = []
    for name in names:
        if len(out) == wanted:
            break
        try:
            image = Image.open(io.BytesIO(archive.read(name))).convert('L')
        except Exception as error:  # a few files in this data set are damaged
            print(f'skipped {name}: {error}', file=sys.stderr)
            continue
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        out.append(np.asarray(image, dtype=np.uint8) >> 2)
    if len(out) != wanted:
        raise SystemExit(f'{folder}: found {len(out)} usable photos, need {wanted}')
    return out


def interleave(cats: list[np.ndarray], dogs: list[np.ndarray]) -> tuple[list[np.ndarray], str]:
    photos: list[np.ndarray] = []
    labels = ''
    for cat, dog in zip(cats, dogs):
        photos += [cat, dog]
        labels += '01'
    return photos, labels


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    archive = zipfile.ZipFile(sys.argv[1])
    train, train_labels = interleave(
        thumbnails(archive, 'train/cats', TRAIN_PER_CLASS), thumbnails(archive, 'train/dogs', TRAIN_PER_CLASS)
    )
    held, held_labels = interleave(
        thumbnails(archive, 'validation/cats', HELD_OUT_PER_CLASS),
        thumbnails(archive, 'validation/dogs', HELD_OUT_PER_CLASS),
    )
    photos = train + held
    document = {
        'id': f'cats-dogs-{SIZE}',
        'kind': 'photo-set',
        'width': SIZE,
        'height': SIZE,
        'count': len(photos),
        'heldOut': len(held),
        'classes': ['CAT', 'DOG'],
        'labels': train_labels + held_labels,
        'pixels': ''.join(ALPHABET[value] for photo in photos for value in photo.flatten()),
        'source': 'cats_and_dogs_filtered, a subset of the Kaggle Dogs vs. Cats data (Asirra; Microsoft Research and Petfinder.com)',
    }
    with open(sys.argv[2], 'w', encoding='utf-8') as out:
        json.dump(document, out, separators=(',', ':'))
    print(f"{document['id']}: {document['count']} photos ({document['heldOut']} held out), {len(document['pixels'])} pixels")


if __name__ == '__main__':
    main()
