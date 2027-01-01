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

Chapter 01 tells the reader that no flat cut sorts the 1,000 training photos. The script checks
that before it writes the set: it looks for a weighted average of the cats that is, pixel for
pixel, the same picture as a weighted average of the dogs. A flat cut would have to put that one
picture on both sides, so finding it settles the question. The script stops if there is none.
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


def shared_blend(cats: np.ndarray, dogs: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Weights for a blend of the cats and a blend of the dogs that are the same picture, or None.

    Each set of weights is non-negative and sums to 1. They are found by non-negative least squares
    (Lawson and Hanson's active-set method) on: blend of cats - blend of dogs = 0, both sums = 1.
    """
    system = np.vstack(
        [
            np.hstack([cats.T, -dogs.T]),
            np.hstack([np.ones(len(cats)), np.zeros(len(dogs))]),
            np.hstack([np.zeros(len(cats)), np.ones(len(dogs))]),
        ]
    )
    target = np.concatenate([np.zeros(cats.shape[1]), [1.0, 1.0]])
    count = system.shape[1]
    active = np.zeros(count, dtype=bool)
    weights = np.zeros(count)
    for _ in range(3 * count):
        pull = system.T @ (target - system @ weights)
        pull[active] = -np.inf
        if np.linalg.norm(system @ weights - target) < 1e-10 or pull.max() <= 1e-11:
            break
        active[int(np.argmax(pull))] = True
        while True:
            trial = np.zeros(count)
            trial[active] = np.linalg.lstsq(system[:, active], target, rcond=None)[0]
            if trial[active].min() > 0:
                break
            shrinking = active & (trial <= 0)
            step = np.min(weights[shrinking] / (weights[shrinking] - trial[shrinking]))
            weights = weights + step * (trial - weights)
            active &= weights > 1e-13
            weights[~active] = 0
        weights = trial
    cat_weights, dog_weights = weights[: len(cats)], weights[len(cats) :]
    # The search is not trusted: the answer is checked directly.
    same_picture = np.abs(cats.T @ cat_weights - dogs.T @ dog_weights).max() < 1e-9
    proper = weights.min() >= 0 and abs(cat_weights.sum() - 1) < 1e-9 and abs(dog_weights.sum() - 1) < 1e-9
    return (cat_weights, dog_weights) if same_picture and proper else None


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
    pixels = np.array([photo.flatten() for photo in train], dtype=np.float64) / (len(ALPHABET) - 1)
    is_dog = np.array([label == '1' for label in train_labels])
    blend = shared_blend(pixels[~is_dog], pixels[is_dog])
    if blend is None:
        raise SystemExit(
            'No blend of the cats matches a blend of the dogs, so a flat cut may sort these photos. '
            'Chapter 01 says none does: do not install this set without changing that text.'
        )
    print(
        f'no flat cut sorts the training photos: a blend of {int((blend[0] > 0).sum())} cats is the same '
        f'picture as a blend of {int((blend[1] > 0).sum())} dogs'
    )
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
