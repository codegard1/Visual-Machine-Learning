import fs from 'node:fs';
import { parsePhotoSetDocument } from '../src/datasets/photoSet.ts';
import {
  DEFAULT_DATASET_DIR,
  describeAtlasFailure,
  upsertAtlasDataset,
  writeLocalDataset,
} from '../src/server/datasets.ts';
import { getAtlasDb } from '../src/storage/mongoRepository.ts';
import { getStringFlag, hasBooleanFlag, parseCliArgs } from './cliUtils';

/**
 * Installs a data set built by `scripts/photo-set-build.py`. It is always copied into the local
 * folder that `npm run dev` serves from, and also stored in MongoDB when `MONGODB_URI` is set
 * (the production API reads it from there). Data sets are never committed to the repository.
 *
 * The local copy is written first, so a MongoDB failure (a rejected password, an address that is
 * not allowed) leaves the development server working. The script then says what went wrong in one
 * line and exits with status 1.
 */
const args = parseCliArgs(process.argv.slice(2));
const inPath = getStringFlag(args, 'in') ?? args.positional[0];
const dir = getStringFlag(args, 'dir') ?? DEFAULT_DATASET_DIR;
const localOnly = hasBooleanFlag(args, 'local-only');

if (!inPath) {
  console.error('Usage: npm run dataset:import -- <file.json> [--dir <folder>] [--local-only]');
  process.exit(1);
}

const doc = parsePhotoSetDocument(JSON.parse(fs.readFileSync(inPath, 'utf8')));
const localFile = writeLocalDataset(dir, doc);
let atlas = 'skipped: MONGODB_URI is not set';
let atlasFailure: string | null = null;
if (localOnly) {
  atlas = 'skipped: --local-only';
} else if (process.env.MONGODB_URI?.trim()) {
  try {
    await upsertAtlasDataset(await getAtlasDb(), doc);
    atlas = 'stored';
  } catch (error) {
    atlas = 'failed';
    atlasFailure = describeAtlasFailure(error);
  }
}
console.log(
  JSON.stringify(
    {
      status: atlasFailure ? 'imported locally; not stored in MongoDB' : 'imported',
      id: doc.id,
      photos: doc.count,
      heldOut: doc.heldOut,
      localFile,
      atlas,
    },
    null,
    2,
  ),
);
if (atlasFailure) console.error(`\n${atlasFailure}`);
// The cached MongoDB client would otherwise keep the process alive.
process.exit(atlasFailure ? 1 : 0);
