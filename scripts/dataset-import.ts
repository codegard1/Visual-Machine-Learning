import fs from 'node:fs';
import { parsePhotoSetDocument } from '../src/datasets/photoSet.ts';
import { DEFAULT_DATASET_DIR, upsertAtlasDataset, writeLocalDataset } from '../src/server/datasets.ts';
import { getAtlasDb } from '../src/storage/mongoRepository.ts';
import { getStringFlag, hasBooleanFlag, parseCliArgs } from './cliUtils';

/**
 * Installs a data set built by `scripts/photo-set-build.py`. It is always copied into the local
 * folder that `npm run dev` serves from, and also stored in MongoDB when `MONGODB_URI` is set
 * (the production API reads it from there). Data sets are never committed to the repository.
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
if (localOnly) {
  atlas = 'skipped: --local-only';
} else if (process.env.MONGODB_URI?.trim()) {
  await upsertAtlasDataset(await getAtlasDb(), doc);
  atlas = 'stored';
}
console.log(
  JSON.stringify({ status: 'imported', id: doc.id, photos: doc.count, heldOut: doc.heldOut, localFile, atlas }, null, 2),
);
// The cached MongoDB client would otherwise keep the process alive.
process.exit(0);
