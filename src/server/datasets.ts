import fs from 'node:fs';
import path from 'node:path';
import type { Db } from 'mongodb';
import { isPhotoSetId, parsePhotoSetDocument, type PhotoSetDocument } from '../datasets/photoSet.ts';

/** MongoDB collection holding one document per data set, keyed by the data set's id. */
export const DATASET_COLLECTION = 'datasets';
/** Where data sets are kept for local development. The folder is git-ignored. */
export const DEFAULT_DATASET_DIR = 'data/datasets';
/** A data set changes only when it is imported again, so browsers may keep it for a day. */
export const DATASET_CACHE_CONTROL = 'public, max-age=86400';

interface DatasetRecord extends PhotoSetDocument {
  readonly _id: string;
  readonly updatedAt: string;
}

function localPath(dir: string, id: string): string {
  if (!isPhotoSetId(id)) throw new Error(`"${id}" is not a valid data set id`);
  return path.join(dir, `${id}.json`);
}

/** Reads a data set from the local folder; `null` when it has not been imported. */
export function readLocalDataset(dir: string, id: string): PhotoSetDocument | null {
  const file = localPath(dir, id);
  if (!fs.existsSync(file)) return null;
  return parsePhotoSetDocument(JSON.parse(fs.readFileSync(file, 'utf8')));
}

/** Writes a data set into the local folder and returns the file's path. */
export function writeLocalDataset(dir: string, doc: PhotoSetDocument): string {
  const file = localPath(dir, doc.id);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(file, JSON.stringify(doc));
  return file;
}

/** Reads a data set from MongoDB; `null` when it has not been imported. */
export async function readAtlasDataset(db: Db, id: string): Promise<PhotoSetDocument | null> {
  if (!isPhotoSetId(id)) return null;
  const record = await db.collection<DatasetRecord>(DATASET_COLLECTION).findOne({ _id: id });
  return record ? parsePhotoSetDocument(record) : null;
}

/** Stores a data set in MongoDB, replacing any earlier copy with the same id. */
export async function upsertAtlasDataset(db: Db, doc: PhotoSetDocument): Promise<void> {
  await db
    .collection<DatasetRecord>(DATASET_COLLECTION)
    .replaceOne({ _id: doc.id }, { ...doc, updatedAt: new Date().toISOString() }, { upsert: true });
}
