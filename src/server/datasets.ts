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

/**
 * Says in one line why the MongoDB step of an import failed and what to check, for a person at a
 * terminal. Credentials never appear in it: anything shaped like the sign-in part of a connection
 * string is struck out of the driver's own message before it is quoted.
 */
export function describeAtlasFailure(error: unknown): string {
  const record = typeof error === 'object' && error !== null ? (error as Record<string, unknown>) : {};
  const name = typeof record.name === 'string' ? record.name : 'Error';
  const code = typeof record.code === 'number' ? record.code : null;
  const raw = typeof record.message === 'string' ? record.message : String(error);
  const message = raw.replace(/(mongodb(?:\+srv)?:\/\/)[^@\s/]*@/gi, '$1<credentials>@');

  // Atlas answers code 8000 both for a rejected sign-in and for a user without the right role, so
  // the two are told apart by their words. 13 and 18 are the server's own Unauthorized and
  // AuthenticationFailed.
  if (/requires authentication/i.test(message)) {
    return (
      'The MongoDB server wants a sign-in and MONGODB_URI carries none it accepts. Put a database ' +
      `user name and password in it (${message}).`
    );
  }
  if (code === 13 || /not authorized|not allowed to do action/i.test(message)) {
    return (
      'The database user in MONGODB_URI signed in but may not write to this database. Give it the ' +
      `readWrite role on the database named by MONGODB_DB_NAME (${message}).`
    );
  }
  if (code === 18 || /bad auth|authentication failed/i.test(message)) {
    return (
      'MongoDB rejected the user name or password in MONGODB_URI. Use a database user from ' +
      'Atlas > Database Access (not the Atlas account sign-in), replace the <db_password> ' +
      'placeholder if the string was copied from Atlas, and percent-encode any of @ : / ? # % ' +
      'in the password.'
    );
  }
  if (name === 'MongoParseError' || /invalid scheme|unescaped characters|connection string/i.test(message)) {
    return `MONGODB_URI is not a valid connection string (${message}).`;
  }
  if (
    name === 'MongoServerSelectionError' ||
    name === 'MongoNetworkError' ||
    /ENOTFOUND|ETIMEDOUT|ECONNREFUSED|ECONNRESET|querySrv|timed out/i.test(message)
  ) {
    return (
      'Could not reach the MongoDB cluster named in MONGODB_URI. Check the host name, that this ' +
      "machine's address is allowed under Atlas > Network Access, and that the cluster is not paused " +
      `(${message}).`
    );
  }
  return `The MongoDB step failed: ${name}: ${message}`;
}
