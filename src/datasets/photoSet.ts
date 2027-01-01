/**
 * A small labelled set of grey photographs, as the Monograph's cats-versus-dogs beat uses it.
 *
 * The photos are data, not code: they are served by the storage API (`GET /api/datasets/:id`,
 * from MongoDB in production and from `data/datasets/` in development) instead of being built
 * into the app. This module is browser-safe and holds the wire format, its validation and the
 * loader.
 */

/** One character per pixel: 64 grey levels, darkest first (the base64 alphabet). */
export const PHOTO_GREY_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
export const PHOTO_GREY_LEVELS = PHOTO_GREY_ALPHABET.length;
/** The photo set of Chapter 01's last beat. */
export const CATS_DOGS_PHOTO_SET_ID = 'cats-dogs-16';

const MAX_SIDE = 64;
const MAX_COUNT = 5000;
const MAX_TEXT = 200;
const DATASET_ID_RE = /^[a-z0-9][a-z0-9-]{0,63}$/;

/** The JSON form: what the API serves and what `npm run dataset:import` installs. */
export interface PhotoSetDocument {
  readonly id: string;
  readonly kind: 'photo-set';
  readonly width: number;
  readonly height: number;
  /** Photos in the set, the held-out ones included. */
  readonly count: number;
  /** The last `heldOut` photos are never used for training. */
  readonly heldOut: number;
  /** Names of label 0 and label 1. */
  readonly classes: readonly [string, string];
  /** `count` characters, each `0` or `1`. */
  readonly labels: string;
  /** `count * width * height` characters of `PHOTO_GREY_ALPHABET`, photo after photo, row by row. */
  readonly pixels: string;
  /** Where the photos come from. */
  readonly source: string;
}

/** The decoded form the engine and the view work on. */
export interface PhotoSet {
  readonly id: string;
  readonly width: number;
  readonly height: number;
  readonly count: number;
  readonly heldOut: number;
  /** Photos used for training: the first `count - heldOut`. */
  readonly trainCount: number;
  readonly classes: readonly [string, string];
  /** 0 or 1 per photo. */
  readonly labels: Uint8Array;
  /** Grey level 0 to 63 per pixel. */
  readonly pixels: Uint8Array;
  readonly source: string;
}

export class PhotoSetFormatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'PhotoSetFormatError';
  }
}

export function isPhotoSetId(value: unknown): value is string {
  return typeof value === 'string' && DATASET_ID_RE.test(value);
}

function wholeNumber(value: unknown, field: string, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < min || value > max) {
    throw new PhotoSetFormatError(`${field} must be a whole number from ${min} to ${max}`);
  }
  return value;
}

function shortText(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > MAX_TEXT) {
    throw new PhotoSetFormatError(`${field} must be 1 to ${MAX_TEXT} characters of text`);
  }
  return value;
}

/**
 * Checks an untrusted value against the photo-set format and returns a clean copy holding only
 * the known fields. Throws `PhotoSetFormatError` on anything else.
 */
export function parsePhotoSetDocument(value: unknown): PhotoSetDocument {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new PhotoSetFormatError('a photo set must be a JSON object');
  }
  const raw = value as Record<string, unknown>;
  if (!isPhotoSetId(raw.id)) {
    throw new PhotoSetFormatError('id must be lower-case letters, digits and hyphens');
  }
  if (raw.kind !== 'photo-set') throw new PhotoSetFormatError('kind must be "photo-set"');
  const width = wholeNumber(raw.width, 'width', 1, MAX_SIDE);
  const height = wholeNumber(raw.height, 'height', 1, MAX_SIDE);
  const count = wholeNumber(raw.count, 'count', 2, MAX_COUNT);
  const heldOut = wholeNumber(raw.heldOut ?? 0, 'heldOut', 0, count - 2);
  if (!Array.isArray(raw.classes) || raw.classes.length !== 2) {
    throw new PhotoSetFormatError('classes must name exactly two classes');
  }
  const classes = [shortText(raw.classes[0], 'classes[0]'), shortText(raw.classes[1], 'classes[1]')] as const;
  if (typeof raw.labels !== 'string' || raw.labels.length !== count || !/^[01]+$/.test(raw.labels)) {
    throw new PhotoSetFormatError(`labels must be ${count} characters, each 0 or 1`);
  }
  const pixelCount = count * width * height;
  if (typeof raw.pixels !== 'string' || raw.pixels.length !== pixelCount || !/^[A-Za-z0-9+/]+$/.test(raw.pixels)) {
    throw new PhotoSetFormatError(`pixels must be ${pixelCount} characters of the 64-level grey alphabet`);
  }
  return {
    id: raw.id,
    kind: 'photo-set',
    width,
    height,
    count,
    heldOut,
    classes,
    labels: raw.labels,
    pixels: raw.pixels,
    source: shortText(raw.source, 'source'),
  };
}

export function decodePhotoSet(doc: PhotoSetDocument): PhotoSet {
  const labels = new Uint8Array(doc.count);
  for (let i = 0; i < doc.count; i++) labels[i] = doc.labels.charCodeAt(i) === 49 ? 1 : 0;
  const level = new Uint8Array(128);
  for (let i = 0; i < PHOTO_GREY_LEVELS; i++) level[PHOTO_GREY_ALPHABET.charCodeAt(i)] = i;
  const pixels = new Uint8Array(doc.pixels.length);
  for (let i = 0; i < pixels.length; i++) pixels[i] = level[doc.pixels.charCodeAt(i)];
  return {
    id: doc.id,
    width: doc.width,
    height: doc.height,
    count: doc.count,
    heldOut: doc.heldOut,
    trainCount: doc.count - doc.heldOut,
    classes: doc.classes,
    labels,
    pixels,
    source: doc.source,
  };
}

export function encodePhotoSet(set: Omit<PhotoSet, 'trainCount'>): PhotoSetDocument {
  let labels = '';
  for (let i = 0; i < set.count; i++) labels += set.labels[i] === 1 ? '1' : '0';
  const chars = new Array<string>(set.pixels.length);
  for (let i = 0; i < set.pixels.length; i++) chars[i] = PHOTO_GREY_ALPHABET[set.pixels[i] & 63];
  return parsePhotoSetDocument({
    id: set.id,
    kind: 'photo-set',
    width: set.width,
    height: set.height,
    count: set.count,
    heldOut: set.heldOut,
    classes: set.classes,
    labels,
    pixels: chars.join(''),
    source: set.source,
  });
}

/** The part of `fetch` the loader needs, so tests can stand in for the network. */
export type PhotoSetFetch = (url: string) => Promise<{
  readonly ok: boolean;
  readonly status: number;
  readonly headers: { get(name: string): string | null };
  json(): Promise<unknown>;
}>;

export interface LoadPhotoSetOptions {
  /** Base of the storage API; `/api` unless told otherwise. */
  readonly baseUrl?: string;
  readonly fetch?: PhotoSetFetch;
}

/**
 * Fetches a photo set from the storage API. Resolves `null` when the set is not installed
 * (a 404, or a host with no API at all, which answers with a page instead of JSON) and
 * rejects when the API answers with something that is not a valid photo set.
 */
export async function loadPhotoSet(id: string, options: LoadPhotoSetOptions = {}): Promise<PhotoSet | null> {
  if (!isPhotoSetId(id)) throw new PhotoSetFormatError('id must be lower-case letters, digits and hyphens');
  const fetchImpl = options.fetch ?? ((url: string) => fetch(url));
  const base = (options.baseUrl ?? '/api').replace(/\/+$/, '');
  const response = await fetchImpl(`${base}/datasets/${id}`);
  const isJson = (response.headers.get('content-type') ?? '').toLowerCase().includes('application/json');
  if (response.status === 404 || (response.ok && !isJson)) return null;
  if (!response.ok) throw new Error(`The photo set could not be loaded (HTTP ${response.status})`);
  const body = (await response.json()) as { dataset?: unknown } | null;
  const doc = parsePhotoSetDocument(body?.dataset);
  if (doc.id !== id) throw new PhotoSetFormatError(`asked for "${id}" but received "${doc.id}"`);
  return decodePhotoSet(doc);
}
