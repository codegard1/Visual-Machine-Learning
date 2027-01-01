import { describe, expect, it } from 'vitest';
import {
  decodePhotoSet,
  encodePhotoSet,
  isPhotoSetId,
  loadPhotoSet,
  parsePhotoSetDocument,
  PHOTO_GREY_ALPHABET,
  PHOTO_GREY_LEVELS,
  PhotoSetFormatError,
  type PhotoSetDocument,
  type PhotoSetFetch,
} from './photoSet';
import { makeTestPhotoSet } from './photoSetTestKit';

function tinyDocument(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    id: 'tiny',
    kind: 'photo-set',
    width: 2,
    height: 1,
    count: 3,
    heldOut: 1,
    classes: ['CAT', 'DOG'],
    labels: '010',
    pixels: 'A/Baz9',
    source: 'made up',
    ...overrides,
  };
}

function respond(status: number, body: unknown, contentType = 'application/json; charset=utf-8'): PhotoSetFetch {
  return async () => ({
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (name) => (name.toLowerCase() === 'content-type' ? contentType : null) },
    json: async () => body,
  });
}

describe('photo-set format', () => {
  it('uses 64 distinct grey levels, one character each', () => {
    expect(PHOTO_GREY_LEVELS).toBe(64);
    expect(new Set(PHOTO_GREY_ALPHABET).size).toBe(64);
  });

  it('decodes labels and grey levels, and keeps the held-out photos at the end', () => {
    const set = decodePhotoSet(parsePhotoSetDocument(tinyDocument()));

    expect([...set.labels]).toEqual([0, 1, 0]);
    // A is level 0, / is level 63, B is 1, a is 26, z is 51, 9 is 61.
    expect([...set.pixels]).toEqual([0, 63, 1, 26, 51, 61]);
    expect(set.count).toBe(3);
    expect(set.heldOut).toBe(1);
    expect(set.trainCount).toBe(2);
    expect(set.classes).toEqual(['CAT', 'DOG']);
  });

  it('survives a round trip through its text form', () => {
    const set = makeTestPhotoSet({ kind: 'noise', count: 30, heldOut: 6 });
    const back = decodePhotoSet(JSON.parse(JSON.stringify(encodePhotoSet(set))) as PhotoSetDocument);

    expect([...back.pixels]).toEqual([...set.pixels]);
    expect([...back.labels]).toEqual([...set.labels]);
    expect(back.trainCount).toBe(24);
    expect(back.width).toBe(4);
  });

  it('returns a clean copy with only the known fields', () => {
    const doc = parsePhotoSetDocument(tinyDocument({ _id: 'tiny', updatedAt: 'x', extra: { $where: '1' } }));

    expect(Object.keys(doc).sort()).toEqual(
      ['classes', 'count', 'height', 'heldOut', 'id', 'kind', 'labels', 'pixels', 'source', 'width'],
    );
  });

  it('treats a missing heldOut as none held out', () => {
    const { heldOut: _dropped, ...rest } = tinyDocument();
    expect(parsePhotoSetDocument(rest).heldOut).toBe(0);
  });

  it.each([
    ['not an object', [1, 2]],
    ['null', null],
    ['an id with a path in it', tinyDocument({ id: '../etc' })],
    ['an upper-case id', tinyDocument({ id: 'Tiny' })],
    ['another kind', tinyDocument({ kind: 'sound-set' })],
    ['a fractional width', tinyDocument({ width: 1.5 })],
    ['a zero height', tinyDocument({ height: 0 })],
    ['an oversized side', tinyDocument({ width: 4096 })],
    ['three classes', tinyDocument({ classes: ['A', 'B', 'C'] })],
    ['a class that is not text', tinyDocument({ classes: ['A', 7] })],
    ['too few labels', tinyDocument({ labels: '01' })],
    ['a label that is not 0 or 1', tinyDocument({ labels: '012' })],
    ['too few pixels', tinyDocument({ pixels: 'A/Baz' })],
    ['a pixel outside the alphabet', tinyDocument({ pixels: 'A/Baz!' })],
    ['every photo held out', tinyDocument({ heldOut: 2 })],
    ['a negative held-out count', tinyDocument({ heldOut: -1 })],
    ['no source', tinyDocument({ source: '' })],
  ])('rejects %s', (_name, value) => {
    expect(() => parsePhotoSetDocument(value)).toThrow(PhotoSetFormatError);
  });

  it('accepts only lower-case ids that are safe in a path', () => {
    expect(isPhotoSetId('cats-dogs-16')).toBe(true);
    expect(isPhotoSetId('a')).toBe(true);
    for (const bad of ['', '-leading', 'Upper', 'a/b', 'a.b', '..', 'a b', 'a'.repeat(65), 7, null]) {
      expect(isPhotoSetId(bad)).toBe(false);
    }
  });
});

describe('loadPhotoSet', () => {
  it('asks the storage API for the set by id and decodes the answer', async () => {
    const asked: string[] = [];
    const answer = respond(200, { dataset: tinyDocument() });
    const set = await loadPhotoSet('tiny', {
      fetch: (url) => {
        asked.push(url);
        return answer(url);
      },
    });

    expect(asked).toEqual(['/api/datasets/tiny']);
    expect(set?.trainCount).toBe(2);
    expect([...set!.labels]).toEqual([0, 1, 0]);
  });

  it('honours another API base without doubling the slash', async () => {
    const asked: string[] = [];
    const answer = respond(200, { dataset: tinyDocument() });
    await loadPhotoSet('tiny', {
      baseUrl: 'https://example.test/api/',
      fetch: (url) => {
        asked.push(url);
        return answer(url);
      },
    });

    expect(asked).toEqual(['https://example.test/api/datasets/tiny']);
  });

  it('resolves null when the set is not installed', async () => {
    expect(await loadPhotoSet('tiny', { fetch: respond(404, { error: 'not installed' }) })).toBeNull();
  });

  it('resolves null on a host with no API, which answers with its own page', async () => {
    expect(await loadPhotoSet('tiny', { fetch: respond(200, null, 'text/html') })).toBeNull();
  });

  it('rejects when the API fails', async () => {
    await expect(loadPhotoSet('tiny', { fetch: respond(500, { error: 'boom' }) })).rejects.toThrow('HTTP 500');
    await expect(loadPhotoSet('tiny', { fetch: respond(429, { error: 'slow down' }) })).rejects.toThrow('HTTP 429');
  });

  it('rejects an answer that is not a valid photo set, or is another set', async () => {
    await expect(loadPhotoSet('tiny', { fetch: respond(200, { dataset: { id: 'tiny' } }) })).rejects.toThrow(
      PhotoSetFormatError,
    );
    await expect(loadPhotoSet('tiny', { fetch: respond(200, {}) })).rejects.toThrow(PhotoSetFormatError);
    await expect(
      loadPhotoSet('tiny', { fetch: respond(200, { dataset: tinyDocument({ id: 'other' }) }) }),
    ).rejects.toThrow('asked for "tiny" but received "other"');
  });

  it('refuses an id that is not safe in a path before asking anything', async () => {
    let asked = false;
    const fetchSpy: PhotoSetFetch = async () => {
      asked = true;
      throw new Error('unreachable');
    };
    await expect(loadPhotoSet('../secrets', { fetch: fetchSpy })).rejects.toThrow(PhotoSetFormatError);
    expect(asked).toBe(false);
  });
});
