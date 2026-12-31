/**
 * The border between Baarle-Hertog (Belgium) and Baarle-Nassau (the Netherlands): 16 Belgian
 * parcels (H1 to H16) lying inside the Netherlands, with 7 Dutch parcels (N1 to N7) lying inside
 * those. Chapter 04 uses it as a two-class dataset: given a point on the map, which country?
 *
 * Provenance: traced from the map image in the companion repository of "The Welch Labs
 * Illustrated Guide to AI" (github.com/stephencwelch/ai_book, MIT licence, file
 * `data/Baarle-Nassau_-_Baarle-Hertog-en no legend.png`), using the colour thresholds of that
 * repository's `4_deep_learning.ipynb`. The image appears to be the Wikimedia Commons map
 * "Baarle-Nassau - Baarle-Hertog-en" by Tos. See THIRD_PARTY_NOTICES.md.
 *
 * Map units follow the notebook: x runs left to right and y bottom to top, both from -1 to 1.
 */

export type BaarleCountry = 'BE' | 'NL';

export interface BaarleParcel {
  /** Cadastral name on the source map: `H…` Belgian (Baarle-Hertog), `N…` Dutch (Baarle-Nassau). */
  readonly name: string;
  readonly country: BaarleCountry;
  /** Closed outline as `x0, y0, x1, y1, …` in map units; the last point joins the first. */
  readonly ring: Float32Array;
}

/** Side of the square source image, in pixels. Ring data below is in these pixels, y down. */
const SOURCE_SIZE = 960;

const TRACED_RINGS: readonly (readonly [name: string, pixels: readonly number[]])[] = [
  ['H1', [167,330,149,348,145,362,156,367,173,385,186,371,210,388,216,398,222,396,226,398,230,412,227,415,218,416,216,418,225,450,225,454,221,458,221,461,245,488,240,498,240,503,235,507,232,507,227,503,188,549,191,553,214,560,216,562,215,566,199,590,206,596,214,597,219,604,187,636,216,674,218,679,209,687,209,691,203,698,199,696,192,701,182,692,156,718,133,702,106,715,103,718,147,740,157,729,198,752,243,758,245,760,240,791,268,800,292,800,297,805,318,834,348,903,370,889,382,877,390,883,404,900,417,889,467,877,470,880,474,890,485,890,515,925,526,926,555,900,589,890,591,885,587,864,590,861,602,857,595,837,588,834,588,802,597,790,598,775,577,773,551,780,534,780,525,770,525,767,568,709,595,708,602,706,596,670,612,650,604,601,599,600,583,605,585,645,583,647,535,652,532,649,529,628,527,626,496,629,494,627,496,609,499,606,529,606,531,598,529,596,502,595,500,593,501,551,480,551,478,549,485,510,488,507,569,516,570,512,563,472,567,469,577,468,580,471,587,517,593,519,596,518,590,463,580,462,577,459,570,425,565,425,551,434,517,438,514,435,511,419,528,406,524,377,518,372,507,380,490,401,471,439,480,475,478,477,465,478,462,473,444,474,415,498,401,499,400,512,396,516,379,521,375,524,379,546,391,567,392,578,377,593,368,616,364,620,337,584,341,573,328,538,321,532,323,524,327,520,333,520,334,516,312,484,314,481,336,470,354,453,312,427,307,433,299,435,286,445,278,442,266,448,262,444,253,427,253,415,256,412,275,406,282,392,259,376,259,374,281,353,261,321,258,323,235,358,212,374,208,373,184,353,170,332]],
  ['H2', [647,700,606,707,604,709,608,732,621,737,624,740,625,755,659,743,650,705]],
  ['H3', [638,588,636,585,607,588,605,590,605,594,615,595,636,593]],
  ['H4', [667,580,655,580,650,582,651,599,648,602,623,605,626,627,635,647,649,635,644,612,661,596,668,582]],
  ['H5', [605,457,595,461,602,516,604,520,610,520,611,516,606,484,611,476,608,459]],
  ['H6', [308,344,289,351,283,355,308,391,314,396,336,386,313,347]],
  ['H7', [168,440,164,439,156,445,158,460,164,458,169,444]],
  ['H8', [849,135,847,133,813,137,809,139,819,180,821,182,827,181,829,183,832,197,820,206,808,207,772,235,767,232,762,218,752,221,744,229,684,242,679,242,676,239,675,231,672,226,637,226,635,234,632,237,576,238,568,247,561,247,553,253,474,261,473,265,502,331,540,331,542,336,539,343,539,348,542,351,580,343,588,343,590,345,590,364,592,365,600,360,604,363,607,401,609,406,612,406,614,401,608,358,611,355,620,352,628,369,641,367,643,364,636,343,684,319,686,317,686,296,689,293,736,282,739,285,745,306,712,324,723,332,736,333,743,337,775,340,778,307,784,275,789,270,856,237,857,235,845,223,845,220,874,199,869,188,850,170]],
  ['H9', [653,400,633,406,637,418,654,414,656,412,655,403]],
  ['H10', [812,84,798,88,806,128,810,126,807,110,816,105]],
  ['H11', [722,138,718,137,686,142,682,153,689,158,722,153]],
  ['H12', [631,67,632,70,647,70,643,64,634,63]],
  ['H13', [423,239,397,263,416,288,441,273]],
  ['H14', [364,285,354,297,373,316,375,316,383,308,383,306]],
  ['H15', [473,310,451,319,447,319,442,313,438,315,435,320,441,332,436,340,443,347,483,333,484,331]],
  ['H16', [813,416,801,403,782,397,771,396,769,409,767,411,733,412,734,422,727,430,727,448,724,451,693,455,690,459,692,461,724,455,731,451,772,449,775,452,775,460,806,460,807,459,791,428,793,426,808,425]],
  ['N1', [294,517,298,520,298,522,284,538,292,548,293,552,263,581,295,606,291,624,276,638,272,653,270,655,242,654,239,651,237,615,225,597,247,571,240,565,240,563,279,514]],
  ['N2', [447,556,450,560,451,567,439,602,436,605,420,603,417,600,418,567,422,564]],
  ['N3', [413,671,427,672,431,675,429,682,423,691,411,678,411,673]],
  ['N4', [511,659,530,659,533,662,538,703,535,706,513,706,510,703,508,662]],
  ['N5', [428,696,443,698,447,702,448,745,446,747,439,744,440,720,437,718,433,719,434,740,429,743,423,739,425,699]],
  ['N6', [504,794,507,797,507,803,503,821,502,838,498,843,484,845,482,843,482,797,485,794]],
  ['N7', [648,267,655,267,657,269,657,315,654,318,648,318,645,315,644,276,645,270]],
];

function toMapUnits(pixels: readonly number[]): Float32Array {
  const half = SOURCE_SIZE / 2;
  const ring = new Float32Array(pixels.length);
  for (let i = 0; i < pixels.length; i += 2) {
    ring[i] = pixels[i] / half - 1;
    ring[i + 1] = (SOURCE_SIZE - pixels[i + 1]) / half - 1;
  }
  return ring;
}

/** Every parcel on the map: the Belgian ones first, then the Dutch ones nested inside them. */
export const BAARLE_PARCELS: readonly BaarleParcel[] = TRACED_RINGS.map(([name, pixels]) => ({
  name,
  country: name.startsWith('H') ? 'BE' : 'NL',
  ring: toMapUnits(pixels),
}));

function ringContains(ring: Float32Array, x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 2; i < ring.length; j = i, i += 2) {
    const yi = ring[i + 1];
    const yj = ring[j + 1];
    if (yi > y !== yj > y && x < ((ring[j] - ring[i]) * (y - yi)) / (yj - yi) + ring[i]) {
      inside = !inside;
    }
  }
  return inside;
}

/**
 * Index into `BAARLE_PARCELS` of the parcel a point lies in, or -1 for the surrounding Dutch
 * mainland. A point in a Dutch parcel is also inside the Belgian one around it; the Dutch
 * parcel, being the innermost, is the answer.
 */
export function baarleParcelAt(x: number, y: number): number {
  let found = -1;
  for (let i = 0; i < BAARLE_PARCELS.length; i++) {
    if (!ringContains(BAARLE_PARCELS[i].ring, x, y)) continue;
    if (BAARLE_PARCELS[i].country === 'NL') return i;
    found = i;
  }
  return found;
}

export function isBelgianParcel(parcelIndex: number): boolean {
  return parcelIndex >= 0 && BAARLE_PARCELS[parcelIndex].country === 'BE';
}

/** Country at a point of the map. */
export function baarleCountryAt(x: number, y: number): BaarleCountry {
  return isBelgianParcel(baarleParcelAt(x, y)) ? 'BE' : 'NL';
}

/** Test points for one parcel, as `x, y` pairs. */
export interface BaarleParcelProbes {
  /** Points inside the parcel. */
  readonly inside: Float32Array;
  /** Points of the other country in a narrow band just outside the parcel's outline. */
  readonly outside: Float32Array;
}

const PROBES_PER_SIDE = 16;
/** Distances from the outline tried for the outside band, nearest first, in map units. */
const MOAT_DISTANCES = [0.025, 0.015, 0.04];

function insideProbes(index: number): Float32Array {
  const { ring } = BAARLE_PARCELS[index];
  let minX = 1;
  let maxX = -1;
  let minY = 1;
  let maxY = -1;
  for (let i = 0; i < ring.length; i += 2) {
    minX = Math.min(minX, ring[i]);
    maxX = Math.max(maxX, ring[i]);
    minY = Math.min(minY, ring[i + 1]);
    maxY = Math.max(maxY, ring[i + 1]);
  }
  // A fixed low-discrepancy sequence over the bounding box, kept where it lands in the parcel.
  const points: number[] = [];
  for (let n = 1; points.length < PROBES_PER_SIDE * 2 && n < 200000; n++) {
    const x = minX + (maxX - minX) * ((n * 0.7548776662466927) % 1);
    const y = minY + (maxY - minY) * ((n * 0.5698402909980532) % 1);
    if (baarleParcelAt(x, y) === index) points.push(x, y);
  }
  return Float32Array.from(points);
}

function outsideProbes(index: number): Float32Array {
  const { ring, country } = BAARLE_PARCELS[index];
  const count = ring.length / 2;
  let perimeter = 0;
  for (let i = 0; i < count; i++) {
    const j = (i + 1) % count;
    perimeter += Math.hypot(ring[j * 2] - ring[i * 2], ring[j * 2 + 1] - ring[i * 2 + 1]);
  }
  for (const distance of MOAT_DISTANCES) {
    const points: number[] = [];
    // Evenly spaced stations along the outline, each pushed out sideways by `distance`.
    const spacing = perimeter / PROBES_PER_SIDE;
    let nextStation = spacing / 2;
    let walked = 0;
    for (let i = 0; i < count; i++) {
      const j = (i + 1) % count;
      const ax = ring[i * 2];
      const ay = ring[i * 2 + 1];
      const dx = ring[j * 2] - ax;
      const dy = ring[j * 2 + 1] - ay;
      const length = Math.hypot(dx, dy);
      while (length > 0 && nextStation <= walked + length) {
        const t = (nextStation - walked) / length;
        for (const side of [1, -1]) {
          const x = ax + dx * t + ((side * -dy) / length) * distance;
          const y = ay + dy * t + ((side * dx) / length) * distance;
          if (Math.abs(x) < 1 && Math.abs(y) < 1 && baarleCountryAt(x, y) !== country) {
            points.push(x, y);
            break;
          }
        }
        nextStation += spacing;
      }
      walked += length;
    }
    if (points.length >= PROBES_PER_SIDE) return Float32Array.from(points);
  }
  throw new Error(`no outside band found for parcel ${BAARLE_PARCELS[index].name}`);
}

let probeCache: readonly BaarleParcelProbes[] | null = null;

/** Test points for every parcel, indexed like `BAARLE_PARCELS`. Computed once. */
export function baarleParcelProbes(): readonly BaarleParcelProbes[] {
  probeCache ??= BAARLE_PARCELS.map((_, index) => ({
    inside: insideProbes(index),
    outside: outsideProbes(index),
  }));
  return probeCache;
}

/** The map sampled on a square lattice of `resolution` x `resolution` nodes, edge to edge. */
export interface BaarleRaster {
  readonly resolution: number;
  /** Parcel index per node, or -1 for the Dutch mainland. Row 0 is the bottom edge (y = -1). */
  readonly parcel: Int8Array;
  /** 1 where the node is Belgian, 0 where it is Dutch. */
  readonly belgian: Uint8Array;
  /** Number of nodes per parcel, indexed like `BAARLE_PARCELS`. */
  readonly parcelNodes: Int32Array;
  readonly belgianNodes: number;
}

const rasterCache = new Map<number, BaarleRaster>();

/** Map coordinate of lattice line `index` along either axis: -1 at 0, +1 at `resolution - 1`. */
export function baarleLatticeCoord(index: number, resolution: number): number {
  return (index / (resolution - 1)) * 2 - 1;
}

export function rasterizeBaarle(resolution: number): BaarleRaster {
  const cached = rasterCache.get(resolution);
  if (cached) return cached;
  const parcel = new Int8Array(resolution * resolution);
  const belgian = new Uint8Array(resolution * resolution);
  const parcelNodes = new Int32Array(BAARLE_PARCELS.length);
  let belgianNodes = 0;
  for (let row = 0; row < resolution; row++) {
    const y = baarleLatticeCoord(row, resolution);
    for (let col = 0; col < resolution; col++) {
      const index = baarleParcelAt(baarleLatticeCoord(col, resolution), y);
      const node = row * resolution + col;
      parcel[node] = index;
      if (index >= 0) parcelNodes[index]++;
      if (isBelgianParcel(index)) {
        belgian[node] = 1;
        belgianNodes++;
      }
    }
  }
  const raster = { resolution, parcel, belgian, parcelNodes, belgianNodes };
  rasterCache.set(resolution, raster);
  return raster;
}
