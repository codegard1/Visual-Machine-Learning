export type TokenClusterKind = 'vowels' | 'consonants' | 'delim';

export interface ClusterEllipsoid3D {
  readonly kind: TokenClusterKind;
  readonly label: 'VOWELS' | 'CONSONANTS' | 'DELIM';
  readonly count: number;
  readonly center: readonly [number, number, number];
  readonly radii: readonly [number, number, number];
  readonly axes: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ];
}

export interface TokenNeighbor {
  readonly index: number;
  readonly distance: number;
}

export interface ManifoldProjection {
  readonly vocabSize: number;
  readonly positions: Float32Array;
  readonly beforePositions: Float32Array;
  readonly velocities3D: Float32Array;
  readonly velocitySpeeds: Float32Array;
  readonly maxVelocitySpeed: number;
  readonly maxVelocity3D: number;
  readonly varianceRatio: readonly [number, number, number];
  readonly clusters: readonly ClusterEllipsoid3D[];
  readonly neighbors: readonly (readonly TokenNeighbor[])[];
  readonly clusterOfToken: readonly TokenClusterKind[];
}

const CLUSTER_LABELS: Record<TokenClusterKind, 'VOWELS' | 'CONSONANTS' | 'DELIM'> = {
  vowels: 'VOWELS',
  consonants: 'CONSONANTS',
  delim: 'DELIM',
};

const CLUSTER_ORDER: readonly TokenClusterKind[] = ['vowels', 'consonants', 'delim'];

export function classifyToken(token: string): TokenClusterKind {
  if (/^[aeiouAEIOU]$/.test(token)) return 'vowels';
  if (/^[a-zA-Z]$/.test(token)) return 'consonants';
  return 'delim';
}

export function computeNearestNeighbors6D(
  table: Float32Array,
  vocabSize: number,
  embedDim: number,
  row: number,
  k = 3,
): TokenNeighbor[] {
  if (
    vocabSize <= 1 ||
    embedDim <= 0 ||
    row < 0 ||
    row >= vocabSize ||
    table.length < vocabSize * embedDim
  ) {
    return [];
  }
  const baseOffset = row * embedDim;
  const dists: TokenNeighbor[] = [];
  for (let r = 0; r < vocabSize; r++) {
    if (r === row) continue;
    const offset = r * embedDim;
    let sumSq = 0;
    for (let d = 0; d < embedDim; d++) {
      const diff = table[baseOffset + d] - table[offset + d];
      sumSq += diff * diff;
    }
    dists.push({ index: r, distance: Math.sqrt(sumSq) });
  }
  dists.sort((a, b) => a.distance - b.distance || a.index - b.index);
  return dists.slice(0, Math.max(0, k));
}

/**
 * Deterministic 6D -> 3D PCA projector with temporal axis/sign continuity,
 * backprop 3D velocity extraction, semantic cluster ellipsoids, and 6D KNN.
 */
export class EmbeddingManifoldProjector {
  private prevBasis: Float32Array | null = null;
  private smoothScale: number | null = null;

  reset(): void {
    this.prevBasis = null;
    this.smoothScale = null;
  }

  project(
    table: Float32Array,
    vocab: readonly string[],
    embedDim: number,
    tableBefore?: Float32Array,
  ): ManifoldProjection {
    const V = Math.min(vocab.length, embedDim > 0 ? Math.floor(table.length / embedDim) : 0);
    const E = Math.max(0, embedDim);

    const positions = new Float32Array(V * 3);
    const beforePositions = new Float32Array(V * 3);
    const velocities3D = new Float32Array(V * 3);
    const velocitySpeeds = new Float32Array(V);
    const clusterOfToken: TokenClusterKind[] = [];
    for (let r = 0; r < V; r++) {
      clusterOfToken.push(classifyToken(vocab[r] ?? ''));
    }

    if (V === 0 || E === 0) {
      return {
        vocabSize: V,
        positions,
        beforePositions,
        velocities3D,
        velocitySpeeds,
        maxVelocitySpeed: 0,
        maxVelocity3D: 0,
        varianceRatio: [0, 0, 0],
        clusters: [],
        neighbors: [],
        clusterOfToken,
      };
    }

    // 1. Mean & covariance matrix in E dimensions
    const mean = new Float64Array(E);
    for (let r = 0; r < V; r++) {
      const off = r * E;
      for (let d = 0; d < E; d++) mean[d] += table[off + d];
    }
    for (let d = 0; d < E; d++) mean[d] /= V;

    const cov = new Float64Array(E * E);
    const denom = Math.max(1, V);
    for (let r = 0; r < V; r++) {
      const off = r * E;
      for (let i = 0; i < E; i++) {
        const di = table[off + i] - mean[i];
        for (let j = i; j < E; j++) {
          const dj = table[off + j] - mean[j];
          cov[i * E + j] += di * dj;
        }
      }
    }
    for (let i = 0; i < E; i++) {
      for (let j = i; j < E; j++) {
        const v = cov[i * E + j] / denom;
        cov[i * E + j] = v;
        cov[j * E + i] = v;
      }
    }

    // 2. Jacobi eigendecomposition
    const { eigenvalues, eigenvectors } = jacobiEigen(cov, E);
    const order = Array.from({ length: E }, (_, i) => i).sort(
      (a, b) => eigenvalues[b] - eigenvalues[a],
    );

    let totalVar = 0;
    for (let i = 0; i < E; i++) totalVar += Math.max(0, eigenvalues[i]);
    totalVar = Math.max(totalVar, 1e-12);

    const rawBasis = new Float32Array(3 * E);
    const rawVar: [number, number, number] = [0, 0, 0];
    const axisCount = Math.min(3, E);
    for (let a = 0; a < axisCount; a++) {
      const col = order[a];
      rawVar[a] = Math.max(0, eigenvalues[col]) / totalVar;
      for (let d = 0; d < E; d++) {
        rawBasis[a * E + d] = eigenvectors[d * E + col];
      }
    }

    // 3. Temporal axis & sign continuity
    const basis = new Float32Array(3 * E);
    const varianceRatio: [number, number, number] = [0, 0, 0];

    if (this.prevBasis && this.prevBasis.length === 3 * E) {
      const used = new Array<boolean>(3).fill(false);
      for (let prevAxis = 0; prevAxis < 3; prevAxis++) {
        let bestNew = -1;
        let bestAbsDot = -1;
        let bestDot = 0;
        for (let cand = 0; cand < 3; cand++) {
          if (used[cand]) continue;
          let dot = 0;
          for (let d = 0; d < E; d++) {
            dot += this.prevBasis[prevAxis * E + d] * rawBasis[cand * E + d];
          }
          const absDot = Math.abs(dot);
          if (absDot > bestAbsDot) {
            bestAbsDot = absDot;
            bestDot = dot;
            bestNew = cand;
          }
        }
        const chosen = bestNew >= 0 ? bestNew : prevAxis;
        used[chosen] = true;
        const sign = bestDot < 0 ? -1 : 1;
        varianceRatio[prevAxis] = rawVar[chosen];
        for (let d = 0; d < E; d++) {
          basis[prevAxis * E + d] = rawBasis[chosen * E + d] * sign;
        }
      }
    } else {
      for (let a = 0; a < 3; a++) {
        varianceRatio[a] = rawVar[a];
        let maxAbs = -1;
        let maxVal = 1;
        for (let d = 0; d < E; d++) {
          const val = rawBasis[a * E + d];
          if (Math.abs(val) > maxAbs) {
            maxAbs = Math.abs(val);
            maxVal = val;
          }
        }
        const sign = maxVal < 0 ? -1 : 1;
        for (let d = 0; d < E; d++) {
          basis[a * E + d] = rawBasis[a * E + d] * sign;
        }
      }
    }
    this.prevBasis = basis.slice();

    // 4. Project centered table and normalize into [-1, 1]^3
    const raw = new Float32Array(V * 3);
    let maxCoord = 0.5;
    for (let r = 0; r < V; r++) {
      const off = r * E;
      for (let a = 0; a < 3; a++) {
        let s = 0;
        for (let d = 0; d < E; d++) {
          s += (table[off + d] - mean[d]) * basis[a * E + d];
        }
        raw[r * 3 + a] = s;
        maxCoord = Math.max(maxCoord, Math.abs(s));
      }
    }

    if (this.smoothScale === null || maxCoord > this.smoothScale) {
      this.smoothScale = maxCoord;
    } else {
      this.smoothScale = 0.92 * this.smoothScale + 0.08 * maxCoord;
    }
    const invScale = 1 / Math.max(this.smoothScale, 1e-6);
    for (let i = 0; i < raw.length; i++) {
      positions[i] = raw[i] * invScale;
    }

    // 5. Project pre-update tableBefore through exact same basis & scale for true 3D velocity
    let maxVelocitySpeed = 0;
    let maxVelocity3D = 0;
    if (tableBefore && tableBefore.length >= V * E) {
      for (let r = 0; r < V; r++) {
        const off = r * E;
        for (let a = 0; a < 3; a++) {
          let s = 0;
          for (let d = 0; d < E; d++) {
            s += (tableBefore[off + d] - mean[d]) * basis[a * E + d];
          }
          const bp = s * invScale;
          beforePositions[r * 3 + a] = bp;
          velocities3D[r * 3 + a] = positions[r * 3 + a] - bp;
        }
        const vx = velocities3D[r * 3];
        const vy = velocities3D[r * 3 + 1];
        const vz = velocities3D[r * 3 + 2];
        const v3 = Math.hypot(vx, vy, vz);
        if (v3 > maxVelocity3D) maxVelocity3D = v3;

        let dSq = 0;
        for (let d = 0; d < E; d++) {
          const diff = table[off + d] - tableBefore[off + d];
          dSq += diff * diff;
        }
        const speed = Math.sqrt(dSq);
        velocitySpeeds[r] = speed;
        if (speed > maxVelocitySpeed) maxVelocitySpeed = speed;
      }
    } else {
      beforePositions.set(positions);
    }

    // 6. Semantic cluster 3D ellipsoids
    const clusters: ClusterEllipsoid3D[] = [];
    for (const kind of CLUSTER_ORDER) {
      const indices: number[] = [];
      for (let r = 0; r < V; r++) {
        if (clusterOfToken[r] === kind) indices.push(r);
      }
      if (indices.length === 0) continue;

      let cx = 0;
      let cy = 0;
      let cz = 0;
      for (const idx of indices) {
        cx += positions[idx * 3];
        cy += positions[idx * 3 + 1];
        cz += positions[idx * 3 + 2];
      }
      cx /= indices.length;
      cy /= indices.length;
      cz /= indices.length;

      if (indices.length === 1) {
        clusters.push({
          kind,
          label: CLUSTER_LABELS[kind],
          count: 1,
          center: [cx, cy, cz],
          radii: [0.16, 0.16, 0.16],
          axes: [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
          ],
        });
        continue;
      }

      const cov3 = new Float64Array(9);
      for (const idx of indices) {
        const dx = positions[idx * 3] - cx;
        const dy = positions[idx * 3 + 1] - cy;
        const dz = positions[idx * 3 + 2] - cz;
        const pts = [dx, dy, dz];
        for (let i = 0; i < 3; i++) {
          for (let j = i; j < 3; j++) {
            cov3[i * 3 + j] += pts[i] * pts[j];
          }
        }
      }
      for (let i = 0; i < 3; i++) {
        for (let j = i; j < 3; j++) {
          const v = cov3[i * 3 + j] / indices.length;
          cov3[i * 3 + j] = v;
          cov3[j * 3 + i] = v;
        }
      }

      const eig3 = jacobiEigen(cov3, 3);
      const ord3 = [0, 1, 2].sort((a, b) => eig3.eigenvalues[b] - eig3.eigenvalues[a]);
      const axes = ord3.map((col) => [
        eig3.eigenvectors[0 * 3 + col],
        eig3.eigenvectors[1 * 3 + col],
        eig3.eigenvectors[2 * 3 + col],
      ] as const) as [
        readonly [number, number, number],
        readonly [number, number, number],
        readonly [number, number, number],
      ];
      const radii = ord3.map((col) => {
        const std = Math.sqrt(Math.max(0, eig3.eigenvalues[col]));
        return Math.max(0.16, Math.min(1.05, std * 1.9 + 0.14));
      }) as [number, number, number];

      clusters.push({
        kind,
        label: CLUSTER_LABELS[kind],
        count: indices.length,
        center: [cx, cy, cz],
        radii,
        axes,
      });
    }

    // 7. Nearest neighbors in full 6D space
    const neighbors: TokenNeighbor[][] = [];
    for (let r = 0; r < V; r++) {
      neighbors.push(computeNearestNeighbors6D(table, V, E, r, 3));
    }

    return {
      vocabSize: V,
      positions,
      beforePositions,
      velocities3D,
      velocitySpeeds,
      maxVelocitySpeed,
      maxVelocity3D,
      varianceRatio,
      clusters,
      neighbors,
      clusterOfToken,
    };
  }
}

function jacobiEigen(
  symMatrix: Float64Array,
  n: number,
  maxSweeps = 60,
  tol = 1e-10,
): { eigenvalues: Float64Array; eigenvectors: Float64Array } {
  const A = symMatrix.slice();
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let p = 0;
    let q = 0;
    let maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const a = Math.abs(A[i * n + j]);
        if (a > maxOff) {
          maxOff = a;
          p = i;
          q = j;
        }
      }
    }
    if (maxOff <= tol) break;

    const app = A[p * n + p];
    const aqq = A[q * n + q];
    const apq = A[p * n + q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p * n + p] = app - t * apq;
    A[q * n + q] = aqq + t * apq;
    A[p * n + q] = 0;
    A[q * n + p] = 0;

    for (let r = 0; r < n; r++) {
      if (r === p || r === q) continue;
      const arp = A[r * n + p];
      const arq = A[r * n + q];
      const nrp = c * arp - s * arq;
      const nrq = s * arp + c * arq;
      A[r * n + p] = A[p * n + r] = nrp;
      A[r * n + q] = A[q * n + r] = nrq;
    }

    for (let r = 0; r < n; r++) {
      const vrp = V[r * n + p];
      const vrq = V[r * n + q];
      V[r * n + p] = c * vrp - s * vrq;
      V[r * n + q] = s * vrp + c * vrq;
    }
  }

  const eigenvalues = new Float64Array(n);
  for (let i = 0; i < n; i++) eigenvalues[i] = A[i * n + i];
  return { eigenvalues, eigenvectors: V };
}
