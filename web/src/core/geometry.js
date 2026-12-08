// Discrete differential geometry on triangle meshes (cotan Laplacian, curvature).
// Meshes are flat arrays: V is Float64Array(3 * nVerts), F is Int32Array(3 * nFaces).

import { CSR } from "./sparse.js";

export const sub = (a, i, b, j) => [a[3 * i] - b[3 * j], a[3 * i + 1] - b[3 * j + 1], a[3 * i + 2] - b[3 * j + 2]];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => Math.hypot(a[0], a[1], a[2]);

/** Cotangent of the angle at each corner. Entry 3f+k is the angle opposite edge (k+1, k+2). */
export function cotangents(V, F) {
  const m = F.length / 3;
  const cots = new Float64Array(3 * m);
  for (let f = 0; f < m; f++)
    for (let k = 0; k < 3; k++) {
      const i = F[3 * f + k];
      const a = sub(V, F[3 * f + ((k + 1) % 3)], V, i);
      const b = sub(V, F[3 * f + ((k + 2) % 3)], V, i);
      cots[3 * f + k] = dot(a, b) / Math.max(norm(cross(a, b)), 1e-12);
    }
  return cots;
}

/** Symmetric cotan Laplacian L (negative semi-definite: L_ii = -sum_j L_ij). */
export function cotanLaplacian(V, F, n = V.length / 3) {
  const cots = cotangents(V, F);
  const m = F.length / 3;
  const rows = new Int32Array(12 * m), cols = new Int32Array(12 * m), vals = new Float64Array(12 * m);
  let q = 0;
  for (let f = 0; f < m; f++)
    for (let k = 0; k < 3; k++) {
      const i = F[3 * f + ((k + 1) % 3)], j = F[3 * f + ((k + 2) % 3)];
      const w = 0.5 * cots[3 * f + k];
      rows[q] = i; cols[q] = j; vals[q++] = w;
      rows[q] = j; cols[q] = i; vals[q++] = w;
      rows[q] = i; cols[q] = i; vals[q++] = -w;
      rows[q] = j; cols[q] = j; vals[q++] = -w;
    }
  return CSR.fromTriplets(n, rows, cols, vals);
}

export function faceAreas(V, F) {
  const m = F.length / 3;
  const A = new Float64Array(m);
  for (let f = 0; f < m; f++)
    A[f] = 0.5 * norm(cross(sub(V, F[3 * f + 1], V, F[3 * f]), sub(V, F[3 * f + 2], V, F[3 * f])));
  return A;
}

/** Barycentric (lumped) area per vertex. */
export function vertexAreas(V, F, n = V.length / 3) {
  const fa = faceAreas(V, F);
  const A = new Float64Array(n);
  for (let f = 0; f < fa.length; f++) for (let k = 0; k < 3; k++) A[F[3 * f + k]] += fa[f] / 3;
  for (let i = 0; i < n; i++) A[i] = Math.max(A[i], 1e-12);
  return A;
}

/** 2*pi minus the sum of incident corner angles. */
export function angleDefect(V, F, n = V.length / 3) {
  const total = new Float64Array(n);
  const m = F.length / 3;
  for (let f = 0; f < m; f++)
    for (let k = 0; k < 3; k++) {
      const i = F[3 * f + k];
      const a = sub(V, F[3 * f + ((k + 1) % 3)], V, i);
      const b = sub(V, F[3 * f + ((k + 2) % 3)], V, i);
      total[i] += Math.atan2(norm(cross(a, b)), dot(a, b));
    }
  for (let i = 0; i < n; i++) total[i] = 2 * Math.PI - total[i];
  return total;
}

/** Area-weighted unit vertex normals. */
export function vertexNormals(V, F, n = V.length / 3) {
  const N = new Float64Array(3 * n);
  const m = F.length / 3;
  for (let f = 0; f < m; f++) {
    const fn = cross(sub(V, F[3 * f + 1], V, F[3 * f]), sub(V, F[3 * f + 2], V, F[3 * f]));
    for (let k = 0; k < 3; k++) {
      const i = F[3 * f + k];
      N[3 * i] += fn[0]; N[3 * i + 1] += fn[1]; N[3 * i + 2] += fn[2];
    }
  }
  for (let i = 0; i < n; i++) {
    const l = Math.max(Math.hypot(N[3 * i], N[3 * i + 1], N[3 * i + 2]), 1e-12);
    N[3 * i] /= l; N[3 * i + 1] /= l; N[3 * i + 2] /= l;
  }
  return N;
}

/**
 * Per-vertex curvature. Returns { H, K, kmax }:
 * H signed mean curvature (positive where convex), K Gaussian curvature,
 * kmax largest absolute principal curvature (1 / tightest bend radius).
 */
export function curvatures(V, F, boundary) {
  const n = V.length / 3;
  const L = cotanLaplacian(V, F, n);
  const A = vertexAreas(V, F, n);
  const N = vertexNormals(V, F, n);
  const H = new Float64Array(n), K = angleDefect(V, F, n), kmax = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let lx = 0, ly = 0, lz = 0;
    for (let p = L.rowPtr[i]; p < L.rowPtr[i + 1]; p++) {
      const j = L.col[p], w = L.val[p];
      lx += w * V[3 * j]; ly += w * V[3 * j + 1]; lz += w * V[3 * j + 2];
    }
    H[i] = (-0.5 * (lx * N[3 * i] + ly * N[3 * i + 1] + lz * N[3 * i + 2])) / A[i];
    K[i] /= A[i];
    const disc = Math.sqrt(Math.max(H[i] * H[i] - K[i], 0));
    kmax[i] = Math.abs(H[i]) + disc;
    if (boundary && boundary[i]) H[i] = K[i] = kmax[i] = 0;
  }
  return { H, K, kmax };
}

/** Undirected edges with their face counts: Map key a*n+b (a<b) -> count. */
export function edgeCounts(F, n) {
  const counts = new Map();
  for (let f = 0; f < F.length; f += 3)
    for (let k = 0; k < 3; k++) {
      let a = F[f + k], b = F[f + ((k + 1) % 3)];
      if (a > b) [a, b] = [b, a];
      const key = a * n + b;
      counts.set(key, (counts.get(key) || 0) + 1);
    }
  return counts;
}

export function boundaryVertices(F, n) {
  const mask = new Uint8Array(n);
  for (const [key, c] of edgeCounts(F, n))
    if (c === 1) {
      mask[Math.floor(key / n)] = 1;
      mask[key % n] = 1;
    }
  return mask;
}

/** Vertex adjacency (no diagonal) as a CSR matrix of ones. */
export function adjacency(F, n) {
  const m = F.length;
  const rows = new Int32Array(2 * m), cols = new Int32Array(2 * m), vals = new Float64Array(2 * m).fill(1);
  let q = 0;
  for (let f = 0; f < m; f += 3)
    for (let k = 0; k < 3; k++) {
      const a = F[f + k], b = F[f + ((k + 1) % 3)];
      rows[q] = a; cols[q++] = b;
      rows[q] = b; cols[q++] = a;
    }
  const A = CSR.fromTriplets(n, rows, cols, vals);
  A.val.fill(1);
  return A;
}

/** True if every edge is shared by exactly two faces, consistently wound. */
export function isWatertight(F, n) {
  const directed = new Map();
  for (let f = 0; f < F.length; f += 3)
    for (let k = 0; k < 3; k++) {
      const a = F[f + k], b = F[f + ((k + 1) % 3)];
      const key = a * n + b;
      if (directed.has(key)) return false;
      directed.set(key, 1);
    }
  for (const key of directed.keys()) {
    const a = Math.floor(key / n), b = key % n;
    if (!directed.has(b * n + a)) return false;
  }
  return F.length > 0;
}

export function signedVolume(V, F) {
  let vol = 0;
  for (let f = 0; f < F.length; f += 3) {
    const a = 3 * F[f], b = 3 * F[f + 1], c = 3 * F[f + 2];
    vol += dot([V[a], V[a + 1], V[a + 2]], cross([V[b], V[b + 1], V[b + 2]], [V[c], V[c + 1], V[c + 2]]));
  }
  return vol / 6;
}

export function bounds(V) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < V.length; i += 3)
    for (let a = 0; a < 3; a++) {
      if (V[i + a] < min[a]) min[a] = V[i + a];
      if (V[i + a] > max[a]) max[a] = V[i + a];
    }
  return { min, max, extents: [0, 1, 2].map((a) => max[a] - min[a]) };
}
