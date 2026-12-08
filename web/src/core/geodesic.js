// Geodesic-like distance with unit gradient, for laying evenly spaced tile rows.
//
// Follows the two-step idea of the heat method (Crane, Weischedel, Wardetzky 2013):
// pick a smooth field whose gradient points away from the sources, normalize that
// gradient, then find the function whose gradient best matches it. The heat method's
// first step underflows far from the source on large meshes, so wherever the heat
// has decayed to round-off we take the direction from a Poisson solve instead
// (-Lu = 1, u = 0 at the sources), which never decays to zero.

import { cotangents, cotanLaplacian, vertexAreas } from "./geometry.js";
import { Cholesky, connectedComponents } from "./sparse.js";

function pick(V, idx) {
  const out = new Float64Array(3 * idx.length);
  idx.forEach((g, k) => out.set(V.subarray(3 * g, 3 * g + 3), 3 * k));
  return out;
}

/** Normalized per-face gradient of a per-vertex scalar. Returns Float64Array(3m). */
export function faceGradientDirections(V, F, u) {
  const m = F.length / 3;
  const g = new Float64Array(3 * m);
  for (let f = 0; f < m; f++) {
    const i0 = 3 * F[3 * f], i1 = 3 * F[3 * f + 1], i2 = 3 * F[3 * f + 2];
    const ax = V[i1] - V[i0], ay = V[i1 + 1] - V[i0 + 1], az = V[i1 + 2] - V[i0 + 2];
    const bx = V[i2] - V[i0], by = V[i2 + 1] - V[i0 + 1], bz = V[i2 + 2] - V[i0 + 2];
    let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const dbl = Math.max(Math.hypot(nx, ny, nz), 1e-300);
    nx /= dbl; ny /= dbl; nz /= dbl;
    let gx = 0, gy = 0, gz = 0;
    for (let k = 0; k < 3; k++) {
      const p = 3 * F[3 * f + ((k + 2) % 3)], q = 3 * F[3 * f + ((k + 1) % 3)];
      const ex = V[p] - V[q], ey = V[p + 1] - V[q + 1], ez = V[p + 2] - V[q + 2];
      const w = u[F[3 * f + k]];
      gx += w * (ny * ez - nz * ey);
      gy += w * (nz * ex - nx * ez);
      gz += w * (nx * ey - ny * ex);
    }
    const l = Math.hypot(gx, gy, gz);
    if (l > 0) {
      g[3 * f] = gx / l; g[3 * f + 1] = gy / l; g[3 * f + 2] = gz / l;
    }
  }
  return g;
}

/**
 * Approximate geodesic distance from `sources` (vertex indices) to every vertex.
 * Vertices not connected to any source get +Infinity.
 */
export function surfaceDistance(V, F, sources, { method = "hybrid", tFactor = 10 } = {}) {
  const n = V.length / 3, m = F.length / 3;
  const L = cotanLaplacian(V, F, n);
  const M = vertexAreas(V, F, n);
  let h = 0;
  for (let f = 0; f < m; f++) {
    const a = 3 * F[3 * f], b = 3 * F[3 * f + 1];
    h += Math.hypot(V[b] - V[a], V[b + 1] - V[a + 1], V[b + 2] - V[a + 2]);
  }
  h /= m;
  const t = tFactor * h * h;
  const src = Array.from(sources);

  // Poisson direction: never vanishes, but bends away from true geodesics where
  // fronts meet. Heat direction: accurate, but heat decays to round-off far away.
  const isSrc = new Uint8Array(n);
  for (const s of src) isSrc[s] = 1;
  const free = [];
  for (let i = 0; i < n; i++) if (!isSrc[i]) free.push(i);
  const negL = L.map((v) => -v);
  const Afree = negL.submatrix(free).addDiagonal(1e-12);
  const solFree = new Cholesky(Afree, pick(V, free)).solve(free.map((i) => M[i]));
  const uP = new Float64Array(n);
  free.forEach((g, k) => (uP[g] = solFree[k]));
  const X = faceGradientDirections(V, F, uP);

  if (method === "heat" || method === "hybrid") {
    const delta = new Float64Array(n);
    for (const s of src) delta[s] = 1;
    const heatA = L.map((v) => -t * v).addDiagonal(M);
    const uH = new Cholesky(heatA, V).solve(delta);
    const XH = faceGradientDirections(V, F, uH);
    let umax = -Infinity;
    for (let i = 0; i < n; i++) if (uH[i] > umax) umax = uH[i];
    for (let f = 0; f < m; f++) {
      const umin = Math.min(uH[F[3 * f]], uH[F[3 * f + 1]], uH[F[3 * f + 2]]);
      const nonzero = XH[3 * f] !== 0 || XH[3 * f + 1] !== 0 || XH[3 * f + 2] !== 0;
      if (method === "heat" || (umin > 1e-250 * umax && nonzero))
        for (let a = 0; a < 3; a++) X[3 * f + a] = -XH[3 * f + a];
    }
  }

  // integrated divergence per vertex
  const cots = cotangents(V, F);
  const div = new Float64Array(n);
  for (let f = 0; f < m; f++) {
    const x = X[3 * f], y = X[3 * f + 1], z = X[3 * f + 2];
    for (let k = 0; k < 3; k++) {
      const i = F[3 * f + k], j = F[3 * f + ((k + 1) % 3)], l = F[3 * f + ((k + 2) % 3)];
      const e1 = (V[3 * j] - V[3 * i]) * x + (V[3 * j + 1] - V[3 * i + 1]) * y + (V[3 * j + 2] - V[3 * i + 2]) * z;
      const e2 = (V[3 * l] - V[3 * i]) * x + (V[3 * l + 1] - V[3 * i + 1]) * y + (V[3 * l + 2] - V[3 * i + 2]) * z;
      div[i] += 0.5 * (cots[3 * f + ((k + 2) % 3)] * e1 + cots[3 * f + ((k + 1) % 3)] * e2);
    }
  }

  // Solve L phi = div per connected component (L is singular); pin one vertex per component.
  const { ncomp, labels } = connectedComponents(L);
  const phi = new Float64Array(n).fill(Infinity);
  for (let c = 0; c < ncomp; c++) {
    const idx = [];
    for (let i = 0; i < n; i++) if (labels[i] === c) idx.push(i);
    const csrc = src.filter((s) => labels[s] === c);
    if (csrc.length === 0) continue;
    const sol = new Float64Array(idx.length);
    if (idx.length > 1) {
      const keep = idx.slice(1); // pin the first vertex at 0
      const A = negL.submatrix(keep);
      const x = new Cholesky(A, pick(V, keep)).solve(keep.map((i) => -div[i]));
      sol.set(x, 1);
    }
    const local = new Map(idx.map((g, k) => [g, k]));
    let mean = 0;
    for (const s of csrc) mean += sol[local.get(s)];
    mean /= csrc.length;
    idx.forEach((g, k) => (phi[g] = sol[k] - mean));
  }
  return phi;
}
