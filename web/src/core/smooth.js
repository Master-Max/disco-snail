// Curvature-limited smoothing.
//
// A flat square tile of diagonal d resting on a surface bent with radius R leaves a
// gap of roughly s = d^2 / (8 R) under its corners (convex) or its centre (concave).
// Given the gap the adhesive can bridge, that sets a minimum bend radius. We smooth
// only the regions that are bent tighter than that, using Taubin's volume-preserving
// lambda/mu smoothing so the model does not shrink.

import { adjacency, boundaryVertices, curvatures, vertexAreas } from "./geometry.js";

/** Tightest bend radius a square tile of side `tile` tolerates with `maxGap` under it. */
export function minRadius(tile, maxGap) {
  const d = tile * Math.SQRT2;
  return (d * d) / (8 * maxGap);
}

/** Average |curvature| over roughly one tile footprint (area weighted). */
export function tileScaleCurvature(kmax, A, areas, rings) {
  const n = kmax.length;
  let num = new Float64Array(n), den = Float64Array.from(areas);
  for (let i = 0; i < n; i++) num[i] = kmax[i] * areas[i];
  for (let r = 0; r < rings; r++) {
    const num2 = new Float64Array(n), den2 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let a = num[i], b = den[i];
      for (let p = A.rowPtr[i]; p < A.rowPtr[i + 1]; p++) {
        a += num[A.col[p]];
        b += den[A.col[p]];
      }
      num2[i] = a;
      den2[i] = b;
    }
    num = num2;
    den = den2;
  }
  for (let i = 0; i < n; i++) num[i] /= den[i];
  return num;
}

function excess(kmax, areas, limit) {
  let s = 0;
  for (let i = 0; i < kmax.length; i++) s += Math.max(kmax[i] - limit, 0) * areas[i];
  return s;
}

function areaFractionOk(kmax, areas, limit) {
  let ok = 0, all = 0;
  for (let i = 0; i < kmax.length; i++) {
    all += areas[i];
    if (kmax[i] <= limit) ok += areas[i];
  }
  return ok / all;
}

export function curvatureLimitedSmooth(V0, F, radius, tile, opts = {}) {
  const {
    maxIterations = 300, checkEvery = 5, lam = 0.5, mu = -0.53, growRings = 2, patience = 10,
  } = opts;
  let V = Float64Array.from(V0);
  const n = V.length / 3;
  const limit = 1 / radius;
  const boundary = boundaryVertices(F, n);
  const A = adjacency(F, n);
  let edge = 0;
  for (let f = 0; f < F.length; f += 3) {
    const a = 3 * F[f], b = 3 * F[f + 1];
    edge += Math.hypot(V[a] - V[b], V[a + 1] - V[b + 1], V[a + 2] - V[b + 2]);
  }
  edge /= F.length / 3;
  const rings = Math.max(1, Math.ceil((0.5 * tile) / edge));

  const tileKmax = () =>
    tileScaleCurvature(curvatures(V, F, boundary).kmax, A, vertexAreas(V, F, n), rings);

  const kmax0 = tileKmax();
  const areas = vertexAreas(V, F, n);
  const okBefore = areaFractionOk(kmax0, areas, limit);
  let best = { ex: excess(kmax0, areas, limit), V: Float64Array.from(V), it: 0, kmax: kmax0 };
  let stale = 0;
  let it = 0;
  let mask = null;
  const delta = new Float64Array(3 * n);
  while (it < maxIterations) {
    if (it % checkEvery === 0) {
      const kmax = tileKmax();
      const ex = excess(kmax, vertexAreas(V, F, n), limit);
      if (ex < best.ex * 0.995) {
        best = { ex, V: Float64Array.from(V), it, kmax };
        stale = 0;
      } else stale++;
      let anyBad = false;
      let m = new Uint8Array(n);
      for (let i = 0; i < n; i++) if (kmax[i] > limit) { m[i] = 1; anyBad = true; }
      if (!anyBad || stale >= patience) break;
      // grow the region so the fix blends into its surroundings
      for (let g = 0; g < growRings; g++) {
        const m2 = Uint8Array.from(m);
        for (let i = 0; i < n; i++) {
          if (m[i]) continue;
          for (let p = A.rowPtr[i]; p < A.rowPtr[i + 1]; p++) if (m[A.col[p]]) { m2[i] = 1; break; }
        }
        m = m2;
      }
      for (let i = 0; i < n; i++) if (boundary[i]) m[i] = 0;
      mask = m;
    }
    for (const step of [lam, mu]) {
      for (let i = 0; i < n; i++) {
        const deg = A.rowPtr[i + 1] - A.rowPtr[i];
        let x = 0, y = 0, z = 0;
        for (let p = A.rowPtr[i]; p < A.rowPtr[i + 1]; p++) {
          const j = 3 * A.col[p];
          x += V[j]; y += V[j + 1]; z += V[j + 2];
        }
        const d = Math.max(deg, 1);
        delta[3 * i] = x / d - V[3 * i];
        delta[3 * i + 1] = y / d - V[3 * i + 1];
        delta[3 * i + 2] = z / d - V[3 * i + 2];
      }
      for (let i = 0; i < n; i++)
        if (mask[i]) {
          V[3 * i] += step * delta[3 * i];
          V[3 * i + 1] += step * delta[3 * i + 1];
          V[3 * i + 2] += step * delta[3 * i + 2];
        }
    }
    it++;
  }

  // keep the best state seen: on parts thinner than the tile allows, smoothing can't
  // win and just spreads the problem around
  let kmax = tileKmax();
  if (excess(kmax, vertexAreas(V, F, n), limit) > best.ex) {
    V = best.V;
    it = best.it;
    kmax = best.kmax;
  }
  return {
    vertices: V,
    iterations: it,
    kmaxBefore: kmax0,
    kmaxAfter: kmax,
    okFractionBefore: okBefore,
    okFractionAfter: areaFractionOk(kmax, vertexAreas(V, F, n), limit),
  };
}
