// Lay square mirror tiles in rows over a surface and measure how well each sits.
// A set of tiles is { centers, normals, u, v, rows, gaps }: arrays of [x, y, z]
// (u along the row, v across rows) plus a row index and the worst gap per tile.

import { levelSet, resample } from "./contours.js";

const FIELDS = ["centers", "normals", "u", "v", "rows", "gaps"];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => scale(a, 1 / Math.max(Math.hypot(a[0], a[1], a[2]), 1e-12));

export const emptyTiles = () => ({ centers: [], normals: [], u: [], v: [], rows: [], gaps: [] });
export const count = (t) => t.centers.length;

export function subset(t, keep) {
  const idx = typeof keep[0] === "boolean" || keep instanceof Uint8Array
    ? [...keep.keys()].filter((i) => keep[i]) : keep;
  const out = {};
  for (const f of FIELDS) out[f] = idx.map((i) => t[f][i]);
  return out;
}

export function concat(a, b) {
  const out = {};
  for (const f of FIELDS) out[f] = [...a[f], ...b[f]];
  return out;
}

/** Uniform hash grid over 3D points for neighbour queries. */
class Grid {
  constructor(points, cell) {
    this.points = points;
    this.cell = cell;
    this.map = new Map();
    points.forEach((p, i) => {
      const k = this.key(...this.cellOf(p));
      const l = this.map.get(k);
      if (l) l.push(i);
      else this.map.set(k, [i]);
    });
  }
  cellOf(p) {
    return [Math.floor(p[0] / this.cell), Math.floor(p[1] / this.cell), Math.floor(p[2] / this.cell)];
  }
  key(x, y, z) {
    return `${x},${y},${z}`;
  }
  /** Indices of points within distance r of p (r <= cell). */
  near(p, r) {
    const [cx, cy, cz] = this.cellOf(p);
    const out = [];
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dz = -1; dz <= 1; dz++) {
          const l = this.map.get(this.key(cx + dx, cy + dy, cz + dz));
          if (!l) continue;
          for (const j of l) {
            const q = this.points[j];
            if ((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2 <= r * r) out.push(j);
          }
        }
    return out;
  }
}

/** Rows of tiles along level sets of `phi` (a distance field), `tile + grout` apart. */
export function placeRows(V, F, N, phi, tile, grout, offset = 0) {
  const pitch = tile + grout;
  let top = -Infinity;
  for (const x of phi) if (Number.isFinite(x) && x > top) top = x;
  const field = Float64Array.from(phi, (x) => (Number.isFinite(x) ? x : -1));
  const t = emptyTiles();
  for (let k = 0; (k + 0.5 + offset) * pitch < top; k++) {
    const level = (k + 0.5 + offset) * pitch;
    for (const poly of levelSet(V, F, N, field, level)) {
      const r = resample(poly, tile, pitch);
      r.p.forEach((p, i) => {
        const n = r.n[i];
        const u = unit(add(r.t[i], scale(n, -dot(r.t[i], n))));
        t.centers.push(p);
        t.normals.push(n);
        t.u.push(u);
        t.v.push(cross(n, u));
        t.rows.push(k);
        t.gaps.push(0);
      });
    }
  }
  return t;
}

/**
 * Settle each rigid flat tile onto the surface and measure the worst gap under it.
 *
 * The tile takes the orientation of the best-fit plane through the surface under it,
 * and is pushed out until no part of the surface pokes through. `gaps` is then the
 * largest distance between the tile's back and the surface (what glue, or a printed
 * pad, has to fill). `closestPoint([x, y, z])` returns the nearest surface point.
 */
export function measureFit(closestPoint, tiles, tile, samples = 5) {
  const n = count(tiles);
  if (!n) return tiles;
  const gu = [], gv = [];
  for (let a = 0; a < samples; a++)
    for (let b = 0; b < samples; b++) {
      gu.push((-0.5 + b / (samples - 1)) * tile);
      gv.push((-0.5 + a / (samples - 1)) * tile);
    }
  const S = gu.length;
  // least squares h ~ su*gu + sv*gv + c: precompute (A^T A)^-1 A^T
  const ata = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let s = 0; s < S; s++) {
    const r = [gu[s], gv[s], 1];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) ata[i][j] += r[i] * r[j];
  }
  const inv = invert3(ata);
  const pinv = [0, 1, 2].map((i) => gu.map((_, s) => inv[i][0] * gu[s] + inv[i][1] * gv[s] + inv[i][2]));

  const out = emptyTiles();
  for (let t = 0; t < n; t++) {
    const c = tiles.centers[t], nn = tiles.normals[t], u0 = tiles.u[t], v0 = tiles.v[t];
    const h = new Float64Array(S);
    for (let s = 0; s < S; s++) {
      const p = add(c, add(scale(u0, gu[s]), scale(v0, gv[s])));
      const q = closestPoint(p);
      h[s] = (q[0] - c[0]) * nn[0] + (q[1] - c[1]) * nn[1] + (q[2] - c[2]) * nn[2];
    }
    const coef = pinv.map((row) => row.reduce((acc, w, s) => acc + w * h[s], 0));
    let rmax = -Infinity, rmin = Infinity;
    for (let s = 0; s < S; s++) {
      const r = h[s] - (coef[0] * gu[s] + coef[1] * gv[s] + coef[2]);
      if (r > rmax) rmax = r;
      if (r < rmin) rmin = r;
    }
    const n2 = unit(add(nn, add(scale(u0, -coef[0]), scale(v0, -coef[1]))));
    const u2 = unit(add(u0, scale(n2, -dot(u0, n2))));
    out.centers.push(add(c, scale(nn, coef[2] + rmax)));
    out.normals.push(n2);
    out.u.push(u2);
    out.v.push(cross(n2, u2));
    out.rows.push(tiles.rows[t]);
    out.gaps.push(rmax - rmin);
  }
  return out;
}

function invert3(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}

function corners2d(c, u, v, half, origin, eu, ev) {
  return [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([su, sv]) => {
    const p = add(c, add(scale(u, su * half), scale(v, sv * half)));
    const d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
    return [dot(d, eu), dot(d, ev)];
  });
}

function overlap2d(P, Q, eps) {
  for (const poly of [P, Q])
    for (let i = 0; i < 4; i++) {
      const e = [poly[(i + 1) % 4][0] - poly[i][0], poly[(i + 1) % 4][1] - poly[i][1]];
      const l = Math.max(Math.hypot(e[0], e[1]), 1e-12);
      const axis = [-e[1] / l, e[0] / l];
      const a = P.map((p) => p[0] * axis[0] + p[1] * axis[1]);
      const b = Q.map((p) => p[0] * axis[0] + p[1] * axis[1]);
      if (Math.max(...a) <= Math.min(...b) + eps || Math.max(...b) <= Math.min(...a) + eps) return false;
    }
  return true;
}

/**
 * Greedily drop tiles that collide, keeping the higher-priority, better-fitting one.
 * Collisions happen where rows merge or split.
 */
export function removeOverlaps(tiles, tile, grout, priority) {
  const n = count(tiles);
  if (n < 2) return tiles;
  const half = tile / 2;
  const r = tile * Math.SQRT2 + grout;
  const grid = new Grid(tiles.centers, r);
  const conflicts = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    const ci = tiles.centers[i], ni = tiles.normals[i];
    for (const j of grid.near(ci, r)) {
      if (j <= i) continue;
      const cj = tiles.centers[j];
      const d = [cj[0] - ci[0], cj[1] - ci[1], cj[2] - ci[2]];
      if (Math.abs(dot(d, ni)) > half && dot(ni, tiles.normals[j]) < 0.5) continue; // different sheets
      const P = corners2d(ci, tiles.u[i], tiles.v[i], half, ci, tiles.u[i], tiles.v[i]);
      const Q = corners2d(cj, tiles.u[j], tiles.v[j], half, ci, tiles.u[i], tiles.v[i]);
      if (overlap2d(P, Q, 0)) {
        conflicts[i].push(j);
        conflicts[j].push(i);
      }
    }
  }
  const prio = priority ?? new Array(n).fill(0);
  const order = [...Array(n).keys()].sort(
    (a, b) => prio[a] - prio[b] || tiles.gaps[a] - tiles.gaps[b] || tiles.rows[a] - tiles.rows[b] || a - b,
  );
  const keep = new Uint8Array(n);
  for (const i of order) if (!conflicts[i].some((j) => keep[j])) keep[i] = 1;
  return subset(tiles, keep);
}

/** Unit tangent along the rows (perpendicular to grad phi) at every vertex. */
function vertexRowDirs(V, F, N, phi) {
  const n = V.length / 3;
  const G = new Float64Array(3 * n);
  for (let f = 0; f < F.length; f += 3) {
    const i0 = 3 * F[f], i1 = 3 * F[f + 1], i2 = 3 * F[f + 2];
    const fn = cross([V[i1] - V[i0], V[i1 + 1] - V[i0 + 1], V[i1 + 2] - V[i0 + 2]],
      [V[i2] - V[i0], V[i2 + 1] - V[i0 + 1], V[i2 + 2] - V[i0 + 2]]);
    const dbl = Math.max(Math.hypot(...fn), 1e-300);
    const nrm = scale(fn, 1 / dbl);
    let g = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const p = 3 * F[f + ((k + 2) % 3)], q = 3 * F[f + ((k + 1) % 3)];
      g = add(g, scale(cross(nrm, [V[p] - V[q], V[p + 1] - V[q + 1], V[p + 2] - V[q + 2]]), phi[F[f + k]]));
    }
    // area-weighted sum of face gradients (g / dbl * dbl)
    for (let k = 0; k < 3; k++) for (let a = 0; a < 3; a++) G[3 * F[f + k] + a] += g[a];
  }
  const dirs = [];
  for (let i = 0; i < n; i++) {
    const Ni = [N[3 * i], N[3 * i + 1], N[3 * i + 2]];
    let d = cross(Ni, [G[3 * i], G[3 * i + 1], G[3 * i + 2]]);
    if (Math.hypot(...d) < 1e-9) d = cross(Ni, Math.abs(Ni[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]);
    dirs.push(unit(d));
  }
  return dirs;
}

/**
 * Greedily drop extra tiles into uncovered patches (where rows meet or split).
 * Candidates sit on surface points about a third of a tile apart that are not
 * under any tile yet, oriented to follow the rows; each round keeps those that
 * collide with nothing already placed.
 */
export function fillHoles(closestPoint, V, F, N, phi, tiles, tile, grout, rounds = 3) {
  const n = V.length / 3;
  const rowsDir = vertexRowDirs(V, F, N, Float64Array.from(phi, (x) => (Number.isFinite(x) ? x : 0)));
  // thin the vertices to one per (tile/3)^3 cell (lowest index wins)
  const seen = new Set();
  let cand = [];
  const cs = tile / 3;
  for (let i = 0; i < n; i++) {
    const k = `${Math.floor(V[3 * i] / cs)},${Math.floor(V[3 * i + 1] / cs)},${Math.floor(V[3 * i + 2] / cs)}`;
    if (!seen.has(k)) {
      seen.add(k);
      cand.push(i);
    }
  }
  const vert = (i) => [V[3 * i], V[3 * i + 1], V[3 * i + 2]];
  for (let r = 0; r < rounds; r++) {
    if (count(tiles)) {
      const grid = new Grid(tiles.centers, 0.6 * tile);
      cand = cand.filter((i) => grid.near(vert(i), 0.6 * tile).length === 0);
    }
    if (!cand.length) break;
    let fresh = emptyTiles();
    for (const i of cand) {
      const nn = [N[3 * i], N[3 * i + 1], N[3 * i + 2]];
      fresh.centers.push(vert(i));
      fresh.normals.push(nn);
      fresh.u.push(rowsDir[i]);
      fresh.v.push(cross(nn, rowsDir[i]));
      fresh.rows.push(10000 + r);
      fresh.gaps.push(0);
    }
    fresh = measureFit(closestPoint, fresh, tile);
    if (count(tiles)) {
      const prio = [...new Array(count(tiles)).fill(0), ...new Array(count(fresh)).fill(1)];
      tiles = removeOverlaps(concat(tiles, fresh), tile, grout, prio);
    } else tiles = removeOverlaps(fresh, tile, grout);
  }
  return tiles;
}

/** Thin boxes for previewing the layout: { V, F, bad } with 12 triangles per tile. */
export function tileBoxes(tiles, tile, thickness, maxGap) {
  const n = count(tiles);
  const half = tile / 2;
  const V = new Float64Array(n * 8 * 3);
  const F = new Int32Array(n * 12 * 3);
  // corners: index = sx + 2*sy + 4*sz with s in {0,1}
  const quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
  const bad = new Uint8Array(n);
  for (let t = 0; t < n; t++) {
    const c = tiles.centers[t], u = tiles.u[t], v = tiles.v[t], nn = tiles.normals[t];
    for (let k = 0; k < 8; k++) {
      const su = k & 1 ? 1 : -1, sv = k & 2 ? 1 : -1, sz = k & 4 ? 1 : 0;
      for (let a = 0; a < 3; a++)
        V[24 * t + 3 * k + a] = c[a] + su * half * u[a] + sv * half * v[a] + sz * thickness * nn[a];
    }
    quads.forEach(([a, b, cc, d], qi) => {
      F.set([a, b, cc, a, cc, d].map((x) => x + 8 * t), 36 * t + 6 * qi);
    });
    bad[t] = tiles.gaps[t] > maxGap ? 1 : 0;
  }
  return { V, F, bad };
}
