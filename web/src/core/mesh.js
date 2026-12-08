// Mesh clean-up and refinement (the parts of trimesh the pipeline relied on).

import { edgeCounts, signedVolume } from "./geometry.js";

/** A plain mesh: { V: Float64Array(3n), F: Int32Array(3m) }. */
export function makeMesh(V, F) {
  return { V: Float64Array.from(V), F: Int32Array.from(F) };
}

/**
 * Merge coincident vertices, drop degenerate and duplicate faces and unused
 * vertices, and make the winding consistent and outward facing.
 * `positions` is a flat xyz array; `indices` (optional) a flat triangle list.
 */
export function cleanMesh(positions, indices) {
  const nIn = positions.length / 3;
  const idx = indices ?? Int32Array.from({ length: nIn }, (_, i) => i);
  // merge vertices that coincide to 1e-6 of the model size
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < positions.length; i++) {
    if (positions[i] < lo) lo = positions[i];
    if (positions[i] > hi) hi = positions[i];
  }
  const q = Math.max(hi - lo, 1e-9) * 1e-7;
  const keyOf = new Map();
  const remap = new Int32Array(nIn);
  const V = [];
  for (let i = 0; i < nIn; i++) {
    const x = positions[3 * i], y = positions[3 * i + 1], z = positions[3 * i + 2];
    const key = `${Math.round(x / q)},${Math.round(y / q)},${Math.round(z / q)}`;
    let j = keyOf.get(key);
    if (j === undefined) {
      j = V.length / 3;
      keyOf.set(key, j);
      V.push(x, y, z);
    }
    remap[i] = j;
  }
  const F = [];
  const seen = new Set();
  for (let f = 0; f < idx.length; f += 3) {
    const a = remap[idx[f]], b = remap[idx[f + 1]], c = remap[idx[f + 2]];
    if (a === b || b === c || a === c) continue;
    const ux = V[3 * b] - V[3 * a], uy = V[3 * b + 1] - V[3 * a + 1], uz = V[3 * b + 2] - V[3 * a + 2];
    const vx = V[3 * c] - V[3 * a], vy = V[3 * c + 1] - V[3 * a + 1], vz = V[3 * c + 2] - V[3 * a + 2];
    const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
    if (Math.hypot(cx, cy, cz) <= q * q) continue;
    const s = [a, b, c].sort((p, r) => p - r);
    const key = `${s[0]},${s[1]},${s[2]}`;
    if (seen.has(key)) continue;
    seen.add(key);
    F.push(a, b, c);
  }
  const mesh = compact(Float64Array.from(V), Int32Array.from(F));
  fixNormals(mesh);
  return mesh;
}

/** Drop unreferenced vertices. */
export function compact(V, F) {
  const n = V.length / 3;
  const map = new Int32Array(n).fill(-1);
  let k = 0;
  for (let f = 0; f < F.length; f++) if (map[F[f]] < 0) map[F[f]] = k++;
  const V2 = new Float64Array(3 * k);
  for (let i = 0; i < n; i++)
    if (map[i] >= 0) {
      V2[3 * map[i]] = V[3 * i];
      V2[3 * map[i] + 1] = V[3 * i + 1];
      V2[3 * map[i] + 2] = V[3 * i + 2];
    }
  return { V: V2, F: F.map((v) => map[v]) };
}

/** Make winding consistent within each connected piece and point closed pieces outward. */
export function fixNormals(mesh) {
  const { V, F } = mesh;
  const m = F.length / 3, n = V.length / 3;
  const edgeFaces = new Map();
  for (let f = 0; f < m; f++)
    for (let k = 0; k < 3; k++) {
      let a = F[3 * f + k], b = F[3 * f + ((k + 1) % 3)];
      if (a > b) [a, b] = [b, a];
      const key = a * n + b;
      const l = edgeFaces.get(key);
      if (l) l.push(f);
      else edgeFaces.set(key, [f]);
    }
  const hasDirected = (f, a, b) => {
    for (let k = 0; k < 3; k++) if (F[3 * f + k] === a && F[3 * f + ((k + 1) % 3)] === b) return true;
    return false;
  };
  const flip = (f) => {
    const t = F[3 * f + 1];
    F[3 * f + 1] = F[3 * f + 2];
    F[3 * f + 2] = t;
  };
  const comp = new Int32Array(m).fill(-1);
  let nc = 0;
  for (let s = 0; s < m; s++) {
    if (comp[s] >= 0) continue;
    const members = [s];
    comp[s] = nc;
    for (let qi = 0; qi < members.length; qi++) {
      const f = members[qi];
      for (let k = 0; k < 3; k++) {
        const a = F[3 * f + k], b = F[3 * f + ((k + 1) % 3)];
        const key = Math.min(a, b) * n + Math.max(a, b);
        const list = edgeFaces.get(key);
        if (list.length !== 2) continue; // boundary or non-manifold edge
        const g = list[0] === f ? list[1] : list[0];
        if (comp[g] >= 0) continue;
        comp[g] = nc;
        if (hasDirected(g, a, b)) flip(g); // neighbour must run the shared edge the other way
        members.push(g);
      }
    }
    // closed piece wound inside out: flip it
    const sub = new Int32Array(3 * members.length);
    members.forEach((f, i) => sub.set(F.subarray(3 * f, 3 * f + 3), 3 * i));
    let closed = true;
    for (const c of edgeCounts(sub, n).values()) if (c !== 2) { closed = false; break; }
    if (closed && signedVolume(V, sub) < 0) for (const f of members) flip(f);
    nc++;
  }
  return mesh;
}

/**
 * Split edges longer than `maxEdge` at their midpoints until none are left
 * (red-green refinement, so the result stays conforming and watertight).
 */
export function subdivideToSize(mesh, maxEdge, maxIter = 20) {
  let V = Array.from(mesh.V);
  let F = Array.from(mesh.F);
  const len2 = (a, b) =>
    (V[3 * a] - V[3 * b]) ** 2 + (V[3 * a + 1] - V[3 * b + 1]) ** 2 + (V[3 * a + 2] - V[3 * b + 2]) ** 2;
  const max2 = maxEdge * maxEdge;
  for (let it = 0; it < maxIter; it++) {
    const mids = new Map();
    const BIG = 2 ** 26;
    const mid = (a, b) => {
      const key = Math.min(a, b) * BIG + Math.max(a, b);
      let m = mids.get(key);
      if (m === undefined) {
        if (len2(a, b) <= max2) return -1;
        m = V.length / 3;
        V.push((V[3 * a] + V[3 * b]) / 2, (V[3 * a + 1] + V[3 * b + 1]) / 2, (V[3 * a + 2] + V[3 * b + 2]) / 2);
        mids.set(key, m);
      }
      return m;
    };
    const out = [];
    for (let f = 0; f < F.length; f += 3) {
      const v = [F[f], F[f + 1], F[f + 2]];
      const m = [mid(v[0], v[1]), mid(v[1], v[2]), mid(v[2], v[0])]; // m[k] on edge (k, k+1)
      const marked = m.filter((x) => x >= 0).length;
      if (marked === 0) out.push(...v);
      else if (marked === 3) {
        out.push(v[0], m[0], m[2], m[0], v[1], m[1], m[2], m[1], v[2], m[0], m[1], m[2]);
      } else if (marked === 1) {
        const k = m.findIndex((x) => x >= 0);
        const a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
        out.push(a, m[k], c, m[k], b, c);
      } else {
        const k = m.findIndex((x) => x < 0); // unmarked edge (a, b)
        const a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
        const mbc = m[(k + 1) % 3], mca = m[(k + 2) % 3];
        out.push(mca, mbc, c);
        if (len2(a, mbc) < len2(b, mca)) out.push(a, b, mbc, a, mbc, mca);
        else out.push(a, b, mca, b, mbc, mca);
      }
    }
    F = out;
    if (mids.size === 0) break;
  }
  return { V: Float64Array.from(V), F: Int32Array.from(F) };
}

export function maxEdgeLength({ V, F }) {
  let best = 0;
  for (let f = 0; f < F.length; f += 3)
    for (let k = 0; k < 3; k++) {
      const a = F[f + k], b = F[f + ((k + 1) % 3)];
      const d = (V[3 * a] - V[3 * b]) ** 2 + (V[3 * a + 1] - V[3 * b + 1]) ** 2 + (V[3 * a + 2] - V[3 * b + 2]) ** 2;
      if (d > best) best = d;
    }
  return Math.sqrt(best);
}

export function surfaceArea({ V, F }) {
  let s = 0;
  for (let f = 0; f < F.length; f += 3) {
    const a = 3 * F[f], b = 3 * F[f + 1], c = 3 * F[f + 2];
    const ux = V[b] - V[a], uy = V[b + 1] - V[a + 1], uz = V[b + 2] - V[a + 2];
    const vx = V[c] - V[a], vy = V[c + 1] - V[a + 1], vz = V[c + 2] - V[a + 2];
    s += 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  }
  return s;
}

/**
 * Collapse vertices closer than `eps` (booleans can leave clusters of nearly
 * coincident vertices that become non-manifold once saved as float32 STL), then
 * drop the faces that collapse and any face pairs that now cancel out.
 */
export function weld({ V, F }, eps) {
  const n = V.length / 3;
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (i) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  const cells = new Map();
  const key = (x, y, z) => `${x},${y},${z}`;
  for (let i = 0; i < n; i++) {
    const c = [0, 1, 2].map((a) => Math.floor(V[3 * i + a] / eps));
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dz = -1; dz <= 1; dz++) {
          const l = cells.get(key(c[0] + dx, c[1] + dy, c[2] + dz));
          if (!l) continue;
          for (const j of l) {
            const d = Math.hypot(V[3 * i] - V[3 * j], V[3 * i + 1] - V[3 * j + 1], V[3 * i + 2] - V[3 * j + 2]);
            if (d < eps) parent[find(i)] = find(j);
          }
        }
    const k = key(...c);
    const l = cells.get(k);
    if (l) l.push(i);
    else cells.set(k, [i]);
  }
  const faces = new Map(); // sorted key -> list of face start indices
  const out = [];
  for (let f = 0; f < F.length; f += 3) {
    const a = find(F[f]), b = find(F[f + 1]), c = find(F[f + 2]);
    if (a === b || b === c || a === c) continue;
    out.push([a, b, c]);
  }
  for (let i = 0; i < out.length; i++) {
    const k = [...out[i]].sort((p, q) => p - q).join(",");
    const l = faces.get(k);
    if (l) l.push(i);
    else faces.set(k, [i]);
  }
  const drop = new Uint8Array(out.length);
  for (const l of faces.values()) if (l.length > 1) for (const i of l) drop[i] = 1;
  const F2 = Int32Array.from(out.filter((_, i) => !drop[i]).flat());
  return compact(V, F2);
}
