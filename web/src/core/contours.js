// Level-set polylines of a per-vertex scalar field on a triangle mesh.

/** Extract the curves where phi == level as polylines: [{ points, normals, closed }]. */
export function levelSet(V, F, N, phi, level) {
  const n = V.length / 3;
  const above = (i) => phi[i] >= level;
  const segs = []; // pairs of edge keys
  const edgeKey = (a, b) => (a < b ? a * n + b : b * n + a);
  for (let f = 0; f < F.length; f += 3) {
    const es = [];
    for (let k = 0; k < 3; k++) {
      const a = F[f + k], b = F[f + ((k + 1) % 3)];
      if (above(a) !== above(b)) es.push(edgeKey(a, b));
    }
    if (es.length === 2) segs.push(es);
  }
  if (!segs.length) return [];

  const point = (key) => {
    const a = Math.floor(key / n), b = key % n;
    const t = (level - phi[a]) / (phi[b] - phi[a]);
    const p = [0, 1, 2].map((c) => V[3 * a + c] + t * (V[3 * b + c] - V[3 * a + c]));
    const nn = [0, 1, 2].map((c) => N[3 * a + c] + t * (N[3 * b + c] - N[3 * a + c]));
    const l = Math.max(Math.hypot(...nn), 1e-12);
    return [p, nn.map((x) => x / l)];
  };

  const touch = new Map();
  segs.forEach(([e0, e1], si) => {
    for (const e of [e0, e1]) {
      const l = touch.get(e);
      if (l) l.push(si);
      else touch.set(e, [si]);
    }
  });
  const used = new Uint8Array(segs.length);
  const walk = (startSeg, startEdge) => {
    const chain = [startEdge];
    let si = startSeg, edge = startEdge;
    for (;;) {
      used[si] = 1;
      const [e0, e1] = segs[si];
      const nxt = e0 === edge ? e1 : e0;
      chain.push(nxt);
      const cand = touch.get(nxt).find((s) => !used[s]);
      if (cand === undefined) return chain;
      si = cand;
      edge = nxt;
    }
  };

  const out = [];
  // open chains first (start at edges touched once: mesh boundary)
  for (const [e, ss] of touch) if (ss.length === 1 && !used[ss[0]]) out.push([walk(ss[0], e), false]);
  for (let si = 0; si < segs.length; si++) {
    if (used[si]) continue;
    let chain = walk(si, segs[si][0]);
    const closed = chain[0] === chain[chain.length - 1];
    if (closed) chain = chain.slice(0, -1);
    out.push([chain, closed]);
  }
  const polys = [];
  for (const [chain, closed] of out) {
    if (chain.length < 2) continue;
    const pn = chain.map(point);
    polys.push({ points: pn.map((x) => x[0]), normals: pn.map((x) => x[1]), closed });
  }
  return polys;
}

/**
 * Tile centres spread evenly along a polyline, at least `pitch` apart.
 * Returns { p, t, n } arrays of [x, y, z].
 */
export function resample(poly, tile, pitch) {
  let pts = poly.points, nrm = poly.normals;
  if (poly.closed) {
    pts = [...pts, pts[0]];
    nrm = [...nrm, nrm[0]];
  }
  const seg = [];
  const cum = [0];
  for (let i = 0; i + 1 < pts.length; i++) {
    const d = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1], pts[i + 1][2] - pts[i][2]);
    seg.push(d);
    cum.push(cum[i] + d);
  }
  const total = cum[cum.length - 1];
  const count = poly.closed ? Math.floor(total / pitch) : Math.floor((total + (pitch - tile)) / pitch);
  const res = { p: [], t: [], n: [] };
  if (count < 1) return res;
  const step = total / count;
  let idx = 0;
  for (let c = 0; c < count; c++) {
    const s = (c + 0.5) * step;
    while (idx + 1 < cum.length && cum[idx + 1] <= s) idx++;
    const i = Math.min(idx, seg.length - 1);
    const t = (s - cum[i]) / Math.max(seg[i], 1e-12);
    const a = pts[i], b = pts[i + 1];
    res.p.push([0, 1, 2].map((k) => a[k] + t * (b[k] - a[k])));
    const nn = [0, 1, 2].map((k) => nrm[i][k] + t * (nrm[i + 1][k] - nrm[i][k]));
    const ln = Math.max(Math.hypot(...nn), 1e-12);
    res.n.push(nn.map((x) => x / ln));
    const tt = [0, 1, 2].map((k) => b[k] - a[k]);
    const lt = Math.max(Math.hypot(...tt), 1e-12);
    res.t.push(tt.map((x) => x / lt));
  }
  return res;
}
