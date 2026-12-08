// Same checks as tests/test_disco_snail.py, against the browser port.
import assert from "node:assert/strict";
import { test } from "node:test";
import Module from "manifold-3d";
import { parseSTL, tilesCSV, toSTL } from "../src/core/export.js";
import { surfaceDistance } from "../src/core/geodesic.js";
import { curvatures, isWatertight, signedVolume } from "../src/core/geometry.js";
import { cleanMesh } from "../src/core/mesh.js";
import { run } from "../src/core/pipeline.js";
import { minRadius } from "../src/core/smooth.js";
import { count, removeOverlaps } from "../src/core/tiles.js";
import { makeSnail } from "../src/snail.js";

const wasm = await Module();
wasm.setup();

function icosphere(subdivisions, radius) {
  const t = (1 + Math.sqrt(5)) / 2;
  let V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
  let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
    [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let s = 0; s < subdivisions; s++) {
    const mids = new Map();
    const mid = (a, b) => {
      const k = Math.min(a, b) + "_" + Math.max(a, b);
      if (!mids.has(k)) { mids.set(k, V.length); V.push(V[a].map((x, i) => (x + V[b][i]) / 2)); }
      return mids.get(k);
    };
    F = F.flatMap(([a, b, c]) => {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      return [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]];
    });
  }
  V = V.map((p) => { const l = Math.hypot(...p); return p.map((x) => (x * radius) / l); });
  return cleanMesh(Float64Array.from(V.flat()), Int32Array.from(F.flat()));
}

const box = () => cleanMesh(
  Float64Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1]),
  Int32Array.from([0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5]),
);

// Weld an STL by exact vertex position, as a slicer does, and check every edge has two faces.
function stlIsWatertight(bytes) {
  const P = parseSTL(bytes);
  const ids = new Map();
  const F = [];
  for (let i = 0; i < P.length; i += 3) {
    const k = `${P[i]},${P[i + 1]},${P[i + 2]}`;
    if (!ids.has(k)) ids.set(k, ids.size);
    F.push(ids.get(k));
  }
  return isWatertight(Int32Array.from(F), ids.size);
}

const sphere = icosphere(4, 60);
const median = (a) => { const s = Array.from(a).sort((x, y) => x - y); return s[s.length >> 1]; };
const near = (a, b, rel) => assert.ok(Math.abs(a - b) <= rel * Math.abs(b), `${a} vs ${b}`);

test("min radius", () => near(minRadius(10, 0.5), 50, 1e-12));

test("sphere curvature", () => {
  const { H, K, kmax } = curvatures(sphere.V, sphere.F);
  near(median(H), 1 / 60, 0.02);
  near(median(K), 1 / 3600, 0.03);
  near(median(kmax), 1 / 60, 0.03);
});

test("surface distance matches great circle", () => {
  const { V, F } = sphere;
  let src = 0;
  for (let i = 0; i < V.length / 3; i++) if (V[3 * i + 2] < V[3 * src + 2]) src = i;
  const phi = surfaceDistance(V, F, [src]);
  let worst = 0;
  for (let i = 0; i < V.length / 3; i++) {
    const c = (V[3 * i] * V[3 * src] + V[3 * i + 1] * V[3 * src + 1] + V[3 * i + 2] * V[3 * src + 2]) / 3600;
    worst = Math.max(worst, Math.abs(phi[i] - 60 * Math.acos(Math.max(-1, Math.min(1, c)))));
  }
  assert.ok(worst < 0.02 * 60 * Math.PI, `worst error ${worst}`);
});

test("sphere end to end", () => {
  const { base, tiles, report } = run(sphere, {}, { wasm });
  const ideal = (4 * Math.PI * 3600) / 121;
  assert.ok(report.tiles.count > 0.6 * ideal && report.tiles.count <= ideal, `${report.tiles.count}`);
  assert.equal(report.tiles.not_flat_enough, 0);
  assert.ok(report.watertight);
  assert.ok(isWatertight(base.F, base.V.length / 3) && signedVolume(base.V, base.F) > 0);
  assert.equal(tilesCSV(tiles).trim().split("\n").length, count(tiles) + 1);
  assert.ok(stlIsWatertight(toSTL(base)));
});

test("tiles do not overlap", () => {
  const { tiles } = run(sphere, { pads: false }, { wasm });
  assert.equal(count(removeOverlaps(tiles, 10, 1)), count(tiles));
});

test("scaling and sharp edges", () => {
  const { report } = run(box(), { size: 120, pads: false }, { wasm });
  near(Math.max(...report.size_mm), 120, 0.01);
  assert.ok(report.tiles.count > 50);
  assert.ok(report.suggested_scale_to_avoid_smoothing >= 1);
});

test("open mesh skips pads", () => {
  const keep = [];
  for (let f = 0; f < sphere.F.length; f += 3) {
    const z = (sphere.V[3 * sphere.F[f] + 2] + sphere.V[3 * sphere.F[f + 1] + 2] + sphere.V[3 * sphere.F[f + 2] + 2]) / 3;
    if (z > 0) keep.push(sphere.F[f], sphere.F[f + 1], sphere.F[f + 2]);
  }
  const cap = cleanMesh(sphere.V, Int32Array.from(keep));
  const { report } = run(cap, {}, { wasm });
  assert.equal(report.watertight, false);
  assert.equal(report.tiles.on_printed_pads, 0);
  assert.ok(report.tiles.count > 50);
});

test("example snail is a closed solid", () => {
  const snail = makeSnail(wasm);
  assert.ok(stlIsWatertight(toSTL(snail)));
  assert.ok(isWatertight(snail.F, snail.V.length / 3));
  near(Math.max(...[0, 1, 2].map((a) => {
    let lo = Infinity, hi = -Infinity;
    for (let i = a; i < snail.V.length; i += 3) { lo = Math.min(lo, snail.V[i]); hi = Math.max(hi, snail.V[i]); }
    return hi - lo;
  })), 157, 0.02);
});
