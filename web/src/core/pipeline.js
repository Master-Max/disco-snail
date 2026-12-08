// End-to-end: clean -> scale -> refine -> smooth -> lay tiles -> measure -> pads -> outputs.
// Mirrors disco_snail/pipeline.py so the website and the CLI agree.

import * as THREE from "three";
import { MeshBVH } from "three-mesh-bvh";
import { surfaceDistance } from "./geodesic.js";
import { adjacency, bounds, isWatertight, vertexNormals } from "./geometry.js";
import { maxEdgeLength, subdivideToSize, surfaceArea, weld } from "./mesh.js";
import { curvatureLimitedSmooth, minRadius } from "./smooth.js";
import { connectedComponents } from "./sparse.js";
import { count, fillHoles, measureFit, placeRows, removeOverlaps, subset } from "./tiles.js";

export const AXES = { x: 0, y: 1, z: 2 };

export const defaultSettings = () => ({
  tile: 10, // tile side, mm
  grout: 1, // gap between tiles, mm
  maxGap: 0.5, // largest gap under a tile the adhesive can bridge, mm
  size: null, // scale so the longest side is this many mm (null = keep)
  smooth: true,
  smoothIterations: 300,
  resolution: null, // max edge length after refining (default tile / 3)
  up: "z", // rows start at the lowest point along this axis
  tileThickness: 1, // only for the preview
  pads: true, // build a flat printed pad under every tile
  padLimit: null, // skip tiles needing a pad thicker than this (default tile / 4)
});

export function prepare(mesh, s) {
  let { V, F } = mesh;
  if (s.size) {
    const k = s.size / Math.max(...bounds(V).extents);
    V = V.map((x) => x * k);
  }
  const res = s.resolution || s.tile / 3;
  if (maxEdgeLength({ V, F }) > res) return subdivideToSize({ V, F }, res);
  return { V: Float64Array.from(V), F: Int32Array.from(F) };
}

function seeds(V, F, axis) {
  const n = V.length / 3;
  const { ncomp, labels } = connectedComponents(adjacency(F, n));
  const used = new Uint8Array(n);
  for (const v of F) used[v] = 1;
  const best = new Array(ncomp).fill(-1);
  for (let i = 0; i < n; i++) {
    if (!used[i]) continue;
    const c = labels[i];
    if (best[c] < 0 || V[3 * i + axis] < V[3 * best[c] + axis]) best[c] = i;
  }
  return best.filter((i) => i >= 0);
}

/** Nearest point on the mesh surface, via a bounding volume hierarchy. */
export function closestPointFn(V, F) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(V), 3));
  geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(F), 1));
  const bvh = new MeshBVH(geo);
  const p = new THREE.Vector3();
  const hit = { point: new THREE.Vector3() };
  return (q) => {
    p.set(q[0], q[1], q[2]);
    bvh.closestPointToPoint(p, hit);
    return [hit.point.x, hit.point.y, hit.point.z];
  };
}

/** Flat-topped blocks under the tiles, unioned into the base with Manifold. */
function addPads(wasm, base, tiles, tile, depthExtra = 1) {
  const { Manifold, Mesh } = wasm;
  const toManifold = (V, F) => {
    const mesh = new Mesh({ numProp: 3, vertProperties: Float32Array.from(V), triVerts: Uint32Array.from(F) });
    mesh.merge();
    return new Manifold(mesh);
  };
  const half = tile / 2;
  const parts = [toManifold(base.V, base.F)];
  const quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
  const boxF = quads.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]);
  for (let t = 0; t < count(tiles); t++) {
    const depth = tiles.gaps[t] + depthExtra;
    const c = tiles.centers[t], u = tiles.u[t], v = tiles.v[t], n = tiles.normals[t];
    const V = [];
    for (let k = 0; k < 8; k++) {
      const su = k & 1 ? 1 : -1, sv = k & 2 ? 1 : -1, sz = k & 4 ? 0 : -depth;
      for (let a = 0; a < 3; a++) V.push(c[a] + su * half * u[a] + sv * half * v[a] + sz * n[a]);
    }
    parts.push(toManifold(V, boxF));
  }
  const union = Manifold.union(parts);
  // collapse the slivers a boolean can leave behind, which slicers see as holes
  const result = union.simplify(1e-4);
  const out = result.getMesh();
  for (const p of [...parts, union, result]) p.delete();
  const raw = { V: Float64Array.from(out.vertProperties), F: Int32Array.from(out.triVerts) };
  const welded = weld(raw, 1e-4);
  return isWatertight(welded.F, welded.V.length / 3) ? welded : raw;
}

const pct = (x) => `${Math.round(100 * x)}%`;
const r = (x, d) => Math.round(x * 10 ** d) / 10 ** d;

/**
 * Run the whole pipeline on a cleaned mesh ({ V, F }, see cleanMesh).
 * `wasm` is an initialized manifold-3d module (needed for pads).
 * Returns { base, tiles, report }.
 */
export function run(input, settings = {}, { log = () => {}, wasm = null, progress = () => {} } = {}) {
  const s = { ...defaultSettings(), ...settings };
  const mesh = prepare(input, s);
  const n = mesh.V.length / 3;
  log(`${n} vertices, size ${bounds(mesh.V).extents.map((x) => r(x, 1)).join(" × ")} mm`);
  progress(0.1, "Smoothing");

  const R = minRadius(s.tile, s.maxGap);
  log(`Tightest bend a ${s.tile} mm tile tolerates with a ${s.maxGap} mm gap: radius ${R.toFixed(1)} mm`);

  const V0 = mesh.V;
  const F = mesh.F;
  const sm = curvatureLimitedSmooth(V0, F, R, s.tile, { maxIterations: s.smooth ? s.smoothIterations : 0 });
  const V = sm.vertices;
  let dmax = 0, dsum = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.hypot(V[3 * i] - V0[3 * i], V[3 * i + 1] - V0[3 * i + 1], V[3 * i + 2] - V0[3 * i + 2]);
    dmax = Math.max(dmax, d);
    dsum += d;
  }
  log(
    `Smoothing: ${sm.iterations} iterations, flat-enough area ${pct(sm.okFractionBefore)} → ` +
      `${pct(sm.okFractionAfter)}, moved surface up to ${dmax.toFixed(2)} mm (mean ${(dsum / n).toFixed(2)})`,
  );
  const sortedK = Array.from(sm.kmaxBefore).sort((a, b) => a - b);
  const k80 = percentile(sortedK, 80);
  const scaleNeeded = Math.max(1, k80 * R);

  progress(0.35, "Measuring surface distance");
  let base = { V, F };
  const closest = closestPointFn(V, F);
  const N = vertexNormals(V, F, n);
  const phi = surfaceDistance(V, F, seeds(V, F, AXES[s.up]));
  progress(0.55, "Laying tiles in rows");
  let main = measureFit(closest, placeRows(V, F, N, phi, s.tile, s.grout), s.tile);
  main = removeOverlaps(main, s.tile, s.grout);
  progress(0.7, "Filling gaps where rows meet");
  let tiles = fillHoles(closest, V, F, N, phi, main, s.tile, s.grout);
  const filled = count(tiles) - count(main);
  log(`${count(main)} tiles in rows, ${filled} more filling gaps where rows meet`);

  const area = surfaceArea(base);
  const padLimit = s.padLimit ?? s.tile / 4;
  let padded = 0, tooBent = 0;
  const watertightIn = isWatertight(F, n);
  if (s.pads) {
    if (!watertightIn) log("Mesh is not watertight, so no pads were added (tiles rely on glue alone).");
    else if (!wasm) log("Pads skipped: geometry engine not loaded.");
    else {
      const fits = tiles.gaps.map((g) => g <= padLimit);
      tooBent = fits.filter((x) => !x).length;
      tiles = subset(tiles, fits);
      const need = [...tiles.gaps.keys()].filter((i) => tiles.gaps[i] > 0.05);
      if (need.length) {
        progress(0.85, `Adding flat pads under ${need.length} tiles`);
        log(`Adding flat pads under ${need.length} tiles...`);
        base = addPads(wasm, base, subset(tiles, need), s.tile);
        padded = need.length;
      }
      tiles.gaps = tiles.gaps.map(() => 0); // pads make every remaining tile sit flat
    }
  }

  const bad = tiles.gaps.filter((g) => g > s.maxGap).length;
  const coverage = (count(tiles) * s.tile ** 2) / area;
  log(
    `Tiles: ${count(tiles)}, ${pct(coverage)} of surface mirrored. ` +
      `Dropped ${tooBent} where the surface bends too sharply. ` +
      (s.pads ? `${padded} sit on printed pads. ` : "") +
      `${bad} won't sit within ${s.maxGap} mm.`,
  );
  if (scaleNeeded > 1.05)
    log(`Tip: scaling the model up ${scaleNeeded.toFixed(1)}× would let most tiles sit flat without pads or smoothing.`);

  const gapsSorted = [...tiles.gaps].sort((a, b) => a - b);
  const rowSet = new Set(tiles.rows.filter((x) => x < 1000));
  const report = {
    settings: s,
    size_mm: bounds(base.V).extents.map((x) => r(x, 2)),
    watertight: isWatertight(base.F, base.V.length / 3),
    min_bend_radius_mm: r(R, 2),
    smoothing: {
      iterations: sm.iterations,
      flat_enough_area_before: r(sm.okFractionBefore, 4),
      flat_enough_area_after: r(sm.okFractionAfter, 4),
      max_displacement_mm: r(dmax, 3),
      mean_displacement_mm: r(dsum / n, 3),
    },
    suggested_scale_to_avoid_smoothing: r(scaleNeeded, 2),
    tiles: {
      count: count(tiles),
      rows: rowSet.size,
      gap_fill_tiles: filled,
      dropped_too_bent: tooBent,
      on_printed_pads: padded,
      coverage: r(coverage, 4),
      not_flat_enough: bad,
      worst_gap_mm: count(tiles) ? r(gapsSorted[gapsSorted.length - 1], 3) : null,
      median_gap_mm: count(tiles) ? r(percentile(gapsSorted, 50), 3) : null,
    },
  };
  progress(1, "Done");
  return { base, tiles, report };
}

/** Linear-interpolated percentile of a sorted array (numpy's default). */
function percentile(sorted, q) {
  const pos = ((sorted.length - 1) * q) / 100;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}
