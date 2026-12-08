// The chunky test snail from examples/make_snail.py, built with Manifold in the browser.

import { cleanMesh } from "./core/mesh.js";

export function makeSnail(wasm) {
  const { Manifold } = wasm;
  const sphere = (c, r, seg = 48) => Manifold.sphere(r, seg).translate(c);
  const made = [];
  const keep = (m) => (made.push(m), m);

  // planispiral tube whose radius grows with the coil, swept as hulls of sphere pairs
  const turns = 2.6, steps = 90;
  const parts = [];
  const pts = [], rad = [];
  for (let i = 0; i < steps; i++) {
    const th = (i / (steps - 1)) * turns * 2 * Math.PI;
    const R = 9 * 1.9 ** (th / (2 * Math.PI));
    pts.push([0, R * Math.cos(th), R * Math.sin(th)]);
    rad.push(0.62 * R);
  }
  for (let i = 0; i < steps - 1; i++)
    parts.push(keep(Manifold.hull([keep(sphere(pts[i], rad[i])), keep(sphere(pts[i + 1], rad[i + 1]))])));
  const shell = keep(keep(Manifold.union(parts)).translate([0, 10, 62]));
  const body = keep(Manifold.hull([keep(sphere([0, -55, 14], 16)), keep(sphere([0, 10, 16], 22)), keep(sphere([0, 70, 12], 12))]));
  const head = keep(Manifold.hull([keep(sphere([0, -55, 14], 16)), keep(sphere([0, -62, 34], 13))]));
  const stalks = [-1, 1].map((sx) =>
    keep(Manifold.hull([keep(sphere([sx * 6, -62, 38], 5)), keep(sphere([sx * 10, -66, 54], 5.5))])));
  const snail = keep(Manifold.union([shell, body, head, ...stalks]));
  const mesh = snail.getMesh();
  for (const m of made) m.delete();
  const out = cleanMesh(Float64Array.from(mesh.vertProperties), Int32Array.from(mesh.triVerts));
  let zmin = Infinity;
  for (let i = 2; i < out.V.length; i += 3) zmin = Math.min(zmin, out.V[i]);
  for (let i = 2; i < out.V.length; i += 3) out.V[i] -= zmin; // sit on z = 0
  return out;
}
