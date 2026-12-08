// Output files: binary STL, tile CSV.

import { count } from "./tiles.js";

export function toSTL({ V, F }) {
  const m = F.length / 3;
  const buf = new ArrayBuffer(84 + 50 * m);
  const dv = new DataView(buf);
  const header = "disco-snail base, units mm";
  for (let i = 0; i < header.length; i++) dv.setUint8(i, header.charCodeAt(i));
  dv.setUint32(80, m, true);
  let o = 84;
  for (let f = 0; f < m; f++) {
    const a = 3 * F[3 * f], b = 3 * F[3 * f + 1], c = 3 * F[3 * f + 2];
    const ux = V[b] - V[a], uy = V[b + 1] - V[a + 1], uz = V[b + 2] - V[a + 2];
    const vx = V[c] - V[a], vy = V[c + 1] - V[a + 1], vz = V[c + 2] - V[a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    for (const x of [nx / l, ny / l, nz / l]) { dv.setFloat32(o, x, true); o += 4; }
    for (const i of [a, b, c]) for (let k = 0; k < 3; k++) { dv.setFloat32(o, V[i + k], true); o += 4; }
    o += 2;
  }
  return new Uint8Array(buf);
}

export function parseSTL(buffer) {
  const bytes = new Uint8Array(buffer);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const m = bytes.length >= 84 ? dv.getUint32(80, true) : 0;
  if (bytes.length === 84 + 50 * m) {
    const P = new Float64Array(9 * m);
    for (let f = 0; f < m; f++)
      for (let k = 0; k < 9; k++) P[9 * f + k] = dv.getFloat32(84 + 50 * f + 12 + 4 * k, true);
    return P;
  }
  const text = new TextDecoder().decode(bytes);
  const nums = [...text.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/g)].flatMap((x) => [+x[1], +x[2], +x[3]]);
  return Float64Array.from(nums);
}

export function tilesCSV(tiles) {
  const f = (x, d) => (Math.round(x * 10 ** d) / 10 ** d).toString();
  const lines = ["id,row,x,y,z,nx,ny,nz,ux,uy,uz,gap_mm"];
  for (let i = 0; i < count(tiles); i++)
    lines.push([
      i, tiles.rows[i],
      ...tiles.centers[i].map((x) => f(x, 3)),
      ...tiles.normals[i].map((x) => f(x, 4)),
      ...tiles.u[i].map((x) => f(x, 4)),
      f(tiles.gaps[i], 3),
    ].join(","));
  return lines.join("\n") + "\n";
}
