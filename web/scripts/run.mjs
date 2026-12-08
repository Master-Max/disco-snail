// Run the browser pipeline from the command line, for checking it against the CLI:
//   node scripts/run.mjs model.stl [out_base.stl]
import { readFileSync, writeFileSync } from "node:fs";
import Module from "manifold-3d";
import { parseSTL, toSTL } from "../src/core/export.js";
import { cleanMesh } from "../src/core/mesh.js";
import { run } from "../src/core/pipeline.js";

const wasm = await Module();
wasm.setup();
const t0 = performance.now();
const mesh = cleanMesh(parseSTL(readFileSync(process.argv[2])));
const out = run(mesh, {}, { wasm, log: (m) => console.log(`[${((performance.now() - t0) / 1000).toFixed(1)}s] ${m}`) });
console.log(JSON.stringify(out.report, null, 2));
if (process.argv[3]) writeFileSync(process.argv[3], toSTL(out.base));
