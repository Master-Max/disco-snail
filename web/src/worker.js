// Runs the pipeline off the main thread so the page stays responsive.
import Module from "manifold-3d";
import wasmUrl from "manifold-3d/manifold.wasm?url";
import { tilesCSV, toSTL } from "./core/export.js";
import { cleanMesh } from "./core/mesh.js";
import { run } from "./core/pipeline.js";
import { makeSnail } from "./snail.js";

const ready = Module({ locateFile: () => wasmUrl }).then((wasm) => {
  wasm.setup();
  return wasm;
});

self.onmessage = async ({ data }) => {
  const log = (text) => self.postMessage({ type: "log", text });
  const progress = (value, label) => self.postMessage({ type: "progress", value, label });
  try {
    const wasm = await ready;
    if (data.type === "snail") {
      const { V, F } = makeSnail(wasm);
      self.postMessage({ type: "model", name: "snail", positions: V, indices: F }, [V.buffer, F.buffer]);
      return;
    }
    if (data.type === "run") {
      progress(0.02, "Cleaning up the mesh");
      const t0 = performance.now();
      const mesh = cleanMesh(data.positions, data.indices);
      log(`Loaded ${data.name}: ${mesh.F.length / 3} triangles`);
      const { base, tiles, report } = run(mesh, data.settings, { wasm, log, progress });
      log(`Finished in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
      const stl = toSTL(base);
      const V = Float32Array.from(base.V);
      const F = Uint32Array.from(base.F);
      self.postMessage(
        { type: "result", V, F, tiles, report, stl, csv: tilesCSV(tiles) },
        [V.buffer, F.buffer, stl.buffer],
      );
    }
  } catch (err) {
    self.postMessage({ type: "error", text: err?.message ?? String(err) });
  }
};
