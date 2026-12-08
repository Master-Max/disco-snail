import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // works from any GitHub Pages sub-path
  worker: { format: "es" },
  optimizeDeps: { exclude: ["manifold-3d"] },
  build: { target: "es2022", chunkSizeWarningLimit: 1000 },
});
