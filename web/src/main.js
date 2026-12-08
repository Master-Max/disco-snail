import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";

const $ = (id) => document.getElementById(id);
window.__discoStarted = true;

// ---------- viewer ----------
const view = $("view");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
view.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x121218);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 10000);
camera.position.set(250, 180, 250);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x222233, 0.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.5);
sun.position.set(1, 2, 1.5);
scene.add(sun);

// Models are usually Z-up; the viewer is Y-up. This group turns the chosen up axis to screen-up.
const world = new THREE.Group();
scene.add(world);
const layers = { original: null, base: null, tiles: null };

function resize() {
  const { clientWidth: w, clientHeight: h } = view;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

function setUp(axis) {
  world.rotation.set(0, 0, 0);
  if (axis === "z") world.rotation.x = -Math.PI / 2;
  if (axis === "x") world.rotation.z = Math.PI / 2;
}

function replace(name, obj) {
  if (layers[name]) {
    world.remove(layers[name]);
    layers[name].traverse((o) => {
      o.geometry?.dispose();
      o.material?.dispose?.();
    });
  }
  layers[name] = obj;
  if (obj) world.add(obj);
}

function frame(obj) {
  world.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(obj);
  const size = box.getSize(new THREE.Vector3()).length();
  const center = box.getCenter(new THREE.Vector3());
  controls.target.copy(center);
  const dir = new THREE.Vector3(1, 0.45, 0.35).normalize();
  camera.position.copy(center).addScaledVector(dir, size * 1.4);
  camera.near = size / 1000;
  camera.far = size * 100;
  camera.updateProjectionMatrix();
}

function meshFrom(V, F, material) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(V), 3));
  geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(F), 1));
  geo.computeVertexNormals();
  return new THREE.Mesh(geo, material);
}

function tilesFrom(tiles, size, thickness, maxGap) {
  const n = tiles.centers.length;
  const geo = new THREE.BoxGeometry(size, size, thickness);
  geo.translate(0, 0, thickness / 2);
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 1, roughness: 0.08 });
  const mesh = new THREE.InstancedMesh(geo, mat, Math.max(n, 1));
  mesh.count = n;
  const m = new THREE.Matrix4();
  const red = new THREE.Color(0xe62828), silver = new THREE.Color(0xe8ecf4);
  for (let i = 0; i < n; i++) {
    const [u, v, w, c] = [tiles.u[i], tiles.v[i], tiles.normals[i], tiles.centers[i]];
    m.set(u[0], v[0], w[0], c[0], u[1], v[1], w[1], c[1], u[2], v[2], w[2], c[2], 0, 0, 0, 1);
    mesh.setMatrixAt(i, m);
    mesh.setColorAt(i, tiles.gaps[i] > maxGap ? red : silver);
  }
  return mesh;
}

// ---------- loading ----------
let model = null; // { name, positions: Float32Array, indices: Uint32Array | null }
let result = null;

function geometryToArrays(root) {
  root.updateMatrixWorld(true);
  const pos = [], idx = [];
  let offset = 0;
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry?.attributes?.position) return;
    const g = o.geometry;
    const p = g.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i).applyMatrix4(o.matrixWorld);
      pos.push(v.x, v.y, v.z);
    }
    if (g.index) for (let i = 0; i < g.index.count; i++) idx.push(g.index.getX(i) + offset);
    else for (let i = 0; i < p.count; i++) idx.push(i + offset);
    offset += p.count;
  });
  if (!idx.length) throw new Error("No triangle mesh found in this file.");
  return { positions: Float32Array.from(pos), indices: Uint32Array.from(idx) };
}

async function parseFile(file) {
  const ext = file.name.split(".").pop().toLowerCase();
  const buf = await file.arrayBuffer();
  if (ext === "stl") return geometryToArrays(new THREE.Mesh(new STLLoader().parse(buf)));
  if (ext === "ply") return geometryToArrays(new THREE.Mesh(new PLYLoader().parse(buf)));
  if (ext === "obj") return geometryToArrays(new OBJLoader().parse(new TextDecoder().decode(buf)));
  if (ext === "glb" || ext === "gltf") {
    const gltf = await new GLTFLoader().parseAsync(buf, "");
    return geometryToArrays(gltf.scene);
  }
  throw new Error(`Can't read .${ext} files. Use STL, OBJ, PLY, GLB or glTF.`);
}

function showModel(name, positions, indices) {
  model = { name, positions, indices };
  result = null;
  $("results").hidden = true;
  replace("base", null);
  replace("tiles", null);
  const mat = new THREE.MeshStandardMaterial({ color: 0x8a8aa0, roughness: 0.6, metalness: 0.05 });
  replace("original", meshFrom(positions, indices ?? [...positions.keys()].filter((i) => i < positions.length / 3), mat));
  layers.original.visible = true;
  $("show-original").checked = true;
  setUp(settings().up);
  frame(layers.original);
  const box = new THREE.Box3().setFromBufferAttribute(new THREE.BufferAttribute(positions, 3));
  const s = box.getSize(new THREE.Vector3());
  $("model-info").textContent =
    `${name}: ${((indices?.length ?? positions.length / 3) / 3).toLocaleString()} triangles, ` +
    `${s.x.toFixed(1)} × ${s.y.toFixed(1)} × ${s.z.toFixed(1)} mm`;
  $("run").disabled = false;
  $("hint").textContent = "Pick your settings, then press “Make it disco”. Drag to orbit, scroll to zoom.";
}

async function loadFile(file) {
  if (!file) return;
  try {
    $("model-info").textContent = `Reading ${file.name}…`;
    const { positions, indices } = await parseFile(file);
    showModel(file.name.replace(/\.[^.]+$/, ""), positions, indices);
  } catch (err) {
    $("model-info").innerHTML = `<span class="error">${err.message}</span>`;
  }
}

$("file").addEventListener("change", (e) => loadFile(e.target.files[0]));
const drop = $("drop");
for (const ev of ["dragenter", "dragover"]) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const ev of ["dragleave", "drop"]) drop.addEventListener(ev, () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); loadFile(e.dataTransfer.files[0]); });
view.addEventListener("dragover", (e) => e.preventDefault());
view.addEventListener("drop", (e) => { e.preventDefault(); loadFile(e.dataTransfer.files[0]); });

// ---------- settings ----------
function settings() {
  const f = $("settings").elements;
  const num = (name) => (f[name].value === "" ? null : Number(f[name].value));
  return {
    tile: num("tile"), grout: num("grout"), maxGap: num("maxGap"), size: num("size"), up: f.up.value,
    smooth: f.smooth.checked, pads: f.pads.checked, padLimit: num("padLimit"), resolution: num("resolution"),
    smoothIterations: num("smoothIterations") ?? 300,
  };
}
$("settings").elements.up.addEventListener("change", (e) => {
  setUp(e.target.value);
  const shown = layers.base ?? layers.original;
  if (shown) frame(shown);
});

// ---------- worker ----------
let worker = null;
function startWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => handlers[data.type]?.(data);
  worker.onerror = (e) => handlers.error({ text: e.message || "The worker crashed." });
}
const handlers = {
  log: ({ text }) => { $("log").textContent += text + "\n"; },
  progress: ({ value, label }) => {
    $("bar").style.width = `${Math.round(value * 100)}%`;
    $("stage").textContent = label + "…";
  },
  model: ({ name, positions, indices }) => showModel(name, Float32Array.from(positions), Uint32Array.from(indices)),
  error: ({ text }) => {
    busy(false);
    $("status").hidden = false;
    $("stage").innerHTML = `<span class="error">Something went wrong: ${text}</span>`;
    // the worker may be in a bad state; start a fresh one for the next run
    worker.terminate();
    startWorker();
  },
  result: (data) => {
    busy(false);
    $("status").hidden = true;
    result = { ...data, name: model.name, settings: settings() };
    const s = result.settings;
    replace("base", meshFrom(data.V, data.F,
      new THREE.MeshStandardMaterial({ color: 0x2a2a33, roughness: 0.55, metalness: 0.1 })));
    replace("tiles", tilesFrom(data.tiles, s.tile, 1, s.maxGap));
    layers.tiles.visible = $("show-tiles").checked;
    layers.original.visible = $("show-original").checked = false;
    showStats(data.report);
    $("hint").textContent = "Grey is what you print; silver tiles show where each mirror goes. Red tiles won't sit flat.";
  },
};
startWorker();

function busy(on) {
  $("run").disabled = on || !model;
  $("example").disabled = on;
  $("file").disabled = on;
  $("run").textContent = on ? "Working…" : "Make it disco";
}

$("settings").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!model) return;
  busy(true);
  $("status").hidden = false;
  $("log").textContent = "";
  handlers.progress({ value: 0.01, label: "Starting" });
  worker.postMessage({ type: "run", name: model.name, positions: model.positions, indices: model.indices, settings: settings() });
});
$("example").addEventListener("click", () => {
  $("model-info").textContent = "Building the example snail…";
  worker.postMessage({ type: "snail" });
});
$("show-tiles").addEventListener("change", (e) => layers.tiles && (layers.tiles.visible = e.target.checked));
$("show-original").addEventListener("change", (e) => layers.original && (layers.original.visible = e.target.checked));

// ---------- results ----------
function showStats(r) {
  const t = r.tiles;
  const rows = [
    ["Tiles", t.count.toLocaleString()],
    ["Surface mirrored", `${Math.round(t.coverage * 100)}%`],
    ["On printed pads", t.on_printed_pads],
    ["Left out (too bent)", t.dropped_too_bent],
    ["Won't sit flat", t.not_flat_enough],
    ["Print size", r.size_mm.map((x) => x.toFixed(1)).join(" × ") + " mm"],
    ["Watertight", r.watertight ? "yes" : "no"],
    ["Smoothing moved", `up to ${r.smoothing.max_displacement_mm} mm`],
  ];
  $("stats").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  if (r.suggested_scale_to_avoid_smoothing > 1.05)
    $("stats").innerHTML += `<p class="tip">Tip: scaling the model up ${r.suggested_scale_to_avoid_smoothing.toFixed(1)}× ` +
      `would let most tiles sit flat without pads or smoothing.</p>`;
  $("results").hidden = false;
}

function download(data, filename, type) {
  const url = URL.createObjectURL(new Blob([data], { type }));
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("dl-stl").addEventListener("click", () => download(result.stl, `${result.name}_base.stl`, "model/stl"));
$("dl-csv").addEventListener("click", () => download(result.csv, `${result.name}_tiles.csv`, "text/csv"));
$("dl-json").addEventListener("click", () =>
  download(JSON.stringify({ input: result.name, ...result.report }, null, 2), `${result.name}_report.json`, "application/json"));
$("dl-glb").addEventListener("click", async () => {
  const group = new THREE.Group();
  group.add(layers.base.clone());
  if (layers.tiles) group.add(layers.tiles.clone());
  const glb = await new GLTFExporter().parseAsync(group, { binary: true });
  download(glb, `${result.name}_preview.glb`, "model/gltf-binary");
});
