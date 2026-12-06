"""End-to-end: load -> scale -> refine -> smooth -> lay tiles -> measure -> export."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import trimesh

from .geodesic import surface_distance
from .geometry import adjacency, vertex_normals
from .smooth import curvature_limited_smooth, min_radius
from .tiles import fill_holes, measure_fit, pad_boxes, place_rows, remove_overlaps, tiles_mesh

AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class Settings:
    tile: float = 10.0  # tile side, mm
    grout: float = 1.0  # gap between tiles, mm
    max_gap: float = 0.5  # largest gap under a tile the adhesive can bridge, mm
    size: float | None = None  # scale so the longest side is this many mm (None = keep)
    smooth: bool = True
    smooth_iterations: int = 300
    resolution: float | None = None  # max edge length after refining (default tile / 3)
    up: str = "z"  # rows start at the lowest point along this axis, like a hanging disco ball
    tile_thickness: float = 1.0  # only for the preview mesh
    pads: bool = True  # build a flat printed pad under every tile
    pad_limit: float | None = None  # skip tiles needing a pad thicker than this (default tile / 4)


def load_mesh(path) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"No triangle mesh found in {path}")
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh)
    return mesh


def prepare(mesh: trimesh.Trimesh, s: Settings) -> trimesh.Trimesh:
    mesh = mesh.copy()
    if s.size:
        mesh.apply_scale(s.size / mesh.extents.max())
    res = s.resolution or s.tile / 3.0
    if mesh.edges_unique_length.max() > res:
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=res, max_iter=20)
        mesh = trimesh.Trimesh(v, f, process=True)
    return mesh


def _seeds(V, F, up_axis, highest=False):
    n = len(V)
    ncomp, labels = sp.csgraph.connected_components(adjacency(F, n), directed=False)
    used = np.zeros(n, bool)
    used[F.ravel()] = True
    seeds = []
    for c in range(ncomp):
        idx = np.flatnonzero((labels == c) & used)
        if len(idx):
            h = V[idx, up_axis]
            seeds.append(idx[np.argmax(h) if highest else np.argmin(h)])
    return np.array(seeds)


def run(input_path, out_dir, settings: Settings | None = None, log=print) -> dict:
    s = settings or Settings()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem

    log(f"Loading {input_path}")
    original = load_mesh(input_path)
    mesh = prepare(original, s)
    log(f"  {len(mesh.vertices)} vertices, size {np.round(mesh.extents, 1).tolist()} mm")

    R = min_radius(s.tile, s.max_gap)
    log(f"Tightest bend a {s.tile:g} mm tile tolerates with a {s.max_gap:g} mm gap: radius {R:.1f} mm")

    V0 = mesh.vertices.copy()
    F = mesh.faces
    sm = curvature_limited_smooth(V0, F, R, s.tile, max_iterations=s.smooth_iterations if s.smooth else 0)
    V = sm.vertices
    disp = np.linalg.norm(V - V0, axis=1)
    base = trimesh.Trimesh(V, F, process=False)
    log(
        f"Smoothing: {sm.iterations} iterations, flat-enough area "
        f"{sm.ok_fraction_before:.0%} -> {sm.ok_fraction_after:.0%}, "
        f"moved surface up to {disp.max():.2f} mm (mean {disp.mean():.2f})"
    )

    k80 = float(np.percentile(sm.kmax_before, 80))
    scale_needed = max(1.0, k80 * R)

    N = vertex_normals(V, F)
    phi = surface_distance(V, F, _seeds(V, F, AXES[s.up]))
    main = measure_fit(base, place_rows(V, F, N, phi, s.tile, s.grout), s.tile)
    main = remove_overlaps(main, s.tile, s.grout)
    # Where rows coming round different sides of the model meet, rows spread apart or
    # collide and leave holes; drop extra tiles into them.
    tiles = fill_holes(base, V, F, N, phi, main, s.tile, s.grout)
    filled = len(tiles) - len(main)
    log(f"  {len(main)} tiles in rows, {filled} more filling gaps where rows meet")

    surface_area = base.area
    pad_limit = s.pad_limit if s.pad_limit is not None else s.tile / 4.0
    padded = 0
    too_bent = 0
    if s.pads:
        if not base.is_watertight:
            log("  Mesh is not watertight, so no pads were added (tiles rely on glue alone).")
        else:
            fits = tiles.gaps <= pad_limit
            too_bent = int((~fits).sum())
            tiles = tiles.subset(fits)
            need = np.flatnonzero(tiles.gaps > 0.05)
            if len(need):
                log(f"  Adding flat pads under {len(need)} tiles...")
                base = trimesh.boolean.union([base] + pad_boxes(tiles.subset(need), s.tile), engine="manifold")
                padded = len(need)
            tiles.gaps = np.zeros(len(tiles))  # pads make every remaining tile sit flat

    bad = int((tiles.gaps > s.max_gap).sum())
    coverage = len(tiles) * s.tile**2 / surface_area
    log(
        f"Tiles: {len(tiles)}, {coverage:.0%} of surface mirrored. "
        f"Dropped {too_bent} where the surface bends too sharply. "
        + (f"{padded} sit on printed pads. " if s.pads else "")
        + f"{bad} won't sit within {s.max_gap:g} mm."
    )

    # outputs
    base_path = out_dir / f"{stem}_base.stl"
    base.export(base_path)
    preview = trimesh.Scene()
    base_vis = base.copy()
    base_vis.visual.face_colors = [40, 40, 48, 255]
    preview.add_geometry(base_vis, geom_name="base")
    if len(tiles):
        preview.add_geometry(tiles_mesh(tiles, s.tile, s.tile_thickness, s.max_gap), geom_name="tiles")
    preview_path = out_dir / f"{stem}_preview.glb"
    preview.export(preview_path)

    csv_path = out_dir / f"{stem}_tiles.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "row", "x", "y", "z", "nx", "ny", "nz", "ux", "uy", "uz", "gap_mm"])
        for i in range(len(tiles)):
            w.writerow(
                [i, int(tiles.rows[i])]
                + np.round(tiles.centers[i], 3).tolist()
                + np.round(tiles.normals[i], 4).tolist()
                + np.round(tiles.u[i], 4).tolist()
                + [round(float(tiles.gaps[i]), 3)]
            )

    report = {
        "input": str(input_path),
        "settings": asdict(s),
        "size_mm": np.round(base.extents, 2).tolist(),
        "watertight": bool(base.is_watertight),
        "min_bend_radius_mm": round(R, 2),
        "smoothing": {
            "iterations": sm.iterations,
            "flat_enough_area_before": round(sm.ok_fraction_before, 4),
            "flat_enough_area_after": round(sm.ok_fraction_after, 4),
            "max_displacement_mm": round(float(disp.max()), 3),
            "mean_displacement_mm": round(float(disp.mean()), 3),
        },
        "suggested_scale_to_avoid_smoothing": round(scale_needed, 2),
        "tiles": {
            "count": len(tiles),
            "rows": int(len(np.unique(tiles.rows[tiles.rows < 1000]))),
            "gap_fill_tiles": filled,
            "dropped_too_bent": too_bent,
            "on_printed_pads": padded,
            "coverage": round(coverage, 4),
            "not_flat_enough": bad,
            "worst_gap_mm": round(float(tiles.gaps.max()), 3) if len(tiles) else None,
            "median_gap_mm": round(float(np.median(tiles.gaps)), 3) if len(tiles) else None,
        },
        "files": {
            "base_stl": str(base_path),
            "preview_glb": str(preview_path),
            "tiles_csv": str(csv_path),
        },
    }
    report_path = out_dir / f"{stem}_report.json"
    report["files"]["report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2))
    if scale_needed > 1.05:
        log(f"Tip: scaling the model up {scale_needed:.1f}x would let most tiles sit flat without pads or smoothing.")
    log(f"Wrote {base_path}, {preview_path}, {csv_path}, {report_path}")
    return report
