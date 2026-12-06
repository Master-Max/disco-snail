"""Lay square mirror tiles in rows over a surface and measure how well each sits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .contours import level_set, resample


@dataclass
class Tiles:
    centers: np.ndarray  # (n, 3) centre of the tile's back face, on the surface
    normals: np.ndarray  # (n, 3)
    u: np.ndarray  # (n, 3) along the row
    v: np.ndarray  # (n, 3) across rows
    rows: np.ndarray  # (n,) row index
    gaps: np.ndarray  # (n,) worst gap between tile and surface (same units as mesh)

    def __len__(self):
        return len(self.centers)

    def subset(self, keep):
        return Tiles(*(getattr(self, f)[keep] for f in ("centers", "normals", "u", "v", "rows", "gaps")))


def place_rows(V, F, N, phi, tile: float, grout: float, offset: float = 0.0) -> Tiles:
    """Rows of tiles along level sets of `phi` (a distance field), `tile + grout` apart.

    `offset` (a fraction of the pitch) shifts the rows; used to make fill-in candidates.
    """
    pitch = tile + grout
    finite = np.isfinite(phi)
    top = phi[finite].max()
    C, NN, U, R = [], [], [], []
    k = 0
    while (k + 0.5 + offset) * pitch < top:
        level = (k + 0.5 + offset) * pitch
        for poly in level_set(V, F, N, np.where(finite, phi, -1.0), level):
            p, t, n = resample(poly, tile, pitch)
            if len(p) == 0:
                continue
            t = t - np.einsum("ij,ij->i", t, n)[:, None] * n
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
            C.append(p), NN.append(n), U.append(t), R.append(np.full(len(p), k))
        k += 1
    if not C:
        z = np.empty((0, 3))
        return Tiles(z, z, z, z, np.empty(0, int), np.empty(0))
    C, NN, U, R = map(np.concatenate, (C, NN, U, R))
    Vv = np.cross(NN, U)
    return Tiles(C, NN, U, Vv, R, np.zeros(len(C)))


def concat(a: Tiles, b: Tiles) -> Tiles:
    return Tiles(*(np.concatenate([getattr(a, f), getattr(b, f)])
                   for f in ("centers", "normals", "u", "v", "rows", "gaps")))


def measure_fit(mesh: trimesh.Trimesh, tiles: Tiles, tile: float, samples: int = 5) -> Tiles:
    """Settle each rigid flat tile onto the surface and measure the worst gap under it.

    The tile takes the orientation of the best-fit plane through the surface under it,
    and is pushed out until no part of the surface pokes through. `gaps` is then the
    largest distance between the tile's back and the surface (what glue, or a printed
    pad, has to fill). The tile frame is updated to that resting pose.
    """
    if len(tiles) == 0:
        return tiles
    g = (np.linspace(-0.5, 0.5, samples)) * tile
    gu, gv = np.meshgrid(g, g)
    gu, gv = gu.ravel(), gv.ravel()
    pts = (
        tiles.centers[:, None, :]
        + gu[None, :, None] * tiles.u[:, None, :]
        + gv[None, :, None] * tiles.v[:, None, :]
    )
    q, _, _ = trimesh.proximity.closest_point(mesh, pts.reshape(-1, 3))
    q = q.reshape(pts.shape)
    h = np.einsum("tsk,tk->ts", q - tiles.centers[:, None, :], tiles.normals)
    A = np.column_stack([gu, gv, np.ones_like(gu)])
    coef, *_ = np.linalg.lstsq(A, h.T, rcond=None)  # (3, n): slope_u, slope_v, offset
    res = h - (A @ coef).T
    top = res.max(axis=1)

    n = tiles.normals - coef[0][:, None] * tiles.u - coef[1][:, None] * tiles.v
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    u = tiles.u - np.einsum("ij,ij->i", tiles.u, n)[:, None] * n
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    centers = tiles.centers + (coef[2] + top)[:, None] * tiles.normals
    return Tiles(centers, n, u, np.cross(n, u), tiles.rows, top - res.min(axis=1))


def pad_boxes(tiles: Tiles, tile: float, depth_extra: float = 1.0) -> list[trimesh.Trimesh]:
    """One flat-topped block per tile: top face = the tile's resting plane, reaching
    down into the body so the printed surface is exactly flat under the tile."""
    boxes = []
    for i in range(len(tiles)):
        depth = tiles.gaps[i] + depth_extra
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = tiles.u[i], tiles.v[i], tiles.normals[i]
        T[:3, 3] = tiles.centers[i] - 0.5 * depth * tiles.normals[i]
        boxes.append(trimesh.creation.box(extents=(tile, tile, depth), transform=T))
    return boxes


def _corners2d(c, u, v, half, origin, eu, ev):
    pts = np.array([c + su * half * u + sv * half * v for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    d = pts - origin
    return np.column_stack([d @ eu, d @ ev])


def _overlap2d(P, Q, eps):
    for poly in (P, Q):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-e[1], e[0]])
            axis /= max(np.linalg.norm(axis), 1e-12)
            a, b = P @ axis, Q @ axis
            if a.max() <= b.min() + eps or b.max() <= a.min() + eps:
                return False
    return True


def remove_overlaps(tiles: Tiles, tile: float, grout: float, priority=None) -> Tiles:
    """Greedily drop tiles that collide, keeping the higher-priority, better-fitting one.

    Collisions happen where rows merge or split (e.g. where a limb joins the body, or
    where rows coming round both sides of a shape meet).
    """
    if len(tiles) < 2:
        return tiles
    half = tile / 2.0
    tree = cKDTree(tiles.centers)
    pairs = tree.query_pairs(tile * np.sqrt(2.0) + grout, output_type="ndarray")
    conflicts: dict[int, list[int]] = {}
    for i, j in pairs:
        ci, cj = tiles.centers[i], tiles.centers[j]
        ni = tiles.normals[i]
        if abs(np.dot(cj - ci, ni)) > half and np.dot(ni, tiles.normals[j]) < 0.5:
            continue  # tiles on different sheets of a thin part
        # Rows are spaced by tile + grout, so only real tile-on-tile overlap counts here;
        # corners of neighbouring rows may pinch the grout line where rows curve tightly.
        P = _corners2d(ci, tiles.u[i], tiles.v[i], half, ci, tiles.u[i], tiles.v[i])
        Q = _corners2d(cj, tiles.u[j], tiles.v[j], half, ci, tiles.u[i], tiles.v[i])
        if _overlap2d(P, Q, eps=0.0):
            conflicts.setdefault(i, []).append(j)
            conflicts.setdefault(j, []).append(i)
    prio = np.zeros(len(tiles)) if priority is None else priority
    order = np.lexsort((tiles.rows, tiles.gaps, prio))
    keep = np.zeros(len(tiles), dtype=bool)
    for i in order:
        if not any(keep[j] for j in conflicts.get(i, ())):
            keep[i] = True
    return tiles.subset(keep)


def tiles_mesh(tiles: Tiles, tile: float, thickness: float, max_gap: float) -> trimesh.Trimesh:
    """Thin boxes for previewing the layout. Tiles that won't sit flat are red."""
    n = len(tiles)
    half = tile / 2.0
    signs = np.array([[sx, sy, sz] for sz in (0, 1) for sy in (-1, 1) for sx in (-1, 1)], float)
    verts = (
        tiles.centers[:, None, :]
        + (signs[None, :, 0:1] * half) * tiles.u[:, None, :]
        + (signs[None, :, 1:2] * half) * tiles.v[:, None, :]
        + (signs[None, :, 2:3] * thickness) * tiles.normals[:, None, :]
    ).reshape(-1, 3)
    box = trimesh.creation.box(extents=(2, 2, 2))
    # map unit box corners (+-1) onto our ordering
    bv = box.vertices
    lookup = {(int(x), int(y), int(z)): k for k, (x, y, z) in enumerate(
        [(sx, sy, -1 if sz == 0 else 1) for sz in (0, 1) for sy in (-1, 1) for sx in (-1, 1)])}
    remap = np.array([lookup[tuple(int(c) for c in np.sign(p))] for p in bv])
    bf = remap[box.faces]
    faces = (bf[None, :, :] + 8 * np.arange(n)[:, None, None]).reshape(-1, 3)
    m = trimesh.Trimesh(verts, faces, process=False)
    good = np.array([205, 210, 220, 255], np.uint8)
    bad = np.array([230, 40, 40, 255], np.uint8)
    col = np.where((tiles.gaps <= max_gap)[:, None], good, bad)
    m.visual.face_colors = np.repeat(col, 12, axis=0)
    return m


def _vertex_row_dirs(V, F, N, phi):
    """Unit tangent along the rows (perpendicular to grad phi) at every vertex."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    dbl = np.maximum(np.linalg.norm(fn, axis=1), 1e-300)
    nrm = fn / dbl[:, None]
    g = np.zeros((len(F), 3))
    for k in range(3):
        g += phi[F[:, k]][:, None] * np.cross(nrm, V[F[:, (k + 2) % 3]] - V[F[:, (k + 1) % 3]])
    g /= dbl[:, None]
    G = np.zeros_like(V)
    for k in range(3):
        np.add.at(G, F[:, k], g * dbl[:, None])
    d = np.cross(N, G)
    bad = np.linalg.norm(d, axis=1) < 1e-9
    if bad.any():  # no gradient: pick any tangent
        alt = np.where(np.abs(N[bad, 0:1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
        d[bad] = np.cross(N[bad], alt)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def fill_holes(mesh, V, F, N, phi, tiles: Tiles, tile: float, grout: float, rounds: int = 3) -> Tiles:
    """Greedily drop extra tiles into uncovered patches (where rows meet or split).

    Candidates sit on a grid of surface points a third of a tile apart that are not
    under any tile yet, oriented to follow the rows; each round keeps those that
    collide with nothing already placed.
    """
    finite = np.isfinite(phi)
    rows_dir = _vertex_row_dirs(V, F, N, np.where(finite, phi, 0.0))
    # thin the vertices to one per (tile/3)^3 cell
    cell = np.floor(V / (tile / 3.0)).astype(np.int64)
    _, first = np.unique(cell, axis=0, return_index=True)
    cand = np.sort(first)
    for r in range(rounds):
        if len(tiles):
            d, _ = cKDTree(tiles.centers).query(V[cand])
            cand = cand[d > 0.6 * tile]
        if len(cand) == 0:
            break
        # prefer candidates far from existing tiles: they leave the most room
        n, u = N[cand], rows_dir[cand]
        new = Tiles(V[cand].copy(), n, u, np.cross(n, u), np.full(len(cand), 10_000 + r), np.zeros(len(cand)))
        new = measure_fit(mesh, new, tile)
        prio = np.r_[np.zeros(len(tiles)), np.ones(len(new))]
        merged = concat(tiles, new) if len(tiles) else new
        tiles = remove_overlaps(merged, tile, grout, priority=prio if len(tiles) else None)
    return tiles
