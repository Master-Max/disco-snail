"""Curvature-limited smoothing.

A flat square tile of diagonal d resting on a surface bent with radius R leaves a
gap of roughly s = d^2 / (8 R) under its corners (convex) or its centre (concave).
Given the gap the adhesive can bridge, that sets a minimum bend radius. We smooth
only the regions that are bent tighter than that, using Taubin's volume-preserving
lambda/mu smoothing so the model does not shrink.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .geometry import adjacency, boundary_vertices, curvatures


def min_radius(tile: float, max_gap: float) -> float:
    """Tightest bend radius a square tile of side `tile` tolerates with `max_gap` under it."""
    d = tile * np.sqrt(2.0)
    return d * d / (8.0 * max_gap)


@dataclass
class SmoothResult:
    vertices: np.ndarray
    iterations: int
    kmax_before: np.ndarray
    kmax_after: np.ndarray
    ok_fraction_before: float  # share of surface area already flat enough
    ok_fraction_after: float


def tile_scale_curvature(kmax, A, areas, rings):
    """Average |curvature| over roughly one tile footprint (area weighted).

    A tile only feels the bend averaged over the patch it covers, and per-vertex
    estimates on faceted or freshly subdivided meshes are spiky, so this is both
    more physical and much more stable than the raw value.
    """
    S = A + sp.eye(A.shape[0], format="csr")
    num = kmax * areas
    den = areas.copy()
    for _ in range(rings):
        num = S @ num
        den = S @ den
    return num / den


def _excess(kmax, areas, limit):
    """How much bending beyond the limit is left, integrated over the surface."""
    return float((np.maximum(kmax - limit, 0.0) * areas).sum())


def _area_fraction_ok(kmax, areas, limit):
    return float(areas[kmax <= limit].sum() / areas.sum())


def curvature_limited_smooth(
    V: np.ndarray,
    F: np.ndarray,
    radius: float,
    tile: float,
    max_iterations: int = 300,
    check_every: int = 5,
    lam: float = 0.5,
    mu: float = -0.53,
    grow_rings: int = 2,
    patience: int = 10,
) -> SmoothResult:
    from .geometry import vertex_areas

    V = V.copy()
    n = len(V)
    limit = 1.0 / radius
    boundary = boundary_vertices(F, n)
    A = adjacency(F, n)
    deg = np.asarray(A.sum(axis=1)).ravel()
    W = sp.diags(1.0 / np.maximum(deg, 1)) @ A  # uniform averaging operator
    edge = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1).mean()
    rings = max(1, int(np.ceil(0.5 * tile / edge)))

    def tile_kmax():
        _, _, k = curvatures(V, F, boundary)
        return tile_scale_curvature(k, A, vertex_areas(V, F), rings)

    kmax0 = tile_kmax()
    areas = vertex_areas(V, F)
    ok_before = _area_fraction_ok(kmax0, areas, limit)
    kmax = kmax0

    it = 0
    mask = None
    best = (_excess(kmax0, areas, limit), V.copy(), 0, kmax0)
    stale = 0
    while it < max_iterations:
        if it % check_every == 0:
            kmax = tile_kmax()
            bad = kmax > limit
            ex = _excess(kmax, vertex_areas(V, F), limit)
            if ex < best[0] * 0.995:
                best, stale = (ex, V.copy(), it, kmax), 0
            else:
                stale += 1
            if not bad.any() or stale >= patience:
                break
            # grow the region so the fix blends into its surroundings
            m = bad.astype(float)
            for _ in range(grow_rings):
                m = np.maximum(m, (A @ m > 0).astype(float))
            mask = (m > 0) & ~boundary
        for step in (lam, mu):
            delta = W @ V - V
            V[mask] += step * delta[mask]
        it += 1

    # keep the best state seen: on parts thinner than the tile allows, smoothing can't
    # win and just spreads the problem around
    kmax = tile_kmax()
    if _excess(kmax, vertex_areas(V, F), limit) > best[0]:
        _, V, it, kmax = best
    ok = _area_fraction_ok(kmax, vertex_areas(V, F), limit)
    return SmoothResult(
        vertices=V,
        iterations=it,
        kmax_before=kmax0,
        kmax_after=kmax,
        ok_fraction_before=ok_before,
        ok_fraction_after=ok,
    )
