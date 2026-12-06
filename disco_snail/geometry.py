"""Discrete differential geometry on triangle meshes (cotan Laplacian, curvature)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _cotangents(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Cotangent of the angle at each corner. Column k is the angle opposite edge (k+1, k+2)."""
    cots = np.empty(F.shape, dtype=float)
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]
        b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        cots[:, k] = np.einsum("ij,ij->i", a, b) / np.maximum(cross, 1e-12)
    return cots


def cotan_laplacian(V: np.ndarray, F: np.ndarray) -> sp.csr_matrix:
    """Symmetric cotan Laplacian L (negative semi-definite: L_ii = -sum_j L_ij)."""
    n = len(V)
    cots = _cotangents(V, F)
    rows, cols, vals = [], [], []
    for k in range(3):
        i = F[:, (k + 1) % 3]
        j = F[:, (k + 2) % 3]
        w = 0.5 * cots[:, k]
        rows += [i, j]
        cols += [j, i]
        vals += [w, w]
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    L = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    L = L - sp.diags(np.asarray(L.sum(axis=1)).ravel())
    return L.tocsr()


def vertex_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Barycentric (lumped) area per vertex."""
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    A = np.zeros(len(V))
    for k in range(3):
        np.add.at(A, F[:, k], area / 3.0)
    return np.maximum(A, 1e-12)


def angle_defect(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """2*pi minus the sum of incident corner angles (interior vertices)."""
    total = np.zeros(len(V))
    for k in range(3):
        a = V[F[:, (k + 1) % 3]] - V[F[:, k]]
        b = V[F[:, (k + 2) % 3]] - V[F[:, k]]
        ang = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.einsum("ij,ij->i", a, b))
        np.add.at(total, F[:, k], ang)
    return 2 * np.pi - total


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # area weighted
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def curvatures(V: np.ndarray, F: np.ndarray, boundary: np.ndarray | None = None):
    """Return (H, K, kmax) per vertex.

    H  : signed mean curvature, positive where the surface is convex (bulging outward).
    K  : Gaussian curvature.
    kmax: largest absolute principal curvature, i.e. 1 / (tightest bend radius).
    """
    L = cotan_laplacian(V, F)
    A = vertex_areas(V, F)
    N = vertex_normals(V, F)
    lap = (L @ V) / A[:, None]  # = -2 H n  (for outward n, convex => lap points inward)
    H = -0.5 * np.einsum("ij,ij->i", lap, N)
    K = angle_defect(V, F) / A
    disc = np.sqrt(np.maximum(H * H - K, 0.0))
    kmax = np.abs(H) + disc
    if boundary is not None and boundary.any():
        H[boundary] = 0.0
        K[boundary] = 0.0
        kmax[boundary] = 0.0
    return H, K, kmax


def boundary_vertices(F: np.ndarray, n_vertices: int) -> np.ndarray:
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    mask = np.zeros(n_vertices, dtype=bool)
    mask[uniq[counts == 1].ravel()] = True
    return mask


def adjacency(F: np.ndarray, n: int) -> sp.csr_matrix:
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(float)
    return A.tocsr()
