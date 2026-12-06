"""Geodesic-like distance with unit gradient, for laying evenly spaced tile rows.

Follows the two-step idea of the heat method (Crane, Weischedel, Wardetzky 2013):
pick a smooth field whose gradient points away from the sources, normalize that
gradient, then find the function whose gradient best matches it. The heat method's
first step underflows far from the source on large meshes, so wherever the heat
has decayed to round-off we take the direction from a Poisson solve instead
(-Lu = 1, u = 0 at the sources), which never decays to zero. The result's level
sets are smooth and spaced by surface distance, which is exactly what tile rows need.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import _cotangents, cotan_laplacian, vertex_areas


def surface_distance(V: np.ndarray, F: np.ndarray, sources, method: str = "hybrid", t_factor: float = 10.0) -> np.ndarray:
    """Approximate geodesic distance from `sources` (vertex indices) to every vertex.

    Vertices not connected to any source get +inf.
    """
    n = len(V)
    L = cotan_laplacian(V, F)
    M = sp.diags(vertex_areas(V, F))
    e = V[F[:, 1]] - V[F[:, 0]]
    h = np.mean(np.linalg.norm(e, axis=1))
    t = t_factor * h * h

    src = np.atleast_1d(sources)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    dblA = np.linalg.norm(fn, axis=1)
    nrm = fn / np.maximum(dblA, 1e-300)[:, None]

    def face_grad(u):
        g = np.zeros((len(F), 3))
        for k in range(3):
            ek = V[F[:, (k + 2) % 3]] - V[F[:, (k + 1) % 3]]  # edge opposite corner k
            g += u[F[:, k]][:, None] * np.cross(nrm, ek)
        g /= np.maximum(dblA, 1e-300)[:, None]
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        return np.divide(g, gn, out=np.zeros_like(g), where=gn > 0)

    # Poisson direction: never vanishes, but bends away from true geodesics where
    # fronts meet. Heat direction: accurate, but heat decays to round-off far away.
    free = np.ones(n, bool)
    free[src] = False
    A = (-L)[free][:, free].tocsc() + 1e-12 * sp.eye(int(free.sum()), format="csc")
    u_p = np.zeros(n)
    u_p[free] = spla.spsolve(A, M.diagonal()[free])
    X = face_grad(u_p)
    if method in ("heat", "hybrid"):
        delta = np.zeros(n)
        delta[src] = 1.0
        u_h = spla.spsolve((M - t * L).tocsc(), delta)
        X_h = -face_grad(u_h)
        reliable = (u_h[F].min(axis=1) > 1e-250 * u_h.max()) & (np.abs(X_h).sum(axis=1) > 0)
        if method == "heat":
            reliable[:] = True
        X[reliable] = X_h[reliable]

    # integrated divergence per vertex
    cots = _cotangents(V, F)
    div = np.zeros(n)
    for k in range(3):
        i, j, l = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        e1 = V[j] - V[i]
        e2 = V[l] - V[i]
        # cot of angles opposite e1 (at l) and e2 (at j)
        c1 = cots[:, (k + 2) % 3]
        c2 = cots[:, (k + 1) % 3]
        val = 0.5 * (c1 * np.einsum("ij,ij->i", e1, X) + c2 * np.einsum("ij,ij->i", e2, X))
        np.add.at(div, i, val)

    # Solve L phi = div per connected component (L is singular); pin one vertex per component.
    ncomp, labels = sp.csgraph.connected_components(sp.csr_matrix(abs(L) > 0), directed=False)
    phi = np.full(n, np.inf)
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        csrc = src[labels[src] == c]
        if len(csrc) == 0:
            continue
        sub = L[idx][:, idx].tocsc()
        rhs = div[idx]
        pin = 0
        keep = np.arange(len(idx)) != pin
        sol = np.zeros(len(idx))
        sol[keep] = spla.spsolve(sub[keep][:, keep].tocsc(), rhs[keep])
        local = {g: k for k, g in enumerate(idx)}
        sol -= np.mean(sol[[local[s] for s in csrc]])
        phi[idx] = sol
    return phi
