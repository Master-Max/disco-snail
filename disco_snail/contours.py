"""Level-set polylines of a per-vertex scalar field on a triangle mesh."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Polyline:
    points: np.ndarray  # (k, 3)
    normals: np.ndarray  # (k, 3) interpolated surface normals
    closed: bool

    def length(self) -> float:
        pts = np.vstack([self.points, self.points[:1]]) if self.closed else self.points
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def level_set(V, F, N, phi, level) -> list[Polyline]:
    """Extract the curves where phi == level as polylines."""
    above = phi >= level
    fa = above[F]
    cnt = fa.sum(axis=1)
    faces = np.flatnonzero((cnt == 1) | (cnt == 2))
    if len(faces) == 0:
        return []

    # per crossing face, the two crossing edges (as sorted vertex pairs)
    segs = []
    for fi in faces:
        f = F[fi]
        es = []
        for k in range(3):
            a, b = f[k], f[(k + 1) % 3]
            if above[a] != above[b]:
                es.append((a, b) if a < b else (b, a))
        if len(es) == 2:
            segs.append(es)

    def point(edge):
        a, b = edge
        t = (level - phi[a]) / (phi[b] - phi[a])
        p = V[a] + t * (V[b] - V[a])
        n = N[a] + t * (N[b] - N[a])
        return p, n / max(np.linalg.norm(n), 1e-12)

    # edge -> segments touching it
    touch: dict[tuple, list[int]] = {}
    for si, (e0, e1) in enumerate(segs):
        touch.setdefault(e0, []).append(si)
        touch.setdefault(e1, []).append(si)

    used = np.zeros(len(segs), dtype=bool)
    out = []

    def walk(start_seg, start_edge):
        chain = [start_edge]
        si = start_seg
        edge = start_edge
        while True:
            used[si] = True
            e0, e1 = segs[si]
            nxt = e1 if e0 == edge else e0
            chain.append(nxt)
            cand = [s for s in touch[nxt] if not used[s]]
            if not cand:
                return chain
            si, edge = cand[0], nxt

    # open chains first (start at edges touched once: mesh boundary)
    for e, ss in touch.items():
        if len(ss) == 1 and not used[ss[0]]:
            chain = walk(ss[0], e)
            out.append((chain, False))
    for si in range(len(segs)):
        if not used[si]:
            chain = walk(si, segs[si][0])
            closed = chain[0] == chain[-1]
            if closed:
                chain = chain[:-1]
            out.append((chain, closed))

    polys = []
    for chain, closed in out:
        pn = [point(e) for e in chain]
        pts = np.array([p for p, _ in pn])
        nrm = np.array([n for _, n in pn])
        if len(pts) >= 2:
            polys.append(Polyline(pts, nrm, closed))
    return polys


def resample(poly: Polyline, tile: float, pitch: float):
    """Tile centres spread evenly along a polyline, at least `pitch` apart.

    Returns (points, tangents, normals).
    """
    pts, nrm = poly.points, poly.normals
    if poly.closed:
        pts = np.vstack([pts, pts[:1]])
        nrm = np.vstack([nrm, nrm[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if poly.closed:
        count = int(np.floor(total / pitch))
    else:
        count = int(np.floor((total + (pitch - tile)) / pitch))
    if count < 1:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3))
    step = total / count
    s = (np.arange(count) + 0.5) * step
    idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    t = (s - cum[idx]) / np.maximum(seg[idx], 1e-12)
    p = pts[idx] + t[:, None] * (pts[idx + 1] - pts[idx])
    n = nrm[idx] + t[:, None] * (nrm[idx + 1] - nrm[idx])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    tan = pts[idx + 1] - pts[idx]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-12)
    return p, tan, n
