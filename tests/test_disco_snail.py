import json

import numpy as np
import pytest
import trimesh

from disco_snail import Settings, run
from disco_snail.geodesic import surface_distance
from disco_snail.geometry import curvatures
from disco_snail.smooth import min_radius
from disco_snail.tiles import remove_overlaps


@pytest.fixture(scope="module")
def sphere():
    return trimesh.creation.icosphere(subdivisions=4, radius=60.0)


def test_min_radius():
    # 10 mm tile, 0.5 mm gap: diagonal^2 / (8 * gap) = 200 / 4
    assert min_radius(10, 0.5) == pytest.approx(50.0)


def test_sphere_curvature(sphere):
    H, K, kmax = curvatures(sphere.vertices, sphere.faces)
    assert np.median(H) == pytest.approx(1 / 60, rel=0.02)
    assert np.median(K) == pytest.approx(1 / 60**2, rel=0.03)
    assert np.median(kmax) == pytest.approx(1 / 60, rel=0.03)


def test_surface_distance_matches_great_circle(sphere):
    V = sphere.vertices
    src = int(np.argmin(V[:, 2]))
    phi = surface_distance(V, sphere.faces, [src])
    true = 60 * np.arccos(np.clip(np.dot(V, V[src]) / 60**2, -1, 1))
    assert np.max(np.abs(phi - true)) < 0.02 * true.max()


def _run(mesh, tmp_path, **kw):
    path = tmp_path / "model.stl"
    mesh.export(path)
    report = run(path, tmp_path / "out", Settings(**kw), log=lambda *_: None)
    return report


def test_sphere_end_to_end(sphere, tmp_path):
    r = _run(sphere, tmp_path)
    t = r["tiles"]
    ideal = 4 * np.pi * 60**2 / 11**2  # area / pitch^2
    assert 0.6 * ideal < t["count"] <= ideal
    assert t["not_flat_enough"] == 0
    assert r["watertight"]
    for f in r["files"].values():
        assert (tmp_path / "out" / f.split("/")[-1]).exists()
    base = trimesh.load(r["files"]["base_stl"])
    assert base.is_watertight and base.is_volume
    assert json.loads((tmp_path / "out" / "model_report.json").read_text())["tiles"]["count"] == t["count"]


def test_tiles_do_not_overlap(sphere, tmp_path):
    r = _run(sphere, tmp_path, pads=False)
    rows = np.loadtxt(r["files"]["tiles_csv"], delimiter=",", skiprows=1, ndmin=2)
    from disco_snail.tiles import Tiles

    n, u = rows[:, 5:8], rows[:, 8:11]
    tiles = Tiles(rows[:, 2:5], n, u, np.cross(n, u), rows[:, 1].astype(int), rows[:, 11])
    assert len(remove_overlaps(tiles, 10.0, 1.0)) == len(tiles)


def test_scaling_and_sharp_edges(tmp_path):
    box = trimesh.creation.box(extents=(1, 1, 1))
    r = _run(box, tmp_path, size=120, pads=False)
    assert max(r["size_mm"]) == pytest.approx(120, rel=0.01)
    assert r["tiles"]["count"] > 50
    assert r["suggested_scale_to_avoid_smoothing"] >= 1.0


def test_open_mesh_skips_pads(tmp_path):
    cap = trimesh.creation.icosphere(subdivisions=4, radius=60.0)
    cap.update_faces(cap.triangles_center[:, 2] > 0)
    cap.remove_unreferenced_vertices()
    r = _run(cap, tmp_path)
    assert not r["watertight"]
    assert r["tiles"]["on_printed_pads"] == 0
    assert r["tiles"]["count"] > 50
