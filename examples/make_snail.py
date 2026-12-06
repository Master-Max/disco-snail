"""Generate a chunky test snail (about 160 mm long) as examples/snail.stl.

    python examples/make_snail.py
    disco-snail examples/snail.stl -o out
"""

from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Manifold, OpType


def sphere(c, r, seg=48):
    return Manifold.sphere(r, seg).translate(tuple(c))


def shell():
    # planispiral tube whose radius grows with the coil, swept as hulls of sphere pairs
    turns, steps = 2.6, 90
    th = np.linspace(0, turns * 2 * np.pi, steps)
    growth = 1.9 ** (th / (2 * np.pi))
    R = 9.0 * growth  # distance of tube centre from the spiral axis
    a = 0.62 * R  # tube radius: coils overlap a little so the result is one solid
    pts = np.column_stack([np.zeros_like(th), R * np.cos(th), R * np.sin(th)])
    parts = [
        Manifold.batch_hull([sphere(pts[i], a[i]), sphere(pts[i + 1], a[i + 1])])
        for i in range(steps - 1)
    ]
    return Manifold.batch_boolean(parts, OpType.Add)


def main(out=Path(__file__).with_name("snail.stl")):
    s = shell().translate((0, 10, 62))
    body = Manifold.batch_hull([sphere((0, -55, 14), 16), sphere((0, 10, 16), 22), sphere((0, 70, 12), 12)])
    head = Manifold.batch_hull([sphere((0, -55, 14), 16), sphere((0, -62, 34), 13)])
    stalks = [
        Manifold.batch_hull([sphere((sx * 6, -62, 38), 5), sphere((sx * 10, -66, 54), 5.5)])
        for sx in (-1, 1)
    ]
    snail = Manifold.batch_boolean([s, body, head, *stalks], OpType.Add)
    m = snail.to_mesh()
    mesh = trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts)
    mesh.apply_translation(-mesh.bounds[0] * np.array([0, 0, 1]))  # sit on z = 0
    mesh.export(out)
    print(f"wrote {out}: {len(mesh.faces)} faces, size {np.round(mesh.extents, 1)} mm, watertight={mesh.is_watertight}")


if __name__ == "__main__":
    main()
