import argparse

from .pipeline import Settings, run


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="disco-snail",
        description="Reshape a 3D model so mirror tiles sit flat on it, and plan the tile layout.",
    )
    p.add_argument("input", help="STL, OBJ, PLY, GLB, ... (units assumed mm)")
    p.add_argument("-o", "--out", default="out", help="output folder (default: out)")
    p.add_argument("--tile", type=float, default=10.0, help="tile side in mm (default 10)")
    p.add_argument("--grout", type=float, default=1.0, help="gap between tiles in mm (default 1)")
    p.add_argument("--max-gap", type=float, default=0.5,
                   help="largest gap under a tile your adhesive can bridge, mm (default 0.5)")
    p.add_argument("--size", type=float, help="scale so the longest side is this many mm")
    p.add_argument("--no-smooth", action="store_true", help="don't reshape, only plan tiles")
    p.add_argument("--iterations", type=int, default=300, help="max smoothing iterations (default 300)")
    p.add_argument("--resolution", type=float, help="max triangle edge in mm (default tile/3)")
    p.add_argument("--up", choices=["x", "y", "z"], default="z",
                   help="rows start from the lowest point on this axis (default z)")
    p.add_argument("--no-pads", action="store_true",
                   help="don't add flat printed pads under tiles (rely on smoothing + glue)")
    p.add_argument("--pad-limit", type=float,
                   help="drop tiles that would need a pad thicker than this, mm (default tile/4)")
    a = p.parse_args(argv)
    run(a.input, a.out, Settings(
        tile=a.tile, grout=a.grout, max_gap=a.max_gap, size=a.size, smooth=not a.no_smooth,
        smooth_iterations=a.iterations, resolution=a.resolution, up=a.up,
        pads=not a.no_pads, pad_limit=a.pad_limit,
    ))


if __name__ == "__main__":
    main()
