# disco-snail

Turn any 3D model into a printable base for mirror-tile (disco-ball) stickers.

![Generated test snail with its tile layout](docs/snail-preview.png)

Give it an STL/OBJ/PLY/GLB and a tile size. It:

1. **Smooths only where it has to.** A flat tile can't sit on a bend tighter than
   radius `d² / (8·gap)` (tile diagonal `d`, `gap` = what your adhesive can bridge;
   50 mm for 10 mm tiles and a 0.5 mm gap). Regions bent tighter than that, measured
   over a tile-sized patch, get volume-preserving (Taubin) smoothing. If smoothing can't
   help (the part is just too small) it leaves the shape alone and tells you how much
   to scale it up.
2. **Lays tiles in rows like a real disco ball.** Rows follow evenly spaced contours of
   surface distance from the model's lowest point, so they stay one tile + grout apart
   all over the surface, not just in height. Tiles that would collide where rows meet
   are dropped, and leftover holes are filled greedily.
3. **Checks every tile.** Each tile settles onto the best-fit plane of the surface under
   it and we record the worst gap.
4. **Prints a flat pad under every tile.** Since you're printing the base anyway, each
   tile gets a flat-topped pad unioned into the model, so every tile sits perfectly flat
   and the grout lines stay recessed. Tiles that would need a pad thicker than a quarter
   tile (e.g. straddling a sharp edge) are left out.

## Use it in your browser

**[master-max.github.io/disco-snail](https://master-max.github.io/disco-snail/)**: drop in a model, pick your
tile size, see the tiles in 3D and download the STL to print. It all runs on your computer (nothing is
uploaded), so it works offline once loaded and can be hosted anywhere as static files.

![The web app with the example snail](docs/web-app.png)

The site lives in [`web/`](web/): a JavaScript port of the same pipeline (cotan Laplacian, heat-method
distance, curvature-limited smoothing, row layout, fit check, pads via the Manifold WASM library), run in a
Web Worker and shown with three.js.

```sh
cd web
npm install
npm run dev      # local dev server
npm test         # the Python test suite, ported
npm run build    # static site in web/dist
node scripts/run.mjs model.stl out.stl   # same pipeline from the command line
```

Pushing to `main` builds and publishes it to GitHub Pages (`.github/workflows/pages.yml`). This needs
**Settings → Pages → Source** set to **GitHub Actions**: with "Deploy from a branch", GitHub serves this README
instead, and `web/` as unbuilt source, which fails with `Failed to resolve module specifier "three"`.

## Install the command-line version

```sh
pip install -e .            # Python 3.10+
```

## Use

```sh
python examples/make_snail.py                 # writes examples/snail.stl (test model)
disco-snail examples/snail.stl -o out
disco-snail model.stl --size 200 --tile 10 --grout 1 --max-gap 0.5 -o out
```

| option | default | meaning |
| --- | --- | --- |
| `--tile` | 10 | tile side, mm |
| `--grout` | 1 | gap between tiles, mm |
| `--max-gap` | 0.5 | largest gap under a tile your adhesive can bridge, mm |
| `--size` | keep | scale so the longest side is this many mm (input assumed mm) |
| `--up` | z | rows start at the lowest point along this axis |
| `--no-pads` | | don't add printed pads (rely on smoothing + glue) |
| `--pad-limit` | tile/4 | skip tiles that would need a thicker pad, mm |
| `--no-smooth` | | don't reshape, only plan tiles |

## Outputs (in `-o`)

- `<name>_base.stl`: the reshaped, padded model to print (watertight if the input was).
- `<name>_preview.glb`: the base plus tiles, for any 3D viewer. Red tiles won't sit flat.
- `<name>_tiles.csv`: every tile's centre, normal, row direction and gap.
- `<name>_report.json`: tile count, coverage, smoothing stats, suggested scale.

## Limits (v0.1)

- Coverage is typically 60–75 % of the surface (a perfect disco ball is ~80 %). Where rows
  coming round different sides of the model meet, gaps narrower than a tile are left bare.
  A cross-field/quad-remeshing layout would close these; that's the next big step.
- Parts thinner than about the minimum bend radius (legs, antennae, a torus with a small
  tube) can't be tiled flat without scaling the model up; the report says by how much.
- Units are assumed to be millimetres.

## Tests

```sh
pip install -e .[dev] && pytest
```
