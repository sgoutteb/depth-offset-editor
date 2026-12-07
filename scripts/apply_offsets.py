"""Apply the per-cell depth offsets chosen in the editor to a tifxyz surface and write a new tifxyz.

Each vertex is moved along the surface normal by the offset of its grid cell. Offsets are blended
between neighbouring cells (Gaussian, --blend px of the render) so the new mesh has no steps.

Normal convention: N = d(xyz)/d(col) x d(xyz)/d(row), the convention of vc_render_tifxyz
(layer i of an n-layer render lies at surface + (i - (n-1)/2) * N). A positive k therefore moves the
surface towards the higher layers of the render, i.e. exactly where the editor showed it.

The input surface is never modified. The editor JSON format is:
  {"surface": "...", "grid": [N, N], "decalages": {"A1": 3, "C7": -2, ...}}   (rows A.., columns 1..)

Example:
  python apply_offsets.py surface_in/ surface_out/ offsets_seed_3170_fwd.json
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.interpolate import RegularGridInterpolator

ROWS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def read_tifxyz(d):
    return np.stack([tifffile.imread(d / f"{c}.tif").astype(np.float64) for c in "xyz"], -1)


def vc_normals(xyz, valid):
    """Unit normals d/dcol x d/drow, holes filled with the nearest valid vertex."""
    ind = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = np.stack([xyz[..., c][tuple(ind)] for c in range(3)], -1)
    n = np.cross(np.gradient(filled, axis=1), np.gradient(filled, axis=0))
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def offset_canvas(offsets, grid, h, w, blend):
    """Blended offset map on the render canvas (h x w)."""
    cw, ch = w / grid, h / grid
    total = np.zeros((h, w), np.float32); weight = np.zeros((h, w), np.float32)
    pad = int(np.ceil(4.5 * blend)) + 2          # the Gaussian is negligible beyond this margin
    for cell, k in offsets.items():
        r, q = ROWS.index(cell[0]), int(cell[1:]) - 1
        y0, y1, x0, x1 = int(r * ch), int((r + 1) * ch), int(q * cw), int((q + 1) * cw)
        wy0, wy1, wx0, wx1 = max(y0 - pad, 0), min(y1 + pad, h), max(x0 - pad, 0), min(x1 + pad, w)
        m = np.zeros((wy1 - wy0, wx1 - wx0), np.float32)
        m[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = 1
        # blur only a window around the cell. Inside the canvas the window has `pad` px of zeros on each side,
        # so the default "reflect" boundary only reflects zeros there; at the canvas edges it matches the
        # full-canvas filter exactly.
        wgt = np.clip(ndi.gaussian_filter(m, blend) * 1.2, 0, 1)
        total[wy0:wy1, wx0:wx1] += wgt * float(k); weight[wy0:wy1, wx0:wx1] += wgt
    # cells next to unset cells fade towards 0; overlaps between set cells are averaged
    return np.where(weight > 1, total / np.maximum(weight, 1e-6), total)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="input tifxyz folder (x.tif, y.tif, z.tif, meta.json)")
    ap.add_argument("dst", help="output tifxyz folder (created)")
    ap.add_argument("offsets", help="JSON saved by the editor")
    ap.add_argument("--blend", type=float, default=15, help="Gaussian blend between cells, in render pixels")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    spec = json.loads(Path(a.offsets).read_text(encoding="utf-8"))
    offsets, grid = spec["decalages"], int(spec.get("grid", [10])[0])

    xyz = read_tifxyz(src); valid = xyz[..., 2] > 0
    meta = json.loads((src / "meta.json").read_text())
    s = meta["scale"][0]; gh, gw = valid.shape; h, w = int(round(gh / s)), int(round(gw / s))
    canvas = offset_canvas(offsets, grid, h, w, a.blend)
    # canvas pixel <-> grid vertex (same mapping as vc_render_tifxyz: canvas centred on the grid)
    ry = (np.arange(gh) - (gh - 1) / 2) / s + (h - 1) / 2
    rx = (np.arange(gw) - (gw - 1) / 2) / s + (w - 1) / 2
    f = RegularGridInterpolator((np.arange(h), np.arange(w)), canvas, bounds_error=False, fill_value=0)
    RY, RX = np.meshgrid(ry, rx, indexing="ij")
    shift = f(np.stack([RY.ravel(), RX.ravel()], -1)).reshape(gh, gw)

    new = xyz + vc_normals(xyz, valid) * shift[..., None]
    new[~valid] = -1
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(dst / f"{c}.tif", new[..., i].astype(np.float32))
    meta["bbox"] = [new[valid].min(0).tolist(), new[valid].max(0).tolist()]
    meta["uuid"] = dst.name
    meta["depth_offsets"] = {"grid": grid, "offsets": offsets, "blend_px": a.blend, "source": str(src)}
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(offsets)} cells, grid {grid}x{grid}, vertex shift {shift[valid].min():+.1f}..{shift[valid].max():+.1f} voxels -> {dst}")


if __name__ == "__main__":
    main()
