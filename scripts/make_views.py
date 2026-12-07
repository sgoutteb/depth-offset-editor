"""Write the result views of a (corrected) surface:
  prediction_raw.png          prediction, full resolution, no annotation
  prediction_annotated.png    prediction with the editor grid and the applied offsets
  surface_render_annotated.png mean of the 17 central layers of the render, with the grid

Example:
  python make_views.py prediction.tif render_28.zarr views/ --offsets offsets_seed_3170_fwd.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw, ImageFont

ROWS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate(img, grid, offsets, out):
    im = Image.fromarray(img).convert("RGB"); d = ImageDraw.Draw(im); h, w = img.shape
    cw, ch = w / grid, h / grid; F = font(max(22, int(640 / grid)))
    for i in range(grid + 1):
        d.line([(i * cw, 0), (i * cw, h)], fill=(170, 40, 40), width=4); d.line([(0, i * ch), (w, i * ch)], fill=(170, 40, 40), width=4)
    for r in range(grid):
        for q in range(grid):
            n = f"{ROWS[r]}{q + 1}"; d.text((q * cw + 10, r * ch + 6), n, fill=(255, 110, 110), font=F)
            if n in offsets:
                d.text((q * cw + 10, (r + 1) * ch - max(30, int(760 / grid))), f"{int(offsets[n]):+d}", fill=(60, 200, 255), font=F)
    im.resize((w * 2 // 5, h * 2 // 5), Image.LANCZOS).save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prediction"); ap.add_argument("render"); ap.add_argument("out")
    ap.add_argument("--offsets", help="editor JSON (grid size and labels)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(a.offsets).read_text(encoding="utf-8")) if a.offsets else {"decalages": {}, "grid": [10, 10]}
    offsets, grid = spec["decalages"], int(spec.get("grid", [10])[0])
    p = tifffile.imread(a.prediction).astype(np.float32); p = np.clip(p / 255.0 if p.max() > 1.5 else p, 0, 1)
    p8 = (p * 255).astype(np.uint8)
    Image.fromarray(p8).save(out / "prediction_raw.png")
    annotate(p8, grid, offsets, out / "prediction_annotated.png")
    z = zarr.open(a.render, mode="r"); z = z["0"] if "0" in z else z
    depth = z.shape[0]; c = (depth - 1) / 2; lo_l, hi_l = int(round(c - 8)), int(round(c + 9))
    m = np.zeros(z.shape[1:], np.float32)
    for i in range(lo_l, hi_l):
        m += np.asarray(z[i]).astype(np.float32)
    m /= hi_l - lo_l; v = m[m > 0]; lo, hi = np.percentile(v, [1, 99])
    annotate((np.clip((m - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), grid, offsets, out / "surface_render_annotated.png")
    print("views ->", out)


if __name__ == "__main__":
    main()
