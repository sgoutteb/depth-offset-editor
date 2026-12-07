"""Export the PNG images used by the interface.

  img/k_<k>.png     prediction at offset k (from depth_sweep.py output)
  img_ct/k_<k>.png  surface render at offset k (mean of the 3 layers around centre+k), optional

Example:
  python export_previews.py sweep/ editor/ --kmin -15 --kmax 15 --direction forward --render render_47.zarr
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image


def load_prob(path):
    a = tifffile.imread(path).astype(np.float32)
    return np.clip(a / 255.0 if a.max() > 1.5 else a, 0, 1)


def scale_for(width, scale):
    if scale:
        return scale
    return 0.4 if width > 2500 else 0.75   # keeps the browser responsive


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", help="depth_sweep.py output folder")
    ap.add_argument("out", help="interface folder (img/ and img_ct/ are created inside)")
    ap.add_argument("--kmin", type=int, default=-15)
    ap.add_argument("--kmax", type=int, default=15)
    ap.add_argument("--direction", choices=["forward", "reverse"], default="forward")
    ap.add_argument("--render", help="surface render zarr used for the sweep (enables the 'surface render' view)")
    ap.add_argument("--scale", type=float, default=0, help="downscale factor for the PNGs (default: automatic)")
    a = ap.parse_args()
    sweep, out = Path(a.sweep), Path(a.out)
    fname = "prediction.tif" if a.direction == "forward" else "prediction_reverse.tif"
    (out / "img").mkdir(parents=True, exist_ok=True)
    for k in range(a.kmin, a.kmax + 1):
        tag = f"k_{str(k).replace('-', 'm')}"
        p = load_prob(sweep / tag / fname)
        h, w = p.shape; f = scale_for(w, a.scale)
        Image.fromarray((p * 255).astype(np.uint8)).resize((int(w * f), int(h * f)), Image.LANCZOS).save(out / "img" / f"{tag}.png")
    print("predictions ->", out / "img")
    if a.render:
        z = zarr.open(a.render, mode="r"); z = z["0"] if "0" in z else z
        depth, h, w = z.shape; c = (depth - 1) // 2; f = scale_for(w, a.scale)
        ref = np.asarray(z[c]).astype(np.float32); v = ref[ref > 0]
        lo, hi = np.percentile(v, [1, 99.5])
        (out / "img_ct").mkdir(parents=True, exist_ok=True)
        for k in range(a.kmin, a.kmax + 1):
            l = c + k
            m = np.asarray(z[max(l - 1, 0):min(l + 2, depth)]).astype(np.float32).mean(0)
            im = Image.fromarray((np.clip((m - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
            im.resize((int(w * f), int(h * f)), Image.LANCZOS).save(out / "img_ct" / f"k_{str(k).replace('-', 'm')}.png")
        print("surface render ->", out / "img_ct")


if __name__ == "__main__":
    main()
