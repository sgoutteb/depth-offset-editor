"""Optional triage: score how clearly the papyrus fibre grid is visible on a surface render.

A surface that follows one sheet shows a crossed fibre grid; a surface that cuts through several
wraps shows swirls/stars. Score = max over theta of [E(theta) + E(theta+90)] / (2 mean E) in the
2-D FFT of 192 px tiles (period band 4..40 px), median over fully valid tiles.
On PHerc0483B / PHerc0800 (fast render: --group-idx 1 --num-slices 7), >= 3.0 kept fibrous segments,
< 2.9 were mostly sheet-crossing.

Example:
  vc_render_tifxyz --volume <vol> --segmentation surf/ --zarr-output low.zarr --scale 1 --group-idx 1 --num-slices 7
  python fiber_score.py low.zarr preview.png
"""
import sys

import numpy as np
import zarr
from PIL import Image


def main():
    z = np.asarray(zarr.open(sys.argv[1], mode="r")["0"][:]).astype(np.float32)
    valid = (z > 0).all(0); m = z.mean(0); v = m[valid]
    if v.size < 1000:
        print("0 0 0"); return
    lo, hi = np.percentile(v, [1, 99])
    if len(sys.argv) > 2:
        Image.fromarray((np.clip((m - lo) / (hi - lo + 1e-6), 0, 1) * 255 * valid).astype(np.uint8)).save(sys.argv[2])
    T = 192; yy, xx = np.mgrid[0:T, 0:T] - T // 2
    r = np.hypot(yy, xx); th = np.degrees(np.arctan2(yy, xx)) % 180
    band = (r >= T / 40) & (r <= T / 4); bins = np.arange(0, 181, 5); win = np.outer(np.hanning(T), np.hanning(T))
    scores = []
    for y in range(0, m.shape[0] - T + 1, T // 2):
        for x in range(0, m.shape[1] - T + 1, T // 2):
            if not valid[y:y + T, x:x + T].all():
                continue
            t = m[y:y + T, x:x + T]; t = (t - t.mean()) / (t.std() + 1e-6)
            F = np.abs(np.fft.fftshift(np.fft.fft2(t * win))) ** 2
            E = np.histogram(th[band], bins=bins, weights=F[band])[0] / (np.histogram(th[band], bins=bins)[0] + 1e-6)
            scores.append((E + np.roll(E, -len(E) // 2)).max() / (2 * E.mean() + 1e-9))
    s = np.array(scores) if scores else np.array([0.0])
    print(f"score {np.median(s):.3f}  tiles {len(scores)}  valid {valid.mean():.2f}")


if __name__ == "__main__":
    main()
