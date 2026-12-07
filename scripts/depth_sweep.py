"""Depth sweep of an ink-detection model over a thick surface render, loading the model only once.

For each offset k (voxels along the surface normal), the model reads the 17-layer window centred on
layer (D-1)//2 + k of a D-layer render and writes OUT/k_<k>/prediction.tif (forward) and/or
OUT/k_<k>/prediction_reverse.tif (reverse). Existing outputs are skipped, so the sweep can be resumed.

Per offset this is equivalent to:
  python -m vesuvius.ink_detection.inference.infer RENDER.zarr CKPT OUT/k_<k>/prediction.tif \
      --overlap 0.5 --blend-mode hann --direction <dir> --layer-start s --layer-end s+17
but avoids reloading the model 30+ times (about 2-3x faster on a 3-4k px surface).

Requires the `vesuvius` package from https://github.com/ScrollPrize/villa (vesuvius/), run from its env.

Example (render with 47 layers -> offsets -15..+15):
  python depth_sweep.py render_47.zarr argus-v3.pth sweep/ --kmin -15 --kmax 15 --directions forward,reverse
"""
import argparse
import copy
import logging
import time
from dataclasses import replace
from pathlib import Path

import torch
import zarr

from vesuvius.ink_detection.inference import infer as I

WINDOW = 17  # depth of the ink_9um / Reader-v3 / Argus-v3 input


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zarr", help="surface render (D layers, D >= 2*max|k| + 17)")
    ap.add_argument("checkpoint", help="flat ink-detection checkpoint (e.g. argus-v3.pth, reader-v3.pth)")
    ap.add_argument("out", help="output folder (k_<k>/prediction*.tif)")
    ap.add_argument("--kmin", type=int, default=-10)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--directions", default="forward", help="forward, reverse or forward,reverse")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING, format="[%(asctime)s] %(levelname)s %(message)s")

    root = zarr.open(a.zarr, mode="r")
    depth = int((root["0"] if "0" in root else root).shape[0])
    centre = (depth - 1) // 2
    base = I.normalize_inference_paths(I.parse_args([a.zarr, a.checkpoint, str(out / "x.tif"),
                                                      "--overlap", "0.5", "--blend-mode", "hann", "--direction", "forward"]))
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    configured = I.configure_model(base)
    model, device = I.prepare_model_for_inference(configured.model, gpu_ids=base.gpu_ids,
                                                  compile_model=base.compile_model, compile_mode=base.compile_mode)
    configured = replace(configured, model=model)

    for direction in a.directions.split(","):
        fname = "prediction.tif" if direction == "forward" else "prediction_reverse.tif"
        for k in range(a.kmin, a.kmax + 1):
            dst = out / f"k_{str(k).replace('-', 'm')}" / fname
            if dst.exists():
                continue
            s = centre + k - WINDOW // 2
            if s < 0 or s + WINDOW > depth:
                print(f"offset {k} outside the render ({depth} layers), skipped")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            args = copy.copy(base); args.layer_start = s; args.layer_end = s + WINDOW; args.direction = direction
            t = time.time()
            I.infer_single_zarr(args=args, input_zarr=a.zarr, configured_model=configured, device=device,
                                output_tiff=dst, layer_direction=direction)
            print(f"{direction} k={k:+d} layers {s}-{s + WINDOW - 1}: {time.time() - t:.0f} s", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
