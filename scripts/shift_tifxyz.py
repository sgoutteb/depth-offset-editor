"""Move a whole tifxyz surface by a constant number of voxels along its normal (e.g. to jump to the
neighbouring papyrus sheet, ~10-14 voxels at 8.6 um in PHerc0483B).

Example:
  python shift_tifxyz.py surface_in/ surface_m10/ -10
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import tifffile

from apply_offsets import read_tifxyz, vc_normals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("shift", type=float, help="voxels (+ = higher render layers)")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    xyz = read_tifxyz(src); valid = xyz[..., 2] > 0
    new = xyz + a.shift * vc_normals(xyz, valid); new[~valid] = -1
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(dst / f"{c}.tif", new[..., i].astype(np.float32))
    meta = json.loads((src / "meta.json").read_text())
    meta["bbox"] = [new[valid].min(0).tolist(), new[valid].max(0).tolist()]; meta["normal_shift_voxels"] = a.shift
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"shifted by {a.shift:+.1f} voxels -> {dst}")


if __name__ == "__main__":
    main()
