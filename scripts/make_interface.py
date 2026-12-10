"""Create the interactive offset editor (index.html) in a folder that already contains img/ (and optionally img_ct/).

Example:
  python make_interface.py editor/ --name "PHerc0846B seed_3170 fwd" --kmin -15 --kmax 15 --file offsets_seed_3170_fwd.json

Open editor/index.html in a browser (no server needed). Left click: k+1, right click: k-1, middle click: k=0.
"Save" downloads the offsets JSON used by apply_offsets.py.
"""
import argparse
import re
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / "interface" / "template.html"


def voxel_size(tifxyz, render=None):
    """Voxel size in um, and where it was found. vc_render_tifxyz writes the volume voxel size (um) into the
    OME-Zarr scale of the render; vc_grow_seg_from_seed writes it into meta.json (vc_gsfs_params.voxelsize);
    the volume name of the open data contains it too (e.g. 20251124083638-8.640um-...)."""
    import json, re
    if render:
        try:
            z = json.load(open(Path(render) / ".zattrs"))
            ms = z["multiscales"][0]
            units = [ax.get("unit", "") for ax in ms.get("axes", [])]
            sc = next(t["scale"] for t in ms["datasets"][0]["coordinateTransformations"] if t.get("type") == "scale")
            if units and units[-1] in ("micrometer", "um", "µm") and sc[-1] > 0:
                return float(sc[-1]), "render metadata"
        except Exception:
            pass
    try:
        m = json.load(open(tifxyz / "meta.json"))
    except Exception:
        m = {}
    v = (m.get("vc_gsfs_params") or {}).get("voxelsize")
    if v: return float(v), "meta.json voxelsize"
    for key in ("target_volume", "volume"):
        r = re.search(r"(\d+(?:\.\d+)?)um", str(m.get(key, "")))
        if r: return float(r.group(1)), f"meta.json {key}"
    return 0.0, ""


def px_per_cm(tifxyz, folder, voxel_um):
    """Pixels per cm in the editor PNGs: median vertex spacing of the mesh (voxels), render = 1/scale px per vertex,
    then the downscale of the PNGs relative to the render (render width = columns / scale)."""
    import json
    import numpy as np
    import tifffile
    from PIL import Image
    xyz = np.stack([tifffile.imread(tifxyz / f"{c}.tif").astype(np.float64) for c in "xyz"], -1)
    ok = xyz[..., 0] > -1
    d = [np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[ok[:, 1:] & ok[:, :-1]],
         np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)[ok[1:] & ok[:-1]]]
    spacing = float(np.median(np.concatenate(d)))                     # voxels between neighbouring vertices
    scale = float(json.load(open(tifxyz / "meta.json"))["scale"][0])   # vertices per render pixel
    vx_per_px = spacing * scale
    render_w = xyz.shape[1] / scale
    img_w = Image.open(next(iter(sorted((folder / "img").glob("*.png"))))).width
    return (1e4 / voxel_um) / vx_per_px * img_w / render_w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--name", required=True, help="label shown in the page and stored in the JSON")
    ap.add_argument("--kmin", type=int, default=-15)
    ap.add_argument("--kmax", type=int, default=15)
    ap.add_argument("--file", default="offsets.json", help="name of the downloaded JSON")
    ap.add_argument("--reference", default="k relative to the rendered surface")
    ap.add_argument("--tifxyz", help="surface used for the render: enables the 1 cm scale bar (scale from the mesh spacing)")
    ap.add_argument("--render", help="surface render zarr: its metadata gives the voxel size of the volume")
    ap.add_argument("--voxel-um", type=float, default=0,
                    help="voxel size in micrometres (default: read from the render zarr, then the tifxyz meta.json)")
    ap.add_argument("--px-per-cm", type=float, default=0, help="pixels per cm in the img/ PNGs (overrides --tifxyz)")
    a = ap.parse_args()
    folder = Path(a.folder)
    if not (folder / "img").is_dir():
        raise SystemExit(f"{folder}/img not found: run export_previews.py first")
    pxcm = a.px_per_cm
    if not pxcm and a.tifxyz:
        vum, src = (a.voxel_um, "command line") if a.voxel_um else voxel_size(Path(a.tifxyz), a.render)
        if vum:
            pxcm = px_per_cm(Path(a.tifxyz), folder, vum)
            print(f"scale bar: voxel {vum:g} um ({src}), 1 cm = {pxcm:.1f} px in the editor images")
        else:
            print("WARNING: voxel size not found (no render metadata, no voxelsize in meta.json): no scale bar; "
                  "give --voxel-um or --render")
    key = "offsets_" + re.sub(r"[^A-Za-z0-9_]+", "_", a.name)
    html = (TEMPLATE.read_text(encoding="utf-8")
            .replace("__NAME__", a.name).replace("__KMIN__", str(a.kmin)).replace("__KMAX__", str(a.kmax))
            .replace("__KEY__", key).replace("__FILE__", a.file).replace("__REF__", a.reference.replace('"', "'"))
            .replace("__PXCM__", f"{pxcm:.3f}"))
    (folder / "index.html").write_text(html, encoding="utf-8")
    print("interface ->", folder / "index.html")


if __name__ == "__main__":
    main()
