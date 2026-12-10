# Depth Offset Editor – per-cell depth correction of tifxyz surfaces, guided by ink detection

A small toolkit to **correct the depth of an existing segmentation surface locally**, so that an
ink-detection model reads the papyrus sheet that actually carries the ink.

> [!TIP]
> ## 🧩 Try it online on PHerc0846B
>
> ### 👉 **[gouttebroze.go.yj.fr/Vesuvius](https://gouttebroze.go.yj.fr/Vesuvius/index.html)** 👈
>
> **No installation needed:** click the cells to move each piece of the surface up or down in depth and
> watch the letters come into focus, like a vintage children's cube puzzle.
> **Save your offsets and share them, or the new surface, with the community!**

Automatic tracing (e.g. `vc_grow_seg_from_seed` in VC3D) often follows the brightest sheet, or drifts a
few voxels off it. Ink detection models such as Reader‑v3 / Argus‑v3 read a fixed 17‑layer window
centred on the surface, so a drift of 5–10 voxels is enough to blur or erase letters, and a drift of one
sheet (~10–14 voxels at 8.6 µm) shows the wrong sheet entirely.

The toolkit:

1. renders a **thick** surface volume and runs the model for **every depth offset** k (−15…+15 voxels),
2. builds a **browser editor** (single `index.html`, no server) where the surface is split into a grid;
   each click moves one cell to another depth and immediately shows the prediction (or the CT) at that
   depth,
3. turns the chosen offsets into a **new tifxyz surface** (vertices moved along the normals, blended
   between cells), which can then be re-rendered, re-inferred, or loaded in VC3D like any segment.

The editor is also a **quality-control view of the papyrus surface**: switching the image from the
prediction to the **surface render** (the CT intensity at the same depth) shows the papyrus itself, cell
by cell and depth by depth. This makes it easy to spot **scan artefacts** (rings, streaks, bright
inclusions), **folds, cracks and delaminated layers**, and **badly segmented areas** where the surface
leaves the sheet, jumps to a neighbouring wrap or cuts across several layers (the fibre pattern breaks
up). Such cells can then be corrected with an offset, or excluded when reading the ink prediction.

![before / after](docs/before_after_846B.jpg)
*PHerc0846B, segment seed_3170_3561_6594: Argus‑v3 on the original VC3D surface (top) and on the
surface corrected with the editor (bottom, 15×15 grid, 65 cells moved by −11…+7 voxels).*
**Interactive before/after slider:** [`docs/compare/index.html`](docs/compare/index.html) (open locally, or via GitHub Pages).

All formats are the community ones: **tifxyz** surfaces in and out, **OME‑Zarr** renders from
`vc_render_tifxyz`, predictions from `vesuvius.ink_detection.inference.infer` (villa).
Only the scripts that are *not* in [ScrollPrize/villa](https://github.com/ScrollPrize/villa) are in this
repository.

---

## Requirements

- The `vesuvius` package and its environment from [ScrollPrize/villa](https://github.com/ScrollPrize/villa)
  (`vesuvius/`, e.g. `uv sync --extra models`). Our scripts import
  `vesuvius.ink_detection.inference.infer`.
- **A GPU is not required.** villa's inference picks the accelerator automatically (CUDA, then Apple MPS,
  otherwise CPU). On CPU the depth sweep is much slower, so start with a small range (e.g. `K=5`) or a
  small surface; the editor, `apply_offsets.py` and the other scripts do not need a GPU at all.
- `vc_render_tifxyz` from VC3D (the Linux AppImage works under WSL2).
- An ink checkpoint, e.g. **Argus‑v3** (`argus-v3.pth`, <https://huggingface.co/ruiconte/argus-v3>) or Reader‑v3.
- Python packages already in that env: `numpy`, `scipy`, `tifffile`, `zarr`, `Pillow`, `torch`.
- A modern browser (Chrome, Firefox, Edge) for the editor.

## Repository content

| file | role |
|---|---|
| `scripts/depth_sweep.py` | runs the model on a thick render for k = kmin…kmax, **loading the model once** (2–3× faster than calling `infer` per offset); forward and/or reverse; resumable |
| `scripts/export_previews.py` | writes the editor images: `img/k_<k>.png` (prediction) and `img_ct/k_<k>.png` (surface render at that depth) |
| `scripts/make_interface.py` | writes `index.html` (the editor) from `interface/template.html` |
| `interface/template.html` | the editor (plain HTML + JavaScript, works from `file://`) |
| `scripts/apply_offsets.py` | applies the saved offsets to a tifxyz → new tifxyz |
| `scripts/make_compare.py` | before/after comparison page with a slider (two predictions of the same surface grid) |
| `scripts/make_views.py` | result images: raw prediction, prediction and surface render with grid and offsets |
| `scripts/shift_tifxyz.py` | moves a whole surface by a constant number of voxels (jump to the next sheet) |
| `scripts/convert_inkswarm_checkpoint.py` | converts an ink‑swarm fine‑tune to the villa inference layout (fixes a silent `missing_keys=244` problem, see below) |
| `tests/test_grid_resize.js` | checks that changing the grid size in the editor keeps every offset at its physical position |
| `pipeline.sh` | the two steps below as one script |
| `examples/offsets_PHerc0846B_seed_3170_fwd.json` | the offsets used for the figure above |

---

## Method, step by step

### 0. Start from a tifxyz surface

A folder with `x.tif`, `y.tif`, `z.tif` (vertex grid, `-1` = invalid) and `meta.json` (`scale`, usually
0.05 = one vertex every 20 voxels), as written by VC3D (`vc_grow_seg_from_seed`, manual segments, …).

### 1. Thick render

To test offsets −K…+K the render needs `2K + 17` layers (the model reads 17):

```bash
vc_render_tifxyz --volume s3://vesuvius-challenge-open-data/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/ \
  --segmentation surface/ --zarr-output work/render_47.zarr \
  --scale 1 --group-idx 0 --num-slices 47 --cache-gb 2
```

Layer *i* of an *n*-layer render lies at `surface + (i − (n−1)/2) · N`, with
`N = ∂xyz/∂col × ∂xyz/∂row` (VC3D convention). Offset k = 0 is the original surface.

### 2. Depth sweep

```bash
python scripts/depth_sweep.py work/render_47.zarr argus-v3.pth work/sweep --kmin -15 --kmax 15 --directions forward
```

For each k it writes `work/sweep/k_<k>/prediction.tif` (and `prediction_reverse.tif` with
`--directions forward,reverse`). This is exactly `infer --layer-start s --layer-end s+17` with
`s = (n−1)//2 + k − 8`, with the model loaded once. On a 3640 × 3640 px segment one offset takes ~60 s
(RTX‑class GPU; much slower on CPU), so a full −15…+15 sweep is ~30 min per direction on a GPU.

![depth sweep](docs/depth_sweep_strip_846B.jpg)
*One cell of the 846B segment at k = −9…+9: strokes are sharp only in a narrow depth range, and that
range changes from one region of the surface to another.*

### 3. Editor images and page

```bash
python scripts/export_previews.py work/sweep work/editor --kmin -15 --kmax 15 --direction forward --render work/render_47.zarr
python scripts/make_interface.py work/editor --name "PHerc0846B seed_3170 fwd" --kmin -15 --kmax 15 --file offsets.json \
    --tifxyz surface_in/ --render work/render_47.zarr
```

Open `work/editor/index.html` in the browser (double click; no web server needed).

With `--tifxyz` the page shows a **1 cm scale bar** (bottom left, can be hidden). The scale comes from the
median vertex spacing of the mesh and the voxel size of the scan, read from the render metadata (`--render`),
then from the `meta.json` of the surface; `--voxel-um` sets it by hand. Scans differ (8.64 µm, 9.362 µm…),
so the voxel size is never assumed: without it the page has no scale bar.

### 4. Set the offsets in the editor

- **left click** on a cell: k + 1, **right click**: k − 1, **middle click**: k = 0 (k from −15 to +15);
- each cell immediately shows the prediction **at its own depth**, so the whole segment can be scanned
  and assembled cell by cell;
- **Grid size** slider: 5 × 5 … 26 × 26 cells (existing offsets are resampled when the grid changes);
- **show: prediction / surface render**: the CT at the selected depth, to check that a cell stays on
  the papyrus sheet (fibres) rather than in a gap or another wrap, and to spot scan artefacts, folds
  or badly segmented areas;
- **show: ink over CT** with an **ink opacity** slider and an **ink colour**: the prediction drawn in colour
  on top of the surface render at the same depth, to see at once whether strokes follow the papyrus;
- **ink stretch**: display floor / ceiling of the ink probability (values below the floor are black, above
  the ceiling full ink), with presets *linear 0–1*, *floor 0.25* (Reader‑v3/v4) and *floor 0.5* (v8‑in), or
  custom values. Different models use different probability ranges; a floor of 0.25 also removes the weak
  background haze in the ink-over-CT view;
- **depth strip**: the hovered cell (with half a cell of context) at its neighbouring depths, ±8 voxels
  by step 2 or ±4 by step 1. A real letter keeps its shape over a few voxels and fades out progressively;
  if the shape exists at one depth only, or turns into a different letter 1–2 voxels away, the offset is
  probably inventing it;
- **⚠ warn at N vx** (default 10, about one sheet spacing at 8–9 µm; 0 = off): cells whose offset, or
  whose jump from a neighbouring cell, reaches N voxels get an orange frame. They may have moved onto the
  next wrap and should be checked on CT cross-sections before any reading is claimed;
- **mirror horizontal / vertical**, grid lines, k labels, contrast;
- the work is kept in the browser (localStorage); **Save** downloads the offsets:

```json
{ "surface": "PHerc0846B seed_3170_3561_6594_fwd",
  "reference": "k relative to the original surface, direction fwd",
  "grid": [15, 15],
  "decalages": { "D9": -11, "E9": -11, "G2": 6, "H11": 6, "M11": -5 },
  "warn_threshold_voxels": 10,
  "warnings": ["D9 (|k|=11, jump 11)", "D10 (|k|=10, jump 10)", "E9 (|k|=11, jump 11)"] }
```

Rows are letters (A…), columns numbers (1…); cells not listed stay at 0. `warnings` is informative
(`apply_offsets.py` ignores it) and travels with the offsets, so a reviewer sees which cells need checking.

### 5. New surface

```bash
python scripts/apply_offsets.py surface/ work/surface_corrected/ offsets.json
```

Every vertex is moved along its normal by the offset of its cell; offsets are blended between cells
with a Gaussian (`--blend`, 15 render pixels by default) so the mesh has no steps. The result is a normal
tifxyz (the input is never modified); `meta.json` records the grid and offsets. It can be opened in VC3D,
rendered, or used as the starting point of another round of the editor (k = 0 is then the corrected
surface).

### 6. Render and infer the corrected surface

```bash
vc_render_tifxyz --volume <volume> --segmentation work/surface_corrected --zarr-output work/corrected_28.zarr \
  --scale 1 --group-idx 0 --num-slices 28 --cache-gb 2
python -m vesuvius.ink_detection.inference.infer work/corrected_28.zarr argus-v3.pth work/pred/prediction.tif \
  --overlap 0.5 --blend-mode hann --direction forward
python scripts/make_views.py work/pred/prediction.tif work/corrected_28.zarr work/views --offsets offsets.json
python scripts/make_compare.py work/sweep/k_0/prediction.tif work/pred/prediction.tif work/compare \
  --before-label "original surface" --after-label "after depth offsets"
```

![annotated](docs/annotated_offsets_846B.jpg)
*Prediction on the corrected 846B surface with the 15 × 15 grid and the applied offsets (blue).*

### All in one

```bash
export VC_RENDER="./VC3D-xxxx-linux-x86_64.AppImage vc_render_tifxyz" CKPT=argus-v3.pth
bash pipeline.sh prepare surface/ work/ s3://.../volume.zarr/ forward
#   ... edit work/editor/index.html, Save -> offsets.json
bash pipeline.sh apply   surface/ work/ s3://.../volume.zarr/ offsets.json forward
```

---

## Notes and lessons learned

- **Direction.** Depending on how a segment was traced, the papyrus side read by the model may be the
  “forward” or the “reverse” layer order; run the sweep in both directions when unsure and use the one
  that shows strokes. Corrections must then be inferred in the same direction.
- **Whole-sheet jumps.** `shift_tifxyz.py surface/ surface_m10/ -10` (or +10) moves the whole surface to
  the neighbouring wrap; the editor can then be used again around it.
- **Fine-tuned checkpoints.** ink‑swarm `train.py --arch official` writes 264 weights, while the
  villa checkpoints store 508 keys (every weight also under an `.all_modules.` alias). Wrapping the
  fine-tune as `state_dict` makes `infer` load with `missing_keys=244` – part of the network silently
  stays uninitialised. `convert_inkswarm_checkpoint.py` writes a correct file (`missing_keys=0`).
- **Grid size.** Changing the grid in the editor resamples the offsets: each new cell takes the offset
  of the old cell under its centre (enlarging then going back restores the original grid exactly;
  shrinking keeps one value per large cell). The same offsets entered at 10 × 10 or 20 × 20 give the same
  surface within 0.08 voxel. `node tests/test_grid_resize.js interface/template.html` runs the check.
- **Limits.** The editor shows each cell at its own depth without the blending; the corrected surface is
  smoother at cell borders. The offsets are chosen by eye on the model output, so the tool can also make
  noise look letter-like. Use the depth strip (the letter must be stable over neighbouring depths), the
  sheet-spacing warnings (cross-sections of the CT must show the stretch under a letter on one papyrus
  layer, not on the next wrap), compare with the original surface and, when possible, with a second model
  (e.g. geometric mean of Reader‑v3 and Argus‑v3). Fewer degrees of freedom also help: a coarser grid, or
  one offset per text line rather than per cell. Thanks to the Vesuvius Discord community for these checks.
- **Memory.** A 47-layer render of a 3–4 k px surface needs a few GB; keep `--cache-gb` low on 16 GB
  machines.

## Credits

- Ink detection network and inference code: Vesuvius Challenge team, [ScrollPrize/villa](https://github.com/ScrollPrize/villa).
- Reader‑v3: domenicor046. Argus‑v3: ruiconte ([ink-swarm](https://github.com/ruiconte/ink-swarm)).
- Surface tracing and rendering: VC3D (volume-cartographer).
- Scan data: Vesuvius Challenge open data.

## License

Code: MIT (see `LICENSE`). Example images are derived from Vesuvius Challenge open data; check the data
terms before reusing them.
