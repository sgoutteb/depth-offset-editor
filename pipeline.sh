#!/usr/bin/env bash
# End-to-end example: tifxyz surface -> thick render -> depth sweep -> offset editor -> corrected tifxyz -> new inference.
# Run from the villa/vesuvius environment (it provides the `vesuvius` package and `python`).
#
#   bash pipeline.sh prepare <surface_dir> <work_dir> <volume_url> [forward|reverse]
#   (open <work_dir>/editor/index.html, set the offsets, click Save -> offsets.json)
#   bash pipeline.sh apply   <surface_dir> <work_dir> <volume_url> <offsets.json> [forward|reverse]
set -euo pipefail

VC_RENDER=${VC_RENDER:-vc_render_tifxyz}           # e.g. "./VC3D-...-linux-x86_64.AppImage vc_render_tifxyz"
CKPT=${CKPT:-argus-v3.pth}                         # https://huggingface.co/ruiconte/argus-v3
K=${K:-15}                                         # sweep range: -K..+K voxels
CACHE_GB=${CACHE_GB:-2}
HERE=$(cd "$(dirname "$0")" && pwd)

step=$1; SURF=$2; WORK=$3; VOL=$4
mkdir -p "$WORK"

if [ "$step" = prepare ]; then
  DIR=${5:-forward}
  NSL=$((2 * K + 17))                              # 17-layer model window + K voxels on each side
  if [ ! -d "$WORK/render_$NSL.zarr" ]; then
    $VC_RENDER --volume "$VOL" --segmentation "$SURF" --zarr-output "$WORK/render_$NSL.tmp.zarr" \
      --scale 1 --group-idx 0 --num-slices $NSL --cache-gb $CACHE_GB
    mv "$WORK/render_$NSL.tmp.zarr" "$WORK/render_$NSL.zarr"
  fi
  python "$HERE/scripts/depth_sweep.py" "$WORK/render_$NSL.zarr" "$CKPT" "$WORK/sweep" --kmin -$K --kmax $K --directions "$DIR"
  python "$HERE/scripts/export_previews.py" "$WORK/sweep" "$WORK/editor" --kmin -$K --kmax $K --direction "$DIR" --render "$WORK/render_$NSL.zarr"
  python "$HERE/scripts/make_interface.py" "$WORK/editor" --name "$(basename "$SURF") $DIR" --kmin -$K --kmax $K --file offsets.json
  echo "Open $WORK/editor/index.html"

elif [ "$step" = apply ]; then
  OFF=$5; DIR=${6:-forward}
  python "$HERE/scripts/apply_offsets.py" "$SURF" "$WORK/surface_corrected" "$OFF"
  rm -rf "$WORK/corrected_28.zarr"
  $VC_RENDER --volume "$VOL" --segmentation "$WORK/surface_corrected" --zarr-output "$WORK/corrected_28.zarr" \
    --scale 1 --group-idx 0 --num-slices 28 --cache-gb $CACHE_GB
  mkdir -p "$WORK/corrected_inference"
  python -m vesuvius.ink_detection.inference.infer "$WORK/corrected_28.zarr" "$CKPT" "$WORK/corrected_inference/prediction.tif" \
    --overlap 0.5 --blend-mode hann --direction "$DIR"
  python "$HERE/scripts/make_views.py" "$WORK/corrected_inference/prediction.tif" "$WORK/corrected_28.zarr" "$WORK/views" --offsets "$OFF"
  echo "Corrected surface: $WORK/surface_corrected   views: $WORK/views"
else
  echo "unknown step: $step (prepare | apply)"; exit 1
fi
