#!/bin/bash
set -e
cd "$(dirname "$0")/models"
mkdir -p extra
get() { [ -s "extra/$1" ] || { echo "downloading $1"; curl -fL --progress-bar -o "extra/$1" "$2"; }; }
get depth_anything_v2_small_int8.onnx https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx
get midas_v21_small.onnx https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx

# Edge Impulse models that Arduino App Lab ships for the UNO Q (YOLOX-nano object detection, face detection).
# They sit inside the App Lab runner image; copy them out (no container is run). Skipped if Docker is missing.
mkdir -p ei
if command -v docker >/dev/null 2>&1 && docker image inspect ghcr.io/arduino/app-bricks/ei-models-runner:0.13.2 >/dev/null 2>&1; then
  if [ ! -s ei/yolo-x-nano.eim ] || [ ! -s ei/lw-face-det.eim ]; then
    echo "copying Edge Impulse models out of the App Lab image"
    cid=$(docker create ghcr.io/arduino/app-bricks/ei-models-runner:0.13.2)
    docker cp "$cid:/models/ootb/ei/yolo-x-nano.eim" ei/ && docker cp "$cid:/models/ootb/ei/lw-face-det.eim" ei/ || true
    docker rm "$cid" >/dev/null
    chmod +x ei/*.eim 2>/dev/null || true
  fi
else
  echo "App Lab ei-models-runner image not found: Edge Impulse detectors skipped (NanoDet still works)"
fi

# Test clip for the dashboard when no camera is plugged in: the README images plus two OpenCV sample photos
# (people, a ball) so the object boxes have something to find.
mkdir -p testclip
cp -n ../images/*.jpg testclip/ 2>/dev/null || true
[ -s testclip/messi5.jpg ] || curl -fsSL -o testclip/messi5.jpg https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/messi5.jpg || true
[ -s testclip/basketball1.png ] || curl -fsSL -o testclip/basketball1.png https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/basketball1.png || true
