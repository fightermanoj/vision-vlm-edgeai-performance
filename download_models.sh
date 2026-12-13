#!/bin/bash
set -e
cd "$(dirname "$0")/models"
mkdir -p extra
get() { [ -s "extra/$1" ] || { echo "downloading $1"; curl -fL --progress-bar -o "extra/$1" "$2"; }; }
get depth_anything_v2_small_int8.onnx https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx
get midas_v21_small.onnx https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx
