# vision-vlm-edgeai-performance

**How fast can an Arduino UNO Q see?** VLM and depth models benchmarked on-device, with a live dashboard.

> This experiment focused on two things running fully on the UNO Q, with no cloud:
> a small vision-language model (Cactus **Mirage**) and **monocular depth estimation** from a single webcam.

> [!NOTE]
> This is an **inference test only**: speed (latency, FPS) and resource use (CPU, RAM, temperature) on the UNO Q.
> It is **not** a model accuracy test. No accuracy or quality evaluation of the models has been done yet.
> Comments on output quality below are informal observations from the live camera.

![FastDepth running on the UNO Q](images/depth_fastdepth.jpg)

## Setup

| | |
|---|---|
| Board | Arduino UNO Q (Qualcomm QRB2210), Debian 13 |
| Camera | Logitech C270 HD USB webcam, 640×480, about 15 FPS |
| Test | Live camera frames of an indoor room, not saved images |
| Software | Python 3.13, every model on the board itself |

All numbers below were measured live on the board with the webcam plugged in.

## What hardware the UNO Q has

| Part | What it is | Useful for AI? |
|---|---|---|
| CPU | 4× Cortex-A53 at 2.0 GHz | Yes, this does all the work |
| RAM | 3.6 GB | Plenty, no model needed more than 600 MB |
| GPU | Adreno 702 (Vulkan, OpenCL) | Works, but slow (see below) |
| DSP | Hexagon, audio only | No |
| NPU | None | No |

There is no NPU, so everything runs on the CPU unless you push it to the small GPU.

## Mirage (vision-language model)

[Cactus Mirage](https://cactuscompute.com/blog/mirage) is a 51M parameter model (about 22 MB, 2-bit) that looks at an image and writes back objects, boxes, masks and a scene description.

| Setting | Input | Latency | FPS | CPU |
|---|---|---|---|---|
| Full description | 640×480 | 3.7 s | 0.27 | 98% |
| Full description | 320×240 | 3.3 s | 0.31 | 98% |
| Objects with masks | 640×480 | 3.7 s | 0.27 | 98% |
| Objects, boxes only | 320×240 | 3.2 s | 0.32 | 99% |
| Short caption | 320×240 | 1.6 s | 0.64 | 99% |

RAM stays around 220 MB and the board peaks near 50 °C with no throttling.

**CPU vs NPU**

| Where Mirage runs | Time per image | FPS |
|---|---|---|
| UNO Q CPU (measured) | 3.2 s | 0.3 |
| Phone NPU (Cactus' own number) | 74 ms | about 13 |

The UNO Q runs Mirage about 40× slower than a phone NPU. It works, but only for "look every few seconds" jobs.
It also makes confident mistakes in busy scenes (it once called a person in a hoodie a "horse" at 0.90).

**With a rate limit**

| Limit | Does it keep up? | CPU |
|---|---|---|
| 5 FPS | No, maxes out at 0.3 FPS | 98% |
| 1 FPS | No | 98% |
| 0.2 FPS (one frame every 5 s) | Yes | 34% (caption), 75% (objects) |

![Mirage objects](images/mirage_objects.jpg)

## Depth estimation

Depth models turn one camera image into a "how far away is each pixel" map. No second camera needed.

| Model | Input | Latency | FPS | Output |
|---|---|---|---|---|
| **FastDepth int8** (TFLite) | 256×256 | 39 ms | **25.8** | metres |
| FastDepth | 160×128 | 39 ms | 25.7 | metres |
| FastDepth | 256×256 | 109 ms | 9.2 | metres |
| FastDepth | 320×256 | 130 ms | 7.7 | metres |
| MiDaS v2.1 small | 256×256 | 696 ms | 1.4 | relative |
| Depth Anything V2 small int8 | 252×182 | 880 ms | 1.1 | relative |
| Depth Anything V2 small | 252×182 | 1.36 s | 0.7 | relative |

**Best pick: FastDepth int8.** It is about 55× faster than Mirage and gives distance in metres.
Its maps are rougher and it was trained on indoor rooms, so outdoor distances are not reliable.
Depth Anything V2 gives the cleanest maps but only relative depth, at about 1 FPS.

FastDepth int8 in the live dashboard:

| Limit | FPS reached | CPU | RAM |
|---|---|---|---|
| 5 FPS | 4.98 | 47% | 199 MB |
| 1 FPS | 1.0 | 13% | 199 MB |
| Unlimited | 15 (webcam max) | 67% | 199 MB |

| FastDepth | MiDaS | Depth Anything V2 |
|---|---|---|
| ![](images/depth_fastdepth.jpg) | ![](images/depth_midas.jpg) | ![](images/depth_anything_v2.jpg) |

## Can the GPU help?

We ran FastDepth on the Adreno 702 GPU with [ncnn](https://github.com/Tencent/ncnn) over Vulkan and compared it with the CPU.

| FastDepth input | ONNX Runtime CPU | ncnn CPU | ncnn GPU | GPU's CPU use |
|---|---|---|---|---|
| 160×128 | 43 ms (23 FPS) | **20 ms (50 FPS)** | 266 ms (3.8 FPS) | 0.5% |
| 256×256 | 108 ms (9.3 FPS) | **68 ms (15 FPS)** | 795 ms (1.3 FPS) | 0.2% |
| 320×256 | 126 ms (7.9 FPS) | **84 ms (12 FPS)** | 1.0 s (1.0 FPS) | 0.2% |

All three give the same depth (within a few millimetres).

- **The GPU is slower.** About 6–12× slower than the CPU. It only has one compute unit.
- **But it frees the CPU.** Running Mirage on the CPU and FastDepth on the GPU at the same time, Mirage did not slow down at all (2.95 s vs 2.78 s per image) and depth kept a steady 3.5 FPS.
- **Bonus find:** ncnn on the CPU is about 2× faster than ONNX Runtime for the same model.
- For Mirage itself the GPU is no help: its text generation was 16–25× slower on the GPU in our tests.

**So the GPU is useful as a second worker, not as a speed-up.**

## All models at once (live)

The dashboard mode **All models (live)** runs three models on the newest camera frame at the same time:
object boxes drawn on the video, FastDepth 160x128 beside it, and a Mirage caption under it every ~4 s.
Each model takes the newest frame when it is ready, so a slow model never holds back a fast one.

How the camera feed stays cheap:
- The camera is opened in MJPEG mode with `CAP_PROP_CONVERT_RGB=0`, so OpenCV hands over the JPEG bytes.
  The video stream forwards those bytes unchanged (no decode, no re-encode). Boxes and labels are drawn in
  the browser on top of it.
- The models decode only the newest frame, at half size (`IMREAD_REDUCED_COLOR_2`, 1280x720 to 640x360):
  about 7 ms.
- Mirage runs in its own process pinned to cores 2-3 (its thread count is fixed when it loads), so it
  can't take the cores the detector needs.

Detector: **NanoDet-m** (COCO, 80 classes, 320 px, ncnn). Arduino App Lab's own detector for the UNO Q (the Edge
Impulse "General purpose object detection - YoloX nano", 416 px, copied out of the App Lab image by
`download_models.sh`) runs at only 2.1 fps here (468 ms per frame), so it is a selectable option, not the default.
The App Lab face detector ("Lightweight-Face-Detection", 320x256) is also selectable: 147 ms per frame.

Splits, 2 minutes each, measured on the UNO Q with the 1280x720 test clip at 30 fps (no camera was plugged in;
`src/bench_live.py`, raw numbers in `results/live_splits.json`):

| Split | Boxes | Depth | Mirage captions | CPU | SoC temp (max) |
|---|---|---|---|---|---|
| **A** (default): detector CPU (2 cores), FastDepth GPU, Mirage CPU (2 cores) | **12.0 fps** (77 ms) | 3.1 fps (300 ms) | 1 per 4 s (2.5 s each) | 74% | 73 °C |
| B: all on CPU (FastDepth ncnn 1 thread) | 2.4 fps (411 ms) | 12.4 fps (59 ms) | 1 per 4 s (2.7 s) | 87% | 71 °C |
| C: detector GPU, FastDepth CPU (2 threads) | 3.6 fps (269 ms) | 15.5 fps (45 ms) | 1 per 4 s (2.5 s) | 73% | 73 °C |

Split A gives the smoothest boxes, so it is the default; B and C are buttons on the page. In B, FastDepth on the
same two cores runs as fast as it can and starves the detector. The GPU helps here only as a place to park the
model you care least about.

Cameras: the dashboard picks the **drone camera** (a Raspberry Pi Zero 2 W + IMX519 acting as a USB webcam:
"UVC Camera" / "Pi Webcam", MJPEG 1280x720 at 30 fps) when it is plugged in. Otherwise it uses the Logitech C270
in its best MJPEG mode. It rescans every 5 s, so the drone camera is picked up when it finishes booting (~30-40 s).
You can also pick a camera, rotate (0/90/180/270) and flip on the page (saved in `config.json`).

## Run it yourself

On an Arduino UNO Q (or any 64-bit ARM Linux board with a USB webcam):

```bash
git clone https://github.com/fightermanoj/vision-vlm-edgeai-performance.git
cd vision-vlm-edgeai-performance
./install.sh
./run.sh
```

Then open `http://<board-ip>:8000` (or `http://<hostname>.local:8000`) in a browser on the same network.
Press **Start**, pick a model, and pick a rate limit. Press **Stop** to turn the model and the webcam off.

- The first start downloads Mirage (about 22 MB). `install.sh` downloads MiDaS and Depth Anything (about 95 MB).
- The webcam is found automatically (drone camera first, then the C270). Pick one on the page, or start with `CAMERA=/dev/video0 ./run.sh`.
- No camera? Pick **Test clip** on the page (it loops the images in `models/testclip/`).
- To use another port, run `PORT=8080 ./run.sh`.

Run the benchmarks (results go into `results/`):

```bash
cd src
../venv/bin/python bench_mirage.py
../venv/bin/python bench_depth.py
../venv/bin/python bench_gpu.py
../venv/bin/python bench_mirage_gpu_depth.py
../venv/bin/python bench_live.py        # dashboard running, live splits A/B/C
```

Add `RUNS=5` in front of any of them for a quicker run.

## Folder structure

```
vision-vlm-edgeai-performance/
├── install.sh                  sets up Python and downloads models
├── run.sh                      starts the dashboard on port 8000
├── download_models.sh          MiDaS + Depth Anything
├── requirements.txt
├── src/
│   ├── server.py               dashboard backend
│   ├── camera.py               camera discovery, raw MJPEG capture, rotate/flip settings
│   ├── live.py                 All models (live): detector + depth + Mirage workers, splits
│   ├── detectors.py            NanoDet (ncnn) and the App Lab Edge Impulse detectors
│   ├── bench_live.py           live splits benchmark
│   ├── index.html              dashboard page
│   ├── depth.py                loads and runs the depth models
│   ├── common.py               camera, timing and temperature helpers
│   ├── bench_mirage.py         Mirage benchmark
│   ├── bench_depth.py          depth model benchmark
│   ├── bench_gpu.py            CPU vs GPU benchmark
│   └── bench_mirage_gpu_depth.py   Mirage + GPU depth at the same time
├── models/fastdepth/           FastDepth models (ONNX, TFLite, ncnn)
├── models/nanodet/             NanoDet-m (ncnn)
├── results/                    raw benchmark results (JSON)
└── images/
```

## License

The code in this repo is under the [MIT License](LICENSE).

The models have their own licenses:

| Model | License | Source |
|---|---|---|
| Mirage | Apache-2.0 | [Cactus-Compute/mirage](https://huggingface.co/Cactus-Compute/mirage) |
| FastDepth | MIT | [dwofk/fast-depth](https://github.com/dwofk/fast-depth), converted by [PINTO model zoo](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/146_FastDepth) |
| MiDaS v2.1 small | MIT | [isl-org/MiDaS](https://github.com/isl-org/MiDaS) |
| NanoDet-m | Apache-2.0 | [RangiLyu/nanodet](https://github.com/RangiLyu/nanodet), ncnn files from [nihui/ncnn-assets](https://github.com/nihui/ncnn-assets) |
| YOLOX-nano, Lightweight Face Detection (Edge Impulse .eim) | see App Lab | shipped with Arduino App Lab; copied from its runner image, not redistributed here |
| Depth Anything V2 small | Apache-2.0 | [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small) |
