"""Object detectors for the live models mode. Each returns boxes as fractions (0-1) of the input frame.

- nanodet: NanoDet-m (COCO, 80 classes) at 320 px through ncnn, CPU or Vulkan GPU. The default: about 52 ms on
  4 CPU threads on the UNO Q.
- ei_yolox / ei_face: the Edge Impulse models that Arduino App Lab ships for the UNO Q ("General purpose object
  detection - YoloX nano", 416 px, and "Lightweight-Face-Detection", 320x256), run outside App Lab with the
  edge_impulse_linux SDK. They are copied out of the ghcr.io/arduino/app-bricks/ei-models-runner image by
  download_models.sh. Measured on the UNO Q: YOLOX-nano 468 ms per frame (2.1 fps), face 147 ms.
"""
from __future__ import annotations

import os
import sys
import time
import types

import numpy as np

from common import MODELS

NANODET_DIR = os.path.join(MODELS, "nanodet")
EI_DIR = os.path.join(MODELS, "ei")

DETECTORS = {
    "nanodet": {"label": "NanoDet-m 320 (COCO, ncnn)", "file": os.path.join(NANODET_DIR, "nanodet_m.bin")},
    "ei_yolox": {"label": "YOLOX-nano 416 (Edge Impulse, App Lab)", "file": os.path.join(EI_DIR, "yolo-x-nano.eim")},
    "ei_face": {"label": "Lightweight Face Detection (Edge Impulse, App Lab)", "file": os.path.join(EI_DIR, "lw-face-det.eim")},
}


def available() -> dict:
    return {k: v for k, v in DETECTORS.items() if os.path.exists(v["file"])}


class NanoDet:
    """ncnn model zoo NanoDet with the weights from models/nanodet (no download at run time)."""

    def __init__(self, threads: int = 4, gpu: bool = False, size: int = 320, threshold: float = 0.4) -> None:
        import ncnn.model_zoo.nanodet as zoo
        zoo.get_model_file = lambda name: os.path.join(NANODET_DIR, name)
        self.net = zoo.NanoDet(target_size=size, prob_threshold=threshold, num_threads=threads, use_gpu=gpu)
        self.names = self.net.class_names
        self.label = DETECTORS["nanodet"]["label"] + (" GPU" if gpu else f" CPU {threads} threads")

    def __call__(self, bgr: np.ndarray) -> list[dict]:
        h, w = bgr.shape[:2]
        out = []
        for o in self.net(bgr):
            out.append({"name": self.names[int(o.label)], "score": round(float(o.prob), 2),
                        "box": [round(float(o.rect.x) / w, 4), round(float(o.rect.y) / h, 4),
                                round(float(o.rect.w) / w, 4), round(float(o.rect.h) / h, 4)]})
        return out

    def close(self) -> None:
        self.net = None


class EIDetector:
    """An Edge Impulse .eim object-detection model through the edge_impulse_linux SDK (runs as a child process)."""

    def __init__(self, key: str) -> None:
        sys.modules.setdefault("pyaudio", types.ModuleType("pyaudio"))   # the SDK imports pyaudio; audio is unused
        from edge_impulse_linux.image import ImageImpulseRunner
        self.runner = ImageImpulseRunner(DETECTORS[key]["file"])
        info = self.runner.init()
        p = info["model_parameters"]
        self.size = (p["image_input_width"], p["image_input_height"])
        self.label = f"{DETECTORS[key]['label']}: project \"{info.get('project', {}).get('name')}\""

    def __call__(self, bgr: np.ndarray) -> list[dict]:
        import cv2
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        feats, cropped = self.runner.get_features_from_image_auto_studio_settings(rgb)
        res = self.runner.classify(feats)
        ch, cw = cropped.shape[:2]
        h, w = bgr.shape[:2]
        # cropped = the model input (fit-longest letterbox or squash): map its pixel boxes back to frame fractions
        sx, sy = w / cw, h / ch
        fit = max(w, h) / max(cw, ch)
        out = []
        for b in res["result"].get("bounding_boxes", []):
            if abs(sx - sy) > 1e-3 and cw == ch:   # letterboxed square input (fit-longest)
                ox, oy = (max(w, h) - w) / 2, (max(w, h) - h) / 2
                x, y = b["x"] * fit - ox, b["y"] * fit - oy
                bw, bh = b["width"] * fit, b["height"] * fit
            else:
                x, y, bw, bh = b["x"] * sx, b["y"] * sy, b["width"] * sx, b["height"] * sy
            out.append({"name": b["label"], "score": round(float(b["value"]), 2),
                        "box": [round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4)]})
        return out

    def close(self) -> None:
        try:
            self.runner.stop()
        except Exception:  # noqa: BLE001
            pass


def load(key: str, threads: int = 4, gpu: bool = False):
    if key == "nanodet":
        return NanoDet(threads=threads, gpu=gpu)
    return EIDetector(key)


def timed(det, bgr) -> tuple[float, list[dict]]:
    t = time.perf_counter()
    out = det(bgr)
    return (time.perf_counter() - t) * 1000, out
