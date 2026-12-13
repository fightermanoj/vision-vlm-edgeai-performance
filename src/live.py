""""All models (live)": object detector + FastDepth 160x128 + Mirage caption on the newest camera frame, together.

Each model runs in its own worker and always takes the newest frame (decoded once, shared), so a slow model never
holds back a fast one. Splits decide where each model runs (the UNO Q has 4 A53 cores and an Adreno 702 GPU):
  A: detector CPU (cores 0-1, 2 threads) | FastDepth GPU (ncnn Vulkan) | Mirage CPU (cores 2-3)
  B: detector CPU (cores 0-1, 2 threads) | FastDepth CPU (ncnn, cores 0-1, 1 thread) | Mirage CPU (cores 2-3)
  C: detector GPU (ncnn Vulkan)          | FastDepth CPU (ncnn, cores 0-1, 2 threads) | Mirage CPU (cores 2-3)
Mirage runs in a child process pinned to cores 2-3 before its engine loads (its thread pool is sized at load time,
cactus' set_threads has no effect afterwards), and captions the newest frame about every 4 s.
"""
from __future__ import annotations

import collections
import multiprocessing as mp
import os
import threading
import time

import cv2
import numpy as np

import depth
import detectors
from camera import decode_for_models

SPLITS = {
    "A": {"label": "A: detector CPU, depth GPU, Mirage CPU (2 cores)", "det_gpu": False, "det_threads": 2,
          "depth": "fd_gpu", "depth_threads": 1},
    "B": {"label": "B: all on CPU (Mirage 2 cores)", "det_gpu": False, "det_threads": 2,
          "depth": "fd_ncnn_cpu", "depth_threads": 1},
    "C": {"label": "C: detector GPU, depth + Mirage CPU", "det_gpu": True, "det_threads": 1,
          "depth": "fd_ncnn_cpu", "depth_threads": 2},
}
DEFAULT_SPLIT = os.environ.get("LIVE_SPLIT", "A")
FAST_CORES = {0, 1}
MIRAGE_CORES = {2, 3}
CAPTION_EVERY_S = 4.0
CAPTION_OPTS = {"sections": ["scene"], "max_tokens": 96}
CAPTION_WIDTH = 320


class Frames:
    """Newest camera frame for the models: decoded once per frame id, shared by all workers."""

    def __init__(self, capture, settings_fn) -> None:
        self.capture, self.settings_fn = capture, settings_fn
        self.lock = threading.Lock()
        self.cache: tuple[int, np.ndarray] | None = None
        self.decode_ms = collections.deque(maxlen=30)

    def newest(self, after_id: int) -> tuple[np.ndarray | None, int]:
        jpg, fid = self.capture.latest()
        if jpg is None or fid <= after_id:
            return None, after_id
        with self.lock:
            if self.cache and self.cache[0] == fid:
                return self.cache[1], fid
            t = time.perf_counter()
            mode = self.capture.mode or (1280, 720)
            img = decode_for_models(jpg, self.settings_fn(), mode[0])
            self.decode_ms.append((time.perf_counter() - t) * 1000)
            if img is not None:
                self.cache = (fid, img)
            return img, fid


class Stat:
    """fps over the last 10 s of completions and mean latency of the last 20."""

    def __init__(self) -> None:
        self.done = collections.deque(maxlen=200)
        self.lat = collections.deque(maxlen=20)
        self.count = 0

    def add(self, ms: float) -> None:
        self.done.append(time.time())
        self.lat.append(ms)
        self.count += 1

    def snapshot(self) -> dict:
        now = time.time()
        recent = [t for t in self.done if now - t <= 10]
        fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
        if len(recent) == 1 and len(self.done) > 1:
            fps = 1.0 / max(1e-6, self.done[-1] - self.done[-2])
        return {"fps": round(fps, 2), "lat_ms": round(sum(self.lat) / len(self.lat)) if self.lat else None,
                "count": self.count}


def _pin(cores: set[int]) -> None:
    try:
        os.sched_setaffinity(0, cores)   # Linux: 0 = this thread; threads it creates later inherit it
    except (AttributeError, OSError):
        pass


def _mirage_worker(conn, cores) -> None:
    """Child process: pin to `cores`, load Mirage, caption each image sent through conn."""
    os.environ.setdefault("CACTUS_TELEMETRY", "0")
    try:
        os.sched_setaffinity(0, set(cores))
    except OSError:
        pass
    try:
        from cactus.agent import runtime
        runtime.set_threads(len(cores))
    except Exception:  # noqa: BLE001 - optional
        pass
    import cactus
    t = time.time()
    model = cactus.Mirage()
    conn.send({"ready": True, "load_s": round(time.time() - t, 2)})
    while True:
        rgb = conn.recv()
        if rgb is None:
            return
        t = time.perf_counter()
        try:
            out = model.describe(rgb, **CAPTION_OPTS)
            conn.send({"ms": (time.perf_counter() - t) * 1000, "out": out})
        except Exception as e:  # noqa: BLE001
            conn.send({"ms": (time.perf_counter() - t) * 1000, "error": str(e)})


def caption_text(out) -> str:
    if not isinstance(out, dict):
        return str(out)[:300]
    scene = out.get("scene")
    if isinstance(scene, dict) and scene:
        return " · ".join(f"{k}: {v}" for k, v in scene.items())
    if isinstance(scene, str) and scene:
        return scene
    return out.get("caption") or "(no caption)"


class LiveModels:
    """Starts/stops the three workers for one split; results are read by the server for the page."""

    def __init__(self, frames: Frames) -> None:
        self.frames = frames
        self.stop_evt = threading.Event()
        self.threads: list[threading.Thread] = []
        self.split = DEFAULT_SPLIT
        self.detector_key = "nanodet"
        self.active = False
        self.lock = threading.Lock()
        self._reset()
        self.mirage_proc = None
        self.mirage_conn = None

    def _reset(self) -> None:
        self.stats = {"detector": Stat(), "depth": Stat(), "mirage": Stat()}
        self.boxes: list[dict] = []
        self.boxes_frame = 0
        self.depth_jpg: bytes | None = None
        self.depth_info: dict | None = None
        self.caption: str | None = None
        self.caption_at = None
        self.labels = {"detector": None, "depth": None, "mirage": "Mirage caption (CPU cores 2-3)"}
        self.errors: dict[str, str] = {}
        self.started = None

    # ------------------------------------------------------------------ control
    def start(self, split: str | None = None, detector_key: str | None = None) -> None:
        self.stop()
        self.split = split or self.split
        self.detector_key = detector_key or self.detector_key
        self._reset()
        self.stop_evt.clear()
        self.started = time.time()
        self.active = True
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self._det_loop, self._depth_loop, self._mirage_loop)]
        for t in self.threads:
            t.start()

    def stop(self) -> None:
        if not self.active:
            return
        self.active = False
        self.stop_evt.set()
        for t in self.threads:
            t.join(timeout=10)
        self.threads = []

    def shutdown(self) -> None:
        self.stop()
        if self.mirage_proc is not None:
            try:
                self.mirage_conn.send(None)
            except Exception:  # noqa: BLE001
                pass
            self.mirage_proc.join(timeout=5)
            if self.mirage_proc.is_alive():
                self.mirage_proc.kill()
            self.mirage_proc = None

    # ------------------------------------------------------------------ workers
    def _det_loop(self) -> None:
        sp = SPLITS[self.split]
        _pin(FAST_CORES)
        try:
            det = detectors.load(self.detector_key, threads=sp["det_threads"], gpu=sp["det_gpu"])
        except Exception as e:  # noqa: BLE001
            self.errors["detector"] = f"load failed: {e}"
            return
        self.labels["detector"] = det.label
        last = 0
        try:
            while not self.stop_evt.is_set():
                img, fid = self.frames.newest(last)
                if img is None:
                    self.stop_evt.wait(0.005)
                    continue
                last = fid
                ms, boxes = detectors.timed(det, img)
                with self.lock:
                    self.boxes, self.boxes_frame = boxes, fid
                self.stats["detector"].add(ms)
        except Exception as e:  # noqa: BLE001
            self.errors["detector"] = str(e)
        finally:
            det.close()

    def _depth_loop(self) -> None:
        sp = SPLITS[self.split]
        _pin(FAST_CORES)
        key = sp["depth"]
        try:
            if key == "fd_gpu":
                run = depth.load("fd_gpu", threads=1)
                label = "FastDepth 160x128 on the GPU (ncnn Vulkan)"
            else:
                run = depth.load_ncnn_cpu(threads=sp["depth_threads"])
                label = f"FastDepth 160x128 on the CPU (ncnn, {sp['depth_threads']} thread{'s' if sp['depth_threads'] > 1 else ''})"
        except Exception as e:  # noqa: BLE001
            self.errors["depth"] = f"load failed: {e}"
            return
        self.labels["depth"] = label
        last = 0
        while not self.stop_evt.is_set():
            img, fid = self.frames.newest(last)
            if img is None:
                self.stop_evt.wait(0.005)
                continue
            last = fid
            try:
                t = time.perf_counter()
                d = run(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ms = (time.perf_counter() - t) * 1000
                h, w = img.shape[:2]
                col = depth.colorize(d, True, size=(w, h))
                jpg = cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                dh, dw = d.shape
                info = {"centre_m": round(float(np.median(d[dh // 2 - 4:dh // 2 + 4, dw // 2 - 4:dw // 2 + 4])), 2),
                        "min_m": round(float(np.percentile(d, 2)), 2), "max_m": round(float(np.percentile(d, 98)), 2)}
                with self.lock:
                    self.depth_jpg, self.depth_info = jpg, info
                self.stats["depth"].add(ms)
            except Exception as e:  # noqa: BLE001
                self.errors["depth"] = str(e)
                self.stop_evt.wait(1)

    def _ensure_mirage(self) -> bool:
        if self.mirage_proc is not None and self.mirage_proc.is_alive():
            return True
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        self.mirage_proc = ctx.Process(target=_mirage_worker, args=(child, sorted(MIRAGE_CORES)), daemon=True)
        self.mirage_proc.start()
        self.mirage_conn = parent
        if parent.poll(120):
            msg = parent.recv()
            return bool(msg.get("ready"))
        self.errors["mirage"] = "Mirage did not load within 120 s"
        return False

    def _mirage_loop(self) -> None:
        try:
            if not self._ensure_mirage():
                return
        except Exception as e:  # noqa: BLE001
            self.errors["mirage"] = f"load failed: {e}"
            return
        last, next_at = 0, 0.0
        while not self.stop_evt.is_set():
            if time.time() < next_at:
                self.stop_evt.wait(0.1)
                continue
            img, fid = self.frames.newest(last)
            if img is None:
                self.stop_evt.wait(0.05)
                continue
            last = fid
            h, w = img.shape[:2]
            small = cv2.cvtColor(cv2.resize(img, (CAPTION_WIDTH, CAPTION_WIDTH * h // w)), cv2.COLOR_BGR2RGB)
            started = time.time()
            self.mirage_conn.send(small)
            while not self.mirage_conn.poll(0.2):
                if not self.mirage_proc.is_alive():
                    self.errors["mirage"] = "Mirage process ended"
                    return
            res = self.mirage_conn.recv()
            if "error" in res:
                self.errors["mirage"] = res["error"]
            else:
                self.caption, self.caption_at = caption_text(res["out"]), time.time()
                self.stats["mirage"].add(res["ms"])
            next_at = started + CAPTION_EVERY_S

    # ------------------------------------------------------------------ state for the page
    def snapshot(self) -> dict:
        with self.lock:
            boxes, info = list(self.boxes), self.depth_info
        dec = self.frames.decode_ms
        return {"active": self.active, "split": self.split, "splits": {k: v["label"] for k, v in SPLITS.items()},
                "detector_key": self.detector_key, "labels": self.labels,
                "stats": {k: v.snapshot() for k, v in self.stats.items()},
                "boxes": boxes, "depth": info, "caption": self.caption,
                "caption_age_s": round(time.time() - self.caption_at, 1) if self.caption_at else None,
                "decode_ms": round(sum(dec) / len(dec), 1) if dec else None, "errors": self.errors,
                "running_s": round(time.time() - self.started, 1) if self.started and self.active else None}
