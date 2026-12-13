"""Camera discovery and capture for the live dashboard: raw MJPEG bytes, newest frame only.

- discover(): lists USB cameras from /dev/v4l/by-id and tags each as "pi" (drone camera: Pi Zero 2 W + IMX519 as a
  UVC webcam, shows as "UVC Camera" / "Pi Webcam"), "c270" (Logitech) or "other".
- Capture opens a camera with FOURCC MJPG and CAP_PROP_CONVERT_RGB=0, so each read returns the JPEG bytes the
  camera sent. Nothing is decoded for display: the stream forwards these bytes unchanged. Models decode only the
  newest frame, at half size (cv2.IMREAD_REDUCED_COLOR_2), when they are ready for one.
- A "test clip" source (looping JPEG files) stands in when no camera is plugged in.
- Settings (rotate 0/90/180/270, flip) are kept per camera kind in config.json next to src/.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "config.json")
TEST_CLIP = os.environ.get("TEST_CLIP") or (os.path.join(ROOT, "models", "testclip") if os.path.isdir(os.path.join(ROOT, "models", "testclip")) else os.path.join(ROOT, "images"))

# Preferred MJPEG modes per camera kind, best first (width, height, fps)
MODES = {
    "pi": [(1280, 720, 30)],
    "c270": [(1280, 720, 30), (1280, 960, 15), (960, 720, 30), (800, 600, 30), (640, 480, 30)],
    "other": [(1280, 720, 30), (640, 480, 30)],
}
DEFAULT_SETTINGS = {"rotate": 0, "flip": False}


def kind_of(name: str) -> str:
    n = name.lower()
    if "046d" in n or "logitech" in n or "c270" in n:
        return "c270"
    if "uvc_camera" in n or "pi_webcam" in n or "raspberry" in n or "uvc camera" in n or "pi webcam" in n:
        return "pi"
    return "other"


def discover() -> list[dict]:
    """USB cameras (video-index0 nodes only), drone camera first."""
    cams = []
    for p in sorted(glob.glob("/dev/v4l/by-id/*-video-index0")):
        name = os.path.basename(p)
        cams.append({"id": p, "name": re.sub(r"^usb-|-video-index0$", "", name), "kind": kind_of(name)})
    if not cams:  # no by-id links: fall back to UVC nodes found through sysfs
        for d in sorted(glob.glob("/sys/class/video4linux/video*")):
            try:
                drv = os.path.basename(os.path.realpath(os.path.join(d, "device", "driver")))
                name = open(os.path.join(d, "name")).read().strip()
                idx = int(open(os.path.join(d, "index")).read().strip())
            except OSError:
                continue
            if drv == "uvcvideo" and idx == 0:
                cams.append({"id": "/dev/" + os.path.basename(d), "name": name, "kind": kind_of(name)})
    cams.sort(key=lambda c: {"pi": 0, "c270": 1, "other": 2}[c["kind"]])
    return cams


def mjpeg_modes(dev: str) -> list[tuple[int, int, float]]:
    """MJPEG modes the device reports (v4l2-ctl), largest first; empty if unknown."""
    try:
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats-ext"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    modes, in_mjpg, size = [], False, None
    for line in out.splitlines():
        if "'" in line and "[" in line:
            in_mjpg = "MJPG" in line
        elif in_mjpg and "Size:" in line:
            m = re.search(r"(\d+)x(\d+)", line)
            size = (int(m.group(1)), int(m.group(2))) if m else None
        elif in_mjpg and size and "fps" in line:
            m = re.search(r"\(([\d.]+) fps\)", line)
            if m:
                modes.append((size[0], size[1], float(m.group(1))))
    return sorted(set(modes), key=lambda x: (x[0] * x[1], x[2]), reverse=True)


def load_settings() -> dict:
    try:
        return json.load(open(CONFIG))
    except (OSError, ValueError):
        return {}


def save_settings(cfg: dict) -> None:
    tmp = CONFIG + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=1)
    os.replace(tmp, CONFIG)


def camera_settings(kind: str) -> dict:
    return {**DEFAULT_SETTINGS, **load_settings().get("cameras", {}).get(kind, {})}


def decode_for_models(jpg: bytes, settings: dict, full_width: int) -> np.ndarray | None:
    """Decode a JPEG at about 640 px wide (half size for 1280-wide frames), then rotate/flip for the models."""
    buf = np.frombuffer(jpg, np.uint8)
    flag = cv2.IMREAD_REDUCED_COLOR_2 if full_width >= 1000 else cv2.IMREAD_COLOR
    img = cv2.imdecode(buf, flag)
    if img is None:
        return None
    rot = int(settings.get("rotate", 0)) % 360
    if rot:
        img = cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rot])
    if settings.get("flip"):
        img = cv2.flip(img, 1)
    return img


class Capture(threading.Thread):
    """Reads one source continuously and keeps only the newest JPEG (bytes, id, time)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.jpg: bytes | None = None
        self.frame_id = 0
        self.fps = 0.0
        self.source: dict | None = None   # {"id", "name", "kind"} of the open source
        self.mode: tuple | None = None    # (w, h, fps) actually delivered
        self.want: str | None = None      # device path, "test", or None (closed)
        self.error: str | None = None
        self._reopen = threading.Event()

    def open(self, want: str | None) -> None:
        self.want = want
        self._reopen.set()

    def latest(self) -> tuple[bytes | None, int]:
        with self.lock:
            return self.jpg, self.frame_id

    def run(self) -> None:
        while True:
            self._reopen.clear()
            want = self.want
            if not want:
                with self.lock:
                    self.jpg, self.source, self.mode, self.fps = None, None, None, 0.0
                self._reopen.wait(0.5)
                continue
            try:
                if want == "test":
                    self._run_test_clip()
                else:
                    self._run_camera(want)
            except Exception as e:  # noqa: BLE001 - camera unplugged etc.: report and retry
                self.error = f"{e.__class__.__name__}: {e}"
                with self.lock:
                    self.jpg, self.fps = None, 0.0
                self._reopen.wait(2)

    def _publish(self, jpg: bytes, t0: float, n: int) -> tuple[float, int]:
        with self.lock:
            self.jpg = jpg
            self.frame_id += 1
        n += 1
        if time.time() - t0 >= 2:
            self.fps = n / (time.time() - t0)
            return time.time(), 0
        return t0, n

    def _run_camera(self, dev: str) -> None:
        kind = kind_of(dev)
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {dev}")
        reported = mjpeg_modes(dev)
        tries = [m for m in MODES[kind] if not reported or any(r[:2] == m[:2] for r in reported)]
        if kind != "pi" and reported:            # "best MJPEG mode": largest the camera reports, at its top fps
            best = reported[0]
            tries = [(best[0], best[1], int(best[2]))] + tries
        chosen = None
        for w, h, fps in tries or MODES[kind]:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            if int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == w and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == h:
                chosen = (w, h, fps)
                break
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)      # raw JPEG bytes from read()
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
        self.mode = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     round(cap.get(cv2.CAP_PROP_FPS), 1), fourcc)
        self.source = {"id": dev, "name": os.path.basename(dev), "kind": kind, "asked": chosen}
        self.error = None if fourcc == "MJPG" else f"camera gave {fourcc}, not MJPG"
        t0, n, fails = time.time(), 0, 0
        try:
            while not self._reopen.is_set():
                ok, buf = cap.read()
                if not ok or buf is None:
                    fails += 1
                    if fails > 30 or not os.path.exists(dev):
                        raise RuntimeError(f"{dev}: no frames (unplugged?)")
                    time.sleep(0.05)
                    continue
                fails = 0
                if buf.ndim == 1 or (buf.ndim == 2 and buf.shape[0] == 1):
                    data = buf.tobytes()
                    if data[:2] != b"\xff\xd8":    # not a JPEG (some drivers prepend junk): skip it
                        continue
                else:                               # driver decoded anyway: encode once (fallback only)
                    data = cv2.imencode(".jpg", buf, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                t0, n = self._publish(data, t0, n)
        finally:
            cap.release()

    def _run_test_clip(self) -> None:
        """Loop the JPEGs in TEST_CLIP (a folder) at 30 fps: a stand-in when no camera is plugged in."""
        files = sorted(glob.glob(os.path.join(TEST_CLIP, "*.jpg")) + glob.glob(os.path.join(TEST_CLIP, "*.png")))
        if not files:
            raise RuntimeError(f"no test clip JPEGs in {TEST_CLIP}")
        frames = []
        for f in files:
            img = cv2.imread(f)
            img = cv2.resize(img, (1280, 720))
            frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
        self.mode = (1280, 720, 30, "MJPG (test clip)")
        self.source = {"id": "test", "name": f"test clip ({len(frames)} images)", "kind": "test"}
        self.error = None
        t0, n, i, nxt = time.time(), 0, 0, time.time()
        while not self._reopen.is_set():
            nxt += 1 / 30
            time.sleep(max(0.0, nxt - time.time()))
            t0, n = self._publish(frames[(i // 60) % len(frames)], t0, n)   # 2 s per image
            i += 1
