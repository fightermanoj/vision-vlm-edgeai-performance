import glob
import os
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")


def camera_path():
    if os.environ.get("CAMERA"):
        return os.environ["CAMERA"]
    usb = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))
    return usb[0] if usb else 0


def open_camera():
    cap = cv2.VideoCapture(camera_path(), cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(10):
        cap.read()
    return cap


def grab_frame():
    cap = open_camera()
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("could not read from camera, set CAMERA=/dev/videoN")
    return frame


def temperature():
    temps = [int(open(p).read()) / 1000 for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
    return max(temps) if temps else None


def summarize(latencies_ms):
    lat = np.array(latencies_ms)
    return {
        "mean_ms": round(float(lat.mean()), 1),
        "p50_ms": round(float(np.median(lat)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "fps": round(1000 / float(lat.mean()), 2),
    }


def timed(fn, runs, warmup=3):
    for _ in range(warmup):
        fn()
    lat = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        lat.append((time.perf_counter() - t) * 1000)
    return lat
