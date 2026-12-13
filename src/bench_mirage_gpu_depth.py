import json
import os
import threading
import time

import cactus
import cv2
import numpy as np
import psutil

import depth
from common import RESULTS, grab_frame

RUNS = int(os.environ.get("RUNS", 8))

rgb = cv2.cvtColor(grab_frame(), cv2.COLOR_BGR2RGB)
small = cv2.resize(rgb, (320, 240))
mirage = cactus.Mirage()
gpu_depth = depth.load("fd_gpu", threads=1)


def mirage_runs():
    mirage.describe(small, sections=["objects"], fields=["bbox", "score"])
    lat = []
    for _ in range(RUNS):
        t = time.perf_counter()
        mirage.describe(small, sections=["objects"], fields=["bbox", "score"])
        lat.append((time.perf_counter() - t) * 1000)
    return round(float(np.mean(lat)))


depth_lat, stop = [], threading.Event()


def depth_loop():
    while not stop.is_set():
        t = time.perf_counter()
        gpu_depth(rgb)
        depth_lat.append((time.perf_counter() - t) * 1000)


gpu_depth(rgb)
psutil.cpu_percent(None)
alone = mirage_runs()
cpu_alone = psutil.cpu_percent(None)

worker = threading.Thread(target=depth_loop)
t0 = time.time()
worker.start()
together = mirage_runs()
stop.set()
worker.join()
cpu_together = psutil.cpu_percent(None)

results = {
    "mirage_alone_ms": alone, "mirage_alone_cpu_pct": cpu_alone,
    "mirage_with_gpu_depth_ms": together, "cpu_pct_together": cpu_together,
    "gpu_depth_ms": round(float(np.mean(depth_lat)), 1), "gpu_depth_fps": round(len(depth_lat) / (time.time() - t0), 2),
}
print(results)
os.makedirs(RESULTS, exist_ok=True)
json.dump(results, open(os.path.join(RESULTS, "mirage_plus_gpu_depth.json"), "w"), indent=1)
