import json
import os

import cv2
import numpy as np
import psutil

import depth
from common import RESULTS, grab_frame, summarize, temperature, timed

RUNS = int(os.environ.get("RUNS", 30))
os.makedirs(RESULTS, exist_ok=True)

frame = grab_frame()
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
results = []

for key, m in depth.available().items():
    infer = depth.load(key)
    psutil.cpu_percent(None)
    lat = timed(lambda: infer(rgb), RUNS)
    d = infer(rgb)
    row = {"model": key, "label": m["label"], "runtime": m["runtime"], "input": "x".join(map(str, m["size"])),
           **summarize(lat), "cpu_pct": psutil.cpu_percent(None),
           "ram_mb": round(psutil.Process().memory_info().rss / 2**20), "temp_c": temperature()}
    results.append(row)
    print(row, flush=True)
    cv2.imwrite(os.path.join(RESULTS, f"depth_{key}.jpg"), np.hstack([frame, depth.colorize(d, m["metric"])]))

json.dump(results, open(os.path.join(RESULTS, "depth.json"), "w"), indent=1)
