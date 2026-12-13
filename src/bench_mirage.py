import json
import os
import time

import cactus
import cv2
import psutil

from common import RESULTS, open_camera, summarize, temperature

SETTINGS = [
    ("full_640", 640, {}),
    ("full_320", 320, {}),
    ("objects_640", 640, {"sections": ["objects"]}),
    ("objects_bbox_320", 320, {"sections": ["objects"], "fields": ["bbox", "score"]}),
    ("caption_320", 320, {"sections": ["scene"], "max_tokens": 96}),
]
RUNS = int(os.environ.get("RUNS", 20))

cap = open_camera()
t = time.time()
model = cactus.Mirage()
results = {"model_load_s": round(time.time() - t, 2), "runs": RUNS, "settings": []}

for name, width, opts in SETTINGS:
    def frame():
        _, f = cap.read()
        return cv2.cvtColor(cv2.resize(f, (width, width * 3 // 4)), cv2.COLOR_BGR2RGB)

    model.describe(frame(), **opts)
    lat = []
    psutil.cpu_percent(None)
    for _ in range(RUNS):
        img = frame()
        t = time.perf_counter()
        out = model.describe(img, **opts)
        lat.append((time.perf_counter() - t) * 1000)
    row = {"name": name, "input": f"{width}x{width * 3 // 4}", **summarize(lat),
           "cpu_pct": psutil.cpu_percent(None), "ram_mb": round(psutil.Process().memory_info().rss / 2**20),
           "temp_c": temperature(), "sample_output": out}
    results["settings"].append(row)
    print(name, {k: v for k, v in row.items() if k != "sample_output"}, flush=True)

cap.release()
os.makedirs(RESULTS, exist_ok=True)
json.dump(results, open(os.path.join(RESULTS, "mirage.json"), "w"), indent=1, default=str)
