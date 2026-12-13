import collections
import glob
import os
import threading
import time

import cactus
import cv2
import numpy as np
import psutil
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

import depth
from common import open_camera, temperature

MIRAGE_MODES = {
    "caption": {"label": "Mirage caption", "width": 320, "opts": {"sections": ["scene"], "max_tokens": 96}},
    "objects": {"label": "Mirage objects", "width": 320, "opts": {"sections": ["objects"], "fields": ["bbox", "score", "mask"], "mask_format": "polygons"}},
    "full": {"label": "Mirage full", "width": 640, "opts": {}},
}
DEPTH_MODES = depth.available()
MODES = {**{k: m["label"] for k, m in MIRAGE_MODES.items()}, **{k: m["label"] for k, m in DEPTH_MODES.items()}}
RATE_LIMITS = {"off": None, "5": 5.0, "1": 1.0, "0.2": 0.2}
YELLOW = (60, 200, 255)

state = {
    "running": False, "mode": "fd_int8" if "fd_int8" in DEPTH_MODES else "objects", "limit": "5",
    "frame": None, "frame_id": 0, "cam_fps": 0.0, "result": None, "depth_img": None, "error": None,
    "cpu": [0.0] * psutil.cpu_count(), "cpu_hist": collections.deque(maxlen=10),
    "lat": collections.deque(maxlen=30), "done_at": collections.deque(maxlen=30), "busy": collections.deque(maxlen=30),
    "last_cycle": None, "count": 0, "load_s": None,
}
lock = threading.Lock()
proc = psutil.Process()
depth_runners = {}


def reset_stats():
    for k in ("lat", "done_at", "busy"):
        state[k].clear()
    state["last_cycle"] = None


def camera_loop():
    cap, next_at, n, t0 = None, 0.0, 0, time.time()
    while True:
        if not state["running"]:
            if cap is not None:
                cap.release()
                cap = None
                with lock:
                    state["frame"] = None
                state["cam_fps"] = 0.0
            time.sleep(0.2)
            continue
        if cap is None:
            cap = open_camera()
            n, t0 = 0, time.time()
        limit = RATE_LIMITS[state["limit"]]
        now = time.time()
        if limit and now < next_at:
            cap.grab()
            continue
        next_at = max(next_at, now - 1 / limit) + 1 / limit if limit else now
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.2)
            continue
        with lock:
            state["frame"] = frame
            state["frame_id"] += 1
        n += 1
        if time.time() - t0 >= 2:
            state["cam_fps"] = n / (time.time() - t0)
            n, t0 = 0, time.time()


def cpu_loop():
    while True:
        per_core = psutil.cpu_percent(interval=1, percpu=True)
        state["cpu"] = per_core
        state["cpu_hist"].append(sum(per_core) / len(per_core))


def run_depth(key, frame):
    if key not in depth_runners:
        depth_runners[key] = depth.load(key)
    m = DEPTH_MODES[key]
    t = time.perf_counter()
    d = depth_runners[key](cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ms = (time.perf_counter() - t) * 1000
    h, w = d.shape
    state["depth_img"] = (key, depth.colorize(d, m["metric"]))
    return ms, {"depth": {
        "model": m["label"],
        "unit": "m" if m["metric"] else "",
        "centre": round(float(np.median(d[h // 2 - 4:h // 2 + 4, w // 2 - 4:w // 2 + 4])), 2),
        "min": round(float(np.percentile(d, 2)), 2),
        "max": round(float(np.percentile(d, 98)), 2),
    }}


def run_mirage(model, key, frame):
    m = MIRAGE_MODES[key]
    w = m["width"]
    rgb = cv2.cvtColor(cv2.resize(frame, (w, w * 3 // 4)), cv2.COLOR_BGR2RGB)
    t = time.perf_counter()
    out = model.describe(rgb, **m["opts"])
    return (time.perf_counter() - t) * 1000, out


def inference_loop():
    t = time.time()
    model = cactus.Mirage()
    state["load_s"] = round(time.time() - t, 2)
    last_id = -1
    while True:
        with lock:
            frame, fid = state["frame"], state["frame_id"]
        if frame is None or not state["running"] or fid == last_id:
            time.sleep(0.01)
            continue
        last_id = fid
        started = time.time()
        key = state["mode"]
        try:
            ms, out = run_depth(key, frame) if key in DEPTH_MODES else run_mirage(model, key, frame)
            state["result"] = {"mode": key, "data": out}
            state["lat"].append(ms)
            state["done_at"].append(time.time())
            state["count"] += 1
            state["error"] = None
            if state["last_cycle"]:
                state["busy"].append((ms / 1000, started - state["last_cycle"]))
            state["last_cycle"] = started
        except Exception as e:
            state["error"] = str(e)
            time.sleep(1)


def label(img, text, x, y):
    cv2.rectangle(img, (x, y - 20), (x + 9 * len(text), y), YELLOW, -1)
    cv2.putText(img, text, (x + 3, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)


def draw_depth(frame, info, key):
    h, w = frame.shape[:2]
    cv2.drawMarker(frame, (w // 2, h // 2), YELLOW, cv2.MARKER_CROSS, 24, 2)
    label(frame, f"centre {info['centre']} {info['unit']}".strip(), w // 2 + 14, h // 2 - 6)
    img = state["depth_img"]
    return np.hstack([frame, img[1] if img and img[0] == key else np.zeros_like(frame)])


def draw_objects(frame, objects):
    h, w = frame.shape[:2]
    for o in objects or []:
        mask = o.get("mask")
        if isinstance(mask, list) and mask:
            polys = mask if isinstance(mask[0], list) else [mask]
            pts = [np.array(p[:len(p) // 2 * 2], np.float32).reshape(-1, 2) * (w / 1000, h / 1000) for p in polys if len(p) >= 6]
            if pts:
                layer = frame.copy()
                cv2.fillPoly(layer, [p.astype(np.int32) for p in pts], (232, 140, 40))
                frame = cv2.addWeighted(layer, 0.3, frame, 0.7, 0)
        box = o.get("bbox")
        if box and len(box) == 4:
            x1, y1, x2, y2 = (int(v * s / 1000) for v, s in zip(box, (w, h, w, h)))
            cv2.rectangle(frame, (x1, y1), (x2, y2), YELLOW, 2)
            label(frame, f"{o.get('name', '?')} {o.get('score', 0):.2f}", x1, max(y1, 20))
    return frame


def overlay(frame):
    res = state["result"]
    if not res:
        return frame
    if "depth" in res["data"]:
        return draw_depth(frame, res["data"]["depth"], res["mode"])
    return draw_objects(frame, res["data"].get("objects"))


def off_image():
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(img, "Camera off", (215, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(img, "press Start", (255, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


OFF_JPG = off_image()


def mjpeg():
    while True:
        with lock:
            frame = None if state["frame"] is None else state["frame"].copy()
        jpg = OFF_JPG if frame is None else cv2.imencode(".jpg", overlay(frame), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        limit = RATE_LIMITS[state["limit"]]
        time.sleep(1 if frame is None else 1 / min(15, limit or 15))


app = FastAPI()


@app.on_event("startup")
def startup():
    for loop in (camera_loop, inference_loop, cpu_loop):
        threading.Thread(target=loop, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(os.path.dirname(__file__), "index.html")).read()


@app.get("/stream")
def stream():
    return StreamingResponse(mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/metrics")
def metrics():
    lat, done = list(state["lat"]), list(state["done_at"])
    fps = (len(done) - 1) / (done[-1] - done[0]) if len(done) > 1 else 0
    busy = list(state["busy"])
    hist = list(state["cpu_hist"])
    limit = RATE_LIMITS[state["limit"]]
    mem = psutil.virtual_memory()
    freqs = [int(open(p).read()) // 1000 for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq"))]
    return {
        "running": state["running"], "mode": state["mode"], "modes": MODES, "is_depth": state["mode"] in DEPTH_MODES,
        "limit": state["limit"], "limits": list(RATE_LIMITS), "target_fps": limit,
        "loaded": state["load_s"] is not None, "load_s": state["load_s"], "count": state["count"],
        "fps": round(fps, 2), "cam_fps": round(state["cam_fps"], 1),
        "lat_last": round(lat[-1]) if lat else None, "lat_avg": round(sum(lat) / len(lat)) if lat else None,
        "lat_hist": [round(x) for x in lat],
        "busy_pct": round(100 * sum(b[0] for b in busy) / sum(b[1] for b in busy), 1) if busy else None,
        "keeping_up": fps >= limit * 0.9 if limit and fps and state["running"] else None,
        "cpu": state["cpu"], "cpu_total": round(sum(hist) / len(hist), 1) if hist else None,
        "load1": round(os.getloadavg()[0], 2), "freq_mhz": freqs, "temp_c": temperature(),
        "rss_mb": round(proc.memory_info().rss / 2**20), "mem_used_mb": round(mem.used / 2**20), "mem_total_mb": round(mem.total / 2**20),
        "result": state["result"], "error": state["error"],
    }


@app.post("/api/run/{action}")
def run(action: str):
    if action in ("start", "stop"):
        state["running"] = action == "start"
        state["result"] = None
        reset_stats()
    return {"running": state["running"]}


@app.post("/api/mode/{mode}")
def set_mode(mode: str):
    if mode in MODES:
        state["mode"] = mode
        state["result"] = None
        state["depth_img"] = None
        reset_stats()
    return {"mode": state["mode"]}


@app.post("/api/limit/{limit}")
def set_limit(limit: str):
    if limit in RATE_LIMITS:
        state["limit"] = limit
        state["cpu_hist"].clear()
        reset_stats()
    return {"limit": state["limit"]}
