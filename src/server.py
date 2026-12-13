"""UNO Q vision dashboard (port 8000): live camera + Mirage, depth models and "All models (live)".

Camera: raw MJPEG from the camera is forwarded unchanged to /stream (no decode, no re-encode); the page draws boxes
and labels as an overlay from /api/metrics. Models decode only the newest frame, at half size. The drone camera
(Pi Zero 2 W + IMX519 as a UVC webcam) is preferred when plugged in; otherwise the Logitech C270. See camera.py.
"""
import collections
import glob
import json
import os
import threading
import time
import urllib.request

import cactus
import cv2
import numpy as np
import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

import camera
import depth
import detectors
import live as live_mod
from common import temperature

MIRAGE_MODES = {
    "caption": {"label": "Mirage caption", "width": 320, "opts": {"sections": ["scene"], "max_tokens": 96}},
    "objects": {"label": "Mirage objects", "width": 320, "opts": {"sections": ["objects"], "fields": ["bbox", "score", "mask"], "mask_format": "polygons"}},
    "full": {"label": "Mirage full", "width": 640, "opts": {}},
}
DEPTH_MODES = depth.available()
LIVE_MODE = {"live": "All models (live)"}
MODES = {**LIVE_MODE, **{k: m["label"] for k, m in MIRAGE_MODES.items()}, **{k: m["label"] for k, m in DEPTH_MODES.items()}}
RATE_LIMITS = {"off": None, "5": 5.0, "1": 1.0, "0.2": 0.2}
GAJA_DASHBOARD = os.environ.get("GAJA_DASHBOARD", "http://127.0.0.1:8100")

state = {
    "running": False, "mode": "fd_int8" if "fd_int8" in DEPTH_MODES else "objects", "limit": "5",
    "result": None, "depth_jpg": None, "error": None,
    "cpu": [0.0] * psutil.cpu_count(), "cpu_hist": collections.deque(maxlen=10),
    "lat": collections.deque(maxlen=30), "done_at": collections.deque(maxlen=30), "busy": collections.deque(maxlen=30),
    "last_cycle": None, "count": 0, "load_s": None,
    "cam_choice": os.environ.get("CAMERA") or camera.load_settings().get("choice", "auto"), "cams": [],
    "sim_active": False,
}
proc = psutil.Process()
depth_runners = {}
CAP = camera.Capture()


def current_settings() -> dict:
    src = CAP.source or {}
    return camera.camera_settings(src.get("kind", "other"))


FRAMES = live_mod.Frames(CAP, current_settings)
LIVE = live_mod.LiveModels(FRAMES)


def reset_stats():
    for k in ("lat", "done_at", "busy"):
        state[k].clear()
    state["last_cycle"] = None


# ---------------------------------------------------------------------------------------------- camera choice
def wanted_source() -> str | None:
    """Device to open now: the manual choice if present, else (auto) the drone camera, else the C270, else any."""
    if not state["running"]:
        return None
    cams = state["cams"]
    choice = state["cam_choice"]
    if choice == "test":
        return "test"
    if choice != "auto" and (any(c["id"] == choice for c in cams) or (choice.startswith("/dev/") and os.path.exists(choice))):
        return choice                      # a listed camera, or a device path given with CAMERA=/dev/videoN
    return cams[0]["id"] if cams else None   # auto (or the chosen camera is unplugged); discover() sorts pi first


def camera_watch_loop():
    """Every 5 s: rescan cameras; (re)open the wanted one (auto switches to the drone camera when it appears)."""
    while True:
        try:
            state["cams"] = camera.discover()
            want = wanted_source()
            if want != CAP.want:
                CAP.open(want)
        except Exception as e:  # noqa: BLE001
            state["error"] = f"camera scan: {e}"
        time.sleep(5)


def reopen_now():
    state["cams"] = camera.discover()
    want = wanted_source()
    if want != CAP.want:
        CAP.open(want)


def sim_watch_loop():
    """Is a GAJA Simulate (port 8100) flying right now? Both on the UNO Q at once would fight for the CPU."""
    while True:
        try:
            with urllib.request.urlopen(GAJA_DASHBOARD + "/api/state", timeout=2) as r:
                s = (json.loads(r.read()) or {}).get("session") or {}
            state["sim_active"] = s.get("phase") in ("starting", "flying")
        except Exception:  # noqa: BLE001 - 8100 not running: no conflict
            state["sim_active"] = False
        time.sleep(3)


def cpu_loop():
    while True:
        per_core = psutil.cpu_percent(interval=1, percpu=True)
        state["cpu"] = per_core
        state["cpu_hist"].append(sum(per_core) / len(per_core))


# ---------------------------------------------------------------------------------------------- classic modes
def run_depth(key, frame):
    if key not in depth_runners:
        depth_runners[key] = depth.load(key)
    m = DEPTH_MODES[key]
    t = time.perf_counter()
    d = depth_runners[key](cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    ms = (time.perf_counter() - t) * 1000
    h, w = d.shape
    fh, fw = frame.shape[:2]
    state["depth_jpg"] = cv2.imencode(".jpg", depth.colorize(d, m["metric"], size=(fw, fh)),
                                      [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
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
    fh, fw = frame.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(frame, (w, w * fh // fw)), cv2.COLOR_BGR2RGB)
    t = time.perf_counter()
    out = model.describe(rgb, **m["opts"])
    return (time.perf_counter() - t) * 1000, out


def inference_loop():
    t = time.time()
    model = cactus.Mirage()
    state["load_s"] = round(time.time() - t, 2)
    last_id, next_at = 0, 0.0
    while True:
        key = state["mode"]
        if not state["running"] or key == "live":
            time.sleep(0.05)
            continue
        limit = RATE_LIMITS[state["limit"]]
        if limit and time.time() < next_at:
            time.sleep(0.005)
            continue
        frame, fid = FRAMES.newest(last_id)
        if frame is None:
            time.sleep(0.01)
            continue
        last_id = fid
        started = time.time()
        next_at = max(next_at, started - 1 / limit) + 1 / limit if limit else started
        try:
            ms, out = run_depth(key, frame) if key in DEPTH_MODES else run_mirage(model, key, frame)
            if state["mode"] != key:
                continue
            state["result"] = {"mode": key, "data": out}
            state["lat"].append(ms)
            state["done_at"].append(time.time())
            state["count"] += 1
            state["error"] = None
            if state["last_cycle"]:
                state["busy"].append((ms / 1000, started - state["last_cycle"]))
            state["last_cycle"] = started
        except Exception as e:  # noqa: BLE001
            state["error"] = str(e)
            time.sleep(1)


def live_control():
    """Live mode runs while the dashboard runs in mode 'live'."""
    want = state["running"] and state["mode"] == "live"
    if want and not LIVE.active:
        LIVE.start()
    elif not want and LIVE.active:
        LIVE.stop()


# ---------------------------------------------------------------------------------------------- stream
def off_image(text="Camera off", sub="press Start"):
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(img, text, (max(10, 320 - 11 * len(text)), 230), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (max(10, 320 - 6 * len(sub)), 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


OFF_JPG = off_image()
NOCAM_JPG = off_image("No camera found", "plug one in, or pick the test clip")


def _part(jpg: bytes) -> bytes:
    return b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"


def mjpeg():
    """Forward the camera's own JPEG bytes (no decode / re-encode), each new frame once, at the camera's rate."""
    last = -1
    while True:
        jpg, fid = CAP.latest()
        if jpg is None:
            yield _part(OFF_JPG if not state["running"] else NOCAM_JPG)
            time.sleep(1)
            continue
        if fid == last:
            time.sleep(0.01)
            continue
        last = fid
        yield _part(jpg)


app = FastAPI()


@app.on_event("startup")
def startup():
    CAP.start()
    for loop in (camera_watch_loop, inference_loop, cpu_loop, sim_watch_loop):
        threading.Thread(target=loop, daemon=True).start()


@app.on_event("shutdown")
def shutdown():
    LIVE.shutdown()


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(os.path.dirname(__file__), "index.html")).read()


@app.get("/stream")
def stream():
    return StreamingResponse(mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/depth.jpg")
def depth_jpg():
    data = LIVE.depth_jpg if state["mode"] == "live" else state["depth_jpg"]
    if not data:
        raise HTTPException(404, "no depth image yet")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/metrics")
def metrics():
    lat, done = list(state["lat"]), list(state["done_at"])
    fps = (len(done) - 1) / (done[-1] - done[0]) if len(done) > 1 else 0
    busy = list(state["busy"])
    hist = list(state["cpu_hist"])
    limit = RATE_LIMITS[state["limit"]]
    mem = psutil.virtual_memory()
    freqs = [int(open(p).read()) // 1000 for p in sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq"))]
    src = CAP.source or {}
    cams = state["cams"]
    is_live = state["mode"] == "live"
    return {
        "running": state["running"], "mode": state["mode"], "modes": MODES, "is_depth": state["mode"] in DEPTH_MODES,
        "is_live": is_live,
        "limit": state["limit"], "limits": list(RATE_LIMITS), "target_fps": None if is_live else limit,
        "loaded": state["load_s"] is not None, "load_s": state["load_s"], "count": state["count"],
        "fps": round(fps, 2), "cam_fps": round(CAP.fps, 1),
        "lat_last": round(lat[-1]) if lat else None, "lat_avg": round(sum(lat) / len(lat)) if lat else None,
        "lat_hist": [round(x) for x in lat],
        "busy_pct": round(100 * sum(b[0] for b in busy) / sum(b[1] for b in busy), 1) if busy else None,
        "keeping_up": fps >= limit * 0.9 if limit and fps and state["running"] and not is_live else None,
        "cpu": state["cpu"], "cpu_total": round(sum(hist) / len(hist), 1) if hist else None,
        "load1": round(os.getloadavg()[0], 2), "freq_mhz": freqs, "temp_c": temperature(),
        "rss_mb": round(proc.memory_info().rss / 2**20), "mem_used_mb": round(mem.used / 2**20), "mem_total_mb": round(mem.total / 2**20),
        "result": None if is_live else state["result"], "error": state["error"] or CAP.error,
        "camera": {"choice": state["cam_choice"], "cams": cams, "source": src, "mode": CAP.mode,
                   "settings": camera.camera_settings(src.get("kind", "other")) if src else None,
                   "pi_available": any(c["kind"] == "pi" for c in cams) and src.get("kind") != "pi"},
        "live": LIVE.snapshot() if is_live else None,
        "detectors": {k: v["label"] for k, v in detectors.available().items()},
        "sim_active": state["sim_active"],
    }


@app.get("/api/live_models_active")
def live_models_active():
    return {"active": bool(LIVE.active), "mode": state["mode"], "running": state["running"]}


@app.post("/api/run/{action}")
def run(action: str):
    if action in ("start", "stop"):
        state["running"] = action == "start"
        state["result"] = None
        reset_stats()
        reopen_now()
        live_control()
    return {"running": state["running"]}


@app.post("/api/mode/{mode}")
def set_mode(mode: str):
    if mode in MODES:
        state["mode"] = mode
        state["result"] = None
        state["depth_jpg"] = None
        reset_stats()
        live_control()
    return {"mode": state["mode"]}


@app.post("/api/limit/{limit}")
def set_limit(limit: str):
    if limit in RATE_LIMITS:
        state["limit"] = limit
        state["cpu_hist"].clear()
        reset_stats()
    return {"limit": state["limit"]}


class CameraChoice(BaseModel):
    choice: str


@app.post("/api/camera/select")
def camera_select(req: CameraChoice):
    if req.choice not in ("auto", "test") and not any(c["id"] == req.choice for c in camera.discover()):
        raise HTTPException(404, "no such camera")
    state["cam_choice"] = req.choice
    cfg = camera.load_settings()
    cfg["choice"] = req.choice if req.choice != "test" else "auto"
    camera.save_settings(cfg)
    reopen_now()
    return {"choice": state["cam_choice"]}


class CameraSettings(BaseModel):
    rotate: int = 0
    flip: bool = False


@app.post("/api/camera/settings")
def camera_set(req: CameraSettings):
    if req.rotate not in (0, 90, 180, 270):
        raise HTTPException(422, "rotate must be 0, 90, 180 or 270")
    kind = (CAP.source or {}).get("kind")
    if not kind:
        raise HTTPException(409, "no camera open")
    cfg = camera.load_settings()
    cfg.setdefault("cameras", {})[kind] = {"rotate": req.rotate, "flip": req.flip}
    camera.save_settings(cfg)
    return cfg["cameras"][kind]


@app.post("/api/live/split/{split}")
def live_split(split: str):
    if split not in live_mod.SPLITS:
        raise HTTPException(404, "no such split")
    LIVE.split = split
    if LIVE.active:
        LIVE.start(split=split)
    return {"split": LIVE.split}


@app.post("/api/live/detector/{key}")
def live_detector(key: str):
    if key not in detectors.available():
        raise HTTPException(404, "no such detector")
    LIVE.detector_key = key
    if LIVE.active:
        LIVE.start(detector_key=key)
    return {"detector": key}
