"""Benchmark the "All models (live)" splits through the running dashboard (port 8000) -> results/live_splits.json.

For each split: switch the dashboard to it, warm up 20 s, then measure for DURATION s (default 120): fps of boxes,
depth and captions from the result counters, mean latencies, CPU per core and SoC temperature (sampled every 2 s).
Uses whatever camera the dashboard has open (drone camera, C270, or the test clip).

Usage (on the UNO Q, dashboard running):  venv/bin/python src/bench_live.py [A B C]
"""
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("DASH", "http://127.0.0.1:8000")
DURATION = float(os.environ.get("DURATION", 120))
WARMUP = float(os.environ.get("WARMUP", 20))
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def call(path, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def bench_split(split):
    call(f"/api/live/split/{split}", "POST")
    time.sleep(WARMUP)
    m0 = call("/api/metrics")
    c0 = {k: v["count"] for k, v in m0["live"]["stats"].items()}
    t0 = time.time()
    cpu, temps, lat = [], [], {"detector": [], "depth": [], "mirage": []}
    while time.time() - t0 < DURATION:
        time.sleep(2)
        m = call("/api/metrics")
        cpu.append(m["cpu"])
        if m["temp_c"]:
            temps.append(m["temp_c"])
        for k, v in m["live"]["stats"].items():
            if v["lat_ms"]:
                lat[k].append(v["lat_ms"])
    m1 = call("/api/metrics")
    dt = time.time() - t0
    L = m1["live"]
    fps = {k: round((L["stats"][k]["count"] - c0[k]) / dt, 2) for k in c0}
    per_core = [round(sum(c[i] for c in cpu) / len(cpu), 1) for i in range(len(cpu[0]))]
    return {"split": split, "label": L["splits"][split], "seconds": round(dt, 1),
            "camera": m1["camera"]["source"], "camera_mode": m1["camera"]["mode"], "camera_fps": m1["cam_fps"],
            "models": L["labels"],
            "fps": {"boxes": fps["detector"], "depth": fps["depth"], "captions": fps["mirage"]},
            "latency_ms": {k: round(sum(v) / len(v)) if v else None for k, v in lat.items()},
            "decode_ms": L["decode_ms"], "cpu_per_core": per_core, "cpu_total": round(sum(per_core) / len(per_core), 1),
            "temp_c": {"mean": round(sum(temps) / len(temps), 1) if temps else None, "max": max(temps) if temps else None},
            "rss_mb": m1["rss_mb"], "errors": L["errors"]}


def main():
    splits = sys.argv[1:] or ["A", "B", "C"]
    m = call("/api/metrics")
    if not m["running"] or m["mode"] != "live":
        call("/api/mode/live", "POST")
        call("/api/run/start", "POST")
        time.sleep(5)
    out = []
    for s in splits:
        print(f"split {s}: {DURATION:.0f} s ...", flush=True)
        r = bench_split(s)
        print(json.dumps(r), flush=True)
        out.append(r)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "live_splits.json")
    with open(path, "w") as f:
        json.dump({"measured_at": time.strftime("%Y-%m-%d %H:%M"), "duration_s": DURATION, "splits": out}, f, indent=1)
    print("written", path)


if __name__ == "__main__":
    main()
