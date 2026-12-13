import json
import os
import time

import cv2
import ncnn
import numpy as np
import onnxruntime as ort
import psutil

from common import MODELS, RESULTS, grab_frame, summarize, temperature

FD = os.path.join(MODELS, "fastdepth")
SIZES = [(160, 128), (256, 256), (320, 256)]
RUNS = int(os.environ.get("RUNS", 40))
proc = psutil.Process()


def measure(fn):
    for _ in range(5):
        out = fn()
    lat = []
    c0, t0 = proc.cpu_times(), time.perf_counter()
    for _ in range(RUNS):
        t = time.perf_counter()
        out = fn()
        lat.append((time.perf_counter() - t) * 1000)
    c1, t1 = proc.cpu_times(), time.perf_counter()
    cores = (c1.user - c0.user + c1.system - c0.system) / (t1 - t0)
    return out, {**summarize(lat), "cpu_pct": round(cores / psutil.cpu_count() * 100, 1), "temp_c": temperature()}


def onnx_runner(x, w, h):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(f"{FD}/fast_depth_{h}x{w}.onnx", opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    inp = x.transpose(2, 0, 1)[None]
    return lambda: sess.run(None, {name: inp})[0].squeeze()


def ncnn_runner(x, gpu):
    net = ncnn.Net()
    net.opt.use_vulkan_compute = gpu
    if gpu:
        net.set_vulkan_device(0)
    net.opt.num_threads = 1 if gpu else 4
    net.load_param(f"{FD}/fastdepth.ncnn.param")
    net.load_model(f"{FD}/fastdepth.ncnn.bin")
    chw = np.ascontiguousarray(x.transpose(2, 0, 1))
    mat = ncnn.Mat(chw)

    def run():
        ex = net.create_extractor()
        ex.input("in0", mat)
        return np.array(ex.extract("out0")[1]).squeeze().copy()
    run.keep = (net, chw, mat)
    return run


rgb = cv2.cvtColor(grab_frame(), cv2.COLOR_BGR2RGB)
results = {}
for w, h in SIZES:
    x = cv2.resize(rgb, (w, h)).astype(np.float32) / 255.0
    ref, results[f"{w}x{h} onnxruntime cpu"] = measure(onnx_runner(x, w, h))
    for name, gpu in (("ncnn cpu", False), ("ncnn gpu", True)):
        out, r = measure(ncnn_runner(x, gpu))
        r["mean_diff_vs_onnx_m"] = round(float(np.abs(out - ref).mean()), 4)
        results[f"{w}x{h} {name}"] = r
    for k in [k for k in results if k.startswith(f"{w}x{h}")]:
        print(k, results[k], flush=True)

os.makedirs(RESULTS, exist_ok=True)
json.dump(results, open(os.path.join(RESULTS, "depth_gpu_vs_cpu.json"), "w"), indent=1)
