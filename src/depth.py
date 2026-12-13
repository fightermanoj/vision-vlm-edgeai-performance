import os

import cv2
import numpy as np

from common import MODELS

FD = os.path.join(MODELS, "fastdepth")
EXTRA = os.path.join(MODELS, "extra")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEPTH_MODELS = {
    "fd_int8": {"label": "FastDepth int8", "runtime": "tflite", "file": f"{FD}/fastdepth_256_int8.tflite", "size": (256, 256), "metric": True},
    "fd_320": {"label": "FastDepth 320x256", "runtime": "onnx", "file": f"{FD}/fast_depth_256x320.onnx", "size": (320, 256), "metric": True},
    "fd_160": {"label": "FastDepth 160x128", "runtime": "onnx", "file": f"{FD}/fast_depth_128x160.onnx", "size": (160, 128), "metric": True},
    "fd_gpu": {"label": "FastDepth on GPU", "runtime": "ncnn-gpu", "file": f"{FD}/fastdepth.ncnn", "size": (160, 128), "metric": True},
    "midas": {"label": "MiDaS small", "runtime": "onnx", "file": f"{EXTRA}/midas_v21_small.onnx", "size": (256, 256), "metric": False, "imagenet": True},
    "da2": {"label": "Depth Anything V2", "runtime": "onnx", "file": f"{EXTRA}/depth_anything_v2_small_int8.onnx", "size": (252, 182), "metric": False, "imagenet": True},
}


def available():
    return {k: m for k, m in DEPTH_MODELS.items() if os.path.exists(m["file"]) or os.path.exists(m["file"] + ".bin")}


def _tflite(path, threads):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=path, num_threads=threads)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]

    def run(x):
        it.set_tensor(inp["index"], x[None])
        it.invoke()
        return it.get_tensor(out["index"])
    return run


def _onnx(path, threads):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return lambda x: sess.run(None, {name: x.transpose(2, 0, 1)[None]})[0]


def _ncnn(path, threads, gpu):
    import ncnn
    net = ncnn.Net()
    net.opt.use_vulkan_compute = gpu
    if gpu:
        net.set_vulkan_device(0)
    net.opt.num_threads = threads
    net.load_param(path + ".param")
    net.load_model(path + ".bin")

    def run(x):
        chw = np.ascontiguousarray(x.transpose(2, 0, 1))
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(chw))
        _, out = ex.extract("out0")
        return np.array(out).copy()
    return run


def load(key, threads=4):
    m = DEPTH_MODELS[key]
    if m["runtime"] == "tflite":
        run = _tflite(m["file"], threads)
    elif m["runtime"] == "onnx":
        run = _onnx(m["file"], threads)
    else:
        run = _ncnn(m["file"], threads, gpu=m["runtime"] == "ncnn-gpu")

    def infer(rgb):
        x = cv2.resize(rgb, m["size"]).astype(np.float32) / 255.0
        if m.get("imagenet"):
            x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return np.squeeze(run(np.ascontiguousarray(x, dtype=np.float32)))
    return infer


def load_ncnn_cpu(threads=1):
    """FastDepth 160x128 with ncnn on the CPU (the fd_gpu model and preprocessing, Vulkan off)."""
    m = DEPTH_MODELS["fd_gpu"]
    run = _ncnn(m["file"], threads, gpu=False)

    def infer(rgb):
        x = cv2.resize(rgb, m["size"]).astype(np.float32) / 255.0
        return np.squeeze(run(np.ascontiguousarray(x, dtype=np.float32)))
    return infer


def colorize(depth, metric, size=(640, 480)):
    lo, hi = np.percentile(depth, 2), np.percentile(depth, 98)
    near = np.clip((depth - lo) / (hi - lo + 1e-6), 0, 1)
    if metric:
        near = 1 - near
    return cv2.applyColorMap((cv2.resize(near, size) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
