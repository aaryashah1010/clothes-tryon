"""Conservative clothing interiors from MediaPipe Selfie Multiclass v1 logits."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np


MODEL_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
BACKENDS = ("tflite", "onnx-cpu", "cuda")


def normalized_rgb(camera):
    resized = cv2.resize(camera, (256, 256), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
    return (rgb[None] - 127.5) / 127.5


def clothing_mask(logits, shape):
    height, width = shape
    empty = np.zeros(shape, np.uint8)
    if not np.isfinite(logits).all():
        return empty
    # Labels: background, hair, body skin, face skin, clothes, others.
    scores = np.exp(logits - logits.max(axis=2, keepdims=True))
    confidence = scores[:, :, 4] / scores.sum(axis=2)
    candidate = cv2.inRange(confidence, .75, 1.)
    # Shrink inside the predicted edge; never fill holes where hands may be.
    candidate = cv2.erode(candidate, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
    if count <= 1:
        return empty
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.argmax())
    if areas[largest] < .005 * candidate.size:
        return empty
    interior = cv2.compare(labels, largest + 1, cv2.CMP_EQ)
    return cv2.resize(interior, (width, height), interpolation=cv2.INTER_NEAREST)


class ClothingSegmenter:
    def __init__(self, path, interpreter):
        model = path.read_bytes()
        if sha256(model).hexdigest() != MODEL_SHA256:
            raise ValueError("Expected MediaPipe Selfie Multiclass 256x256 float32 v1")
        self.net = interpreter(model_content=model, num_threads=2)
        self.net.allocate_tensors()
        self.input = self.net.get_input_details()[0]["index"]
        self.output = self.net.get_output_details()[0]["index"]

    def predict(self, tensor):
        self.net.set_tensor(self.input, tensor)
        self.net.invoke()
        return self.net.get_tensor(self.output)[0]

    def __call__(self, camera):
        return clothing_mask(self.predict(normalized_rgb(camera)), camera.shape[:2])


class OnnxSegmenter(ClothingSegmenter):
    def __init__(self, path, runtime, cuda):
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        if provider not in runtime.get_available_providers():
            raise RuntimeError(f"{provider} unavailable; refusing fallback")
        options = runtime.SessionOptions()
        options.intra_op_num_threads = 2
        if cuda:
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [(provider, {"use_tf32": "0"})] if cuda else [provider]
        self.net = runtime.InferenceSession(str(path), sess_options=options, providers=providers)
        self.net.disable_fallback()
        if self.net.get_providers()[0] != provider:
            raise RuntimeError(f"Failed to activate {provider}")
        if self.net.get_modelmeta().custom_metadata_map.get("tflite_sha256") != MODEL_SHA256:
            raise ValueError("Expected export of Selfie Multiclass v1")
        inp, = self.net.get_inputs()
        out, = self.net.get_outputs()
        if (inp.shape != [1, 256, 256, 3] or out.shape != [1, 256, 256, 6]
                or inp.type != "tensor(float)" or out.type != "tensor(float)"):
            raise ValueError("Unexpected FP32 segmentation layout")
        self.input, self.output = inp.name, out.name

    def predict(self, tensor):
        return self.net.run([self.output], {self.input: tensor})[0][0]


def load_segmenter(backend, path=None):
    if backend not in BACKENDS:
        raise ValueError("Unknown segmentation backend")
    folder = Path(__file__).parent / ".local"
    if backend == "tflite":
        return ClothingSegmenter(path or folder / "selfie.tflite", import_module("tensorflow").lite.Interpreter)
    return OnnxSegmenter(path or folder / "selfie.onnx", import_module("onnxruntime"), backend == "cuda")
