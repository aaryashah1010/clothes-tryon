"""One-time offline FP32 export. Never modify the original TFLite model."""
from hashlib import sha256
from pathlib import Path

import onnx
import tf2onnx

from clothing import MODEL_SHA256


if __name__ == "__main__":
    source = Path(__file__).parent / ".local/selfie.tflite"
    if sha256(source.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("Unknown source model")
    model, _ = tf2onnx.convert.from_tflite(str(source), opset=17)
    onnx.helper.set_model_props(model, {"tflite_sha256": MODEL_SHA256})
    onnx.checker.check_model(model, full_check=True)
    data = model.SerializeToString()
    with source.with_suffix(".onnx").open("xb") as output:
        output.write(data)
    print("ONNX SHA-256:", sha256(data).hexdigest())
