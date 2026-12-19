"""Isolated, cooperatively idle FluxRT worker for the timed-queue experiment.

Uses the inference methods from the audited FluxRT revision below, with our own
bounded IPC and generation loop. No upstream continuous loop/output scheduler is
started. A clear acknowledgement is issued only at an inference boundary after
reference/cache/interpolation reset. Importing this module does not import torch.
"""

import multiprocessing as mp
import os
from queue import Empty, Full
import time

FLUXRT_REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
DEFAULT_PROMPT = "The person is wearing the clothing item from the reference image. Keep the face, pose and background unchanged."


def put_latest(queue, item) -> int:
    try:
        queue.put_nowait(item)
        return 1
    except Full:
        try:
            queue.get_nowait()
        except Empty:
            return 0  # multiprocessing's feeder may still own the old item
        try:
            queue.put_nowait(item)
            return 2
        except Full:
            return 0


def drain(queue):
    while True:
        try:
            queue.get_nowait()
        except Empty:
            return


def run_worker(config: dict, commands, inputs, outputs, status, runtime_dir: str):
    import base64
    import pathlib
    import sys
    import tempfile

    pathlib.Path(runtime_dir).mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = runtime_dir
    tempfile.tempdir = runtime_dir
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = config.pop("_compile_cache")
    os.chdir(os.environ.get("FLUXRT_DIR", "/opt/FluxRT"))
    sys.path.insert(0, os.getcwd())
    import cv2
    import numpy as np
    import torch
    import torch._dynamo as dynamo
    from PIL import Image
    from fluxrt.stream_processor.model_inference_subprocess import ModelInferenceSubprocess
    from fluxrt.utils import crop_maximal_rectangle

    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(dynamo.config, name):
            setattr(dynamo.config, name, 64)

    class Inference(ModelInferenceSubprocess):
        def __init__(self):
            # The upstream constructor creates a Manager, shared tensors and
            # child processes. Our outer worker already owns process/IPC state.
            self.config = config
            self.resolution = config["resolution"]
            self.height, self.width = self.resolution["height"], self.resolution["width"]
            self.interpolation_exp = config["interpolation_exp"]
            self.init_process_state()
            self.load_models()
            self.update_prompt_embeds(DEFAULT_PROMPT)
            self.previous_frame = None
            self.reference_image = self.blank_reference()

        def blank_reference(self):
            r = config["reference_image_resolution"]
            return Image.new("RGB", (r["width"], r["height"]), "white")

        def clear_session(self):
            self.previous_frame = None
            self.reference_image = self.blank_reference()
            self.process_state["prompt"] = DEFAULT_PROMPT
            self.update_prompt_embeds(DEFAULT_PROMPT)
            self.update_controller.cached_frame.zero_()
            self.update_controller.reset_cache()
            self.pipe.test_cache.clear()
            self.pipe.spatial_cache.clear()
            torch.cuda.synchronize()

        def garment(self, encoded: str):
            raw = base64.b64decode(encoded.split(",", 1)[-1], validate=True)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError("Unreadable garment image.")
            if image.ndim == 3 and image.shape[2] == 4:
                alpha = image[:, :, 3:4].astype(np.float32) / 255
                image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            r = config["reference_image_resolution"]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.reference_image = Image.fromarray(cv2.resize(rgb, (r["width"], r["height"])))
            self.previous_frame = None
            self.update_controller.reset_cache()

        def generate(self, bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            with torch.inference_mode():
                image = self.process_frame_with_pipeline(rgb)
                tensor = self.convert_np_to_torch(image)
                return self.interpolate_frames(tensor)

    try:
        model = Inference()
        # Compile both full-cache and cached passes at the actual image/reference
        # shapes. This is a readiness warm-up, not a garment-quality benchmark.
        h, w = model.height, model.width
        sample = np.full((h, w, 3), 160, np.uint8)
        cv2.rectangle(sample, (w // 4, h // 3), (3 * w // 4, h - 1), (75, 40, 180), -1)
        cv2.circle(sample, (w // 2, h // 5), max(8, w // 8), (170, 185, 210), -1)
        for _ in range(2):
            warm = model.generate(sample)
        if not np.isfinite(warm).all() or float(warm.mean()) < 1:
            raise RuntimeError("Engine warm-up produced no usable output.")
        del warm, sample
        model.clear_session()
        status.put({"type": "ready"})
        epoch, garment_ready, previous_ts = "", False, 0.0
        generated, generation_started = 0, 0.0
        running = True
        while running:
            pending = []
            try:
                pending.append(commands.get(timeout=0.1 if not epoch or not garment_ready else 0.001))
                while len(pending) < 16:
                    pending.append(commands.get_nowait())
            except Empty:
                pass
            for command in pending:
                kind = command["type"]
                if kind == "stop":
                    running = False
                    break
                if kind == "clear":
                    epoch, garment_ready, previous_ts = "", False, 0.0
                    drain(inputs)
                    drain(outputs)
                    model.clear_session()
                    status.put({"type": "cleared", "clear_epoch": command["clear_epoch"]})
                elif kind == "begin":
                    epoch, garment_ready, previous_ts = command["epoch"], False, 0.0
                    generated, generation_started = 0, 0.0
                    drain(inputs)
                    drain(outputs)
                elif command.get("epoch") == epoch and epoch:
                    try:
                        if kind == "prompt":
                            prompt = command["text"][:600] or DEFAULT_PROMPT
                            if prompt != model.process_state["prompt"]:
                                model.process_state["prompt"] = prompt
                                model.update_prompt_embeds(prompt)
                        elif kind == "garment":
                            model.garment(command["image"])
                            garment_ready = True
                            status.put({"type": "garment_ok", "epoch": epoch})
                    except (ValueError, KeyError):
                        status.put({"type": "input_error", "epoch": epoch})
            if not running or not epoch or not garment_ready:
                continue  # weights stay warm, but an unused slot does no inference
            try:
                frame = inputs.get(timeout=0.05)
            except Empty:
                continue
            if frame["epoch"] != epoch:
                continue
            image = cv2.imdecode(np.frombuffer(frame["jpeg"], np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = crop_maximal_rectangle(image, h, w)
            if image.shape[:2] != (h, w):
                image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            start = time.perf_counter()
            if not generation_started:
                generation_started = start
            frames = model.generate(image)
            elapsed = time.perf_counter() - start
            generated += 1
            put_latest(outputs, {"epoch": epoch, "ts": frame["ts"], "previous_ts": previous_ts or frame["ts"],
                                 "frames": frames, "generation_ms": elapsed * 1000,
                                 "generated": generated, "generation_seconds": time.perf_counter() - generation_started})
            previous_ts = frame["ts"]
    except BaseException as exc:
        # Exceptions may contain paths/input; publish only the class to browsers.
        status.put({"type": "failed", "error_class": type(exc).__name__})
        raise


class QueuedEngine:
    def __init__(self, index: int, config: dict, runtime_root: str):
        context = mp.get_context("spawn")
        self.commands = context.Queue(maxsize=16)
        self.inputs = context.Queue(maxsize=1)
        self.outputs = context.Queue(maxsize=2)
        self.status = context.Queue(maxsize=16)
        self.process = context.Process(target=run_worker,
                                       args=(config, self.commands, self.inputs, self.outputs, self.status,
                                             os.path.join(runtime_root, f"slot-{index}")))
        self.started = False
        self.dropped = 0

    def start(self):
        self.process.start()
        self.started = True

    def command(self, command: dict):
        self.commands.put_nowait(command)

    def offer(self, epoch: str, timestamp: float, jpeg: bytes):
        if put_latest(self.inputs, {"epoch": epoch, "ts": timestamp, "jpeg": jpeg}) != 1:
            self.dropped += 1

    def newest_output(self):
        newest = None
        while True:
            try:
                newest = self.outputs.get_nowait()
            except Empty:
                return newest

    def statuses(self):
        messages = []
        while True:
            try:
                messages.append(self.status.get_nowait())
            except Empty:
                return messages

    def stop(self):
        if self.started:
            try:
                self.command({"type": "stop"})
            except Full:
                pass
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
        for queue in (self.commands, self.inputs, self.outputs, self.status):
            queue.cancel_join_thread()
            queue.close()
