"""V2 B200-match stream adapter: newest input, atomic conditioning and output provenance.

Based on latency_stability/engine.py (unchanged behaviour by default), plus the
Step 4 lossless switches from switches.py, each off unless requested:
- noop_pipeline_profile / compile_mode are applied in the worker before loading.
- cache_garment_latents wraps pipe._encode_vae_image (verified bit-exact reuse).
- scheduler_mode "immediate_original" publishes only the real picture.
Uses the V2 LowerGpuInference model/offload implementation, not V1 or root
servers. Shared tensor pixels and their metadata always share a process lock.
Upstream interface: FluxRT revision 32206e8255b085b9075e05d389781bcbc728d513.
"""
import json
import multiprocessing as mp
import time
from queue import Empty
import cv2
import numpy as np
import torch
from PIL import Image
from fluxrt.utils import SharedTensor
from experiments.lower_gpu.runtime import LowerGpuInference
from switches import GarmentLatentCache, apply_switches

META = ("source_ts", "previous_source_ts", "input_seq", "previous_input_seq",
        "epoch", "conditioning_revision", "generated_seq", "output_seq",
        "pipeline_ms", "interpolation_ms", "input_arrival", "generated_at",
        "interpolation_index", "interpolation_count", "stability_ms",
        "stability_applied", "source_oldest_ts", "previous_source_oldest_ts",
        "published_at")  # scheduler publish time (perf_counter), for the stage breakdown

SCHEDULER_MODES = ("paced", "immediate_original")

def read_meta(values):
    return dict(zip(META, values[:]))

def write_meta(values, data):
    values[:] = [float(data.get(k, 0)) for k in META]

class State:
    def __init__(self):
        self.input_lock = mp.RLock()
        self.batch_lock = mp.RLock()
        self.output_lock = mp.RLock()
        self.epoch = mp.Value("q", 0)
        self.requested_revision = mp.Value("q", 0)
        self.input_seq = mp.Value("q", 0)
        self.input_ts = mp.Value("d", 0)
        self.input_arrival = mp.Value("d", 0)
        self.input_valid = mp.Value("b", False)
        self.batch_id = mp.Value("q", 0)
        self.batch_meta = mp.Array("d", len(META), lock=False)
        self.output_meta = mp.Array("d", len(META), lock=False)
        self.output_valid = mp.Value("b", False)
        self.generated = mp.Value("q", 0)
        self.published = mp.Value("q", 0)
        self.superseded_batches = mp.Value("q", 0)
        # Index into SCHEDULER_MODES; changeable per session on one running server.
        self.scheduler_mode = mp.Value("b", 0)
        # Flicker filter strength (0 = off, up to 0.15); changeable per session.
        self.temporal_strength = mp.Value("d", 0.0)
        self.stop = mp.Event()

class Inference(LowerGpuInference):
    def __init__(self, *args, state, profile, **kwargs):
        super().__init__(*args, **kwargs)
        self.provenance = state
        self.profile = profile
        self.latent_cache = None  # installed in the worker when the switch is on

    def reset_history(self):
        self.previous_frame = None
        self.update_controller.reset_cache()
        for name in ("test_cache", "spatial_cache"):
            cache = getattr(self.pipe, name, None)
            if hasattr(cache, "clear"):
                cache.clear()
        if self.stabilizer:
            self.stabilizer.reset()

    def conditioning(self, epoch):
        latest = None
        for _ in range(256):
            try:
                kind, payload = self.command_queue.get_nowait()
            except Empty:
                break
            if kind == "conditioning" and payload[0] == epoch:
                latest = payload
        if latest is None:
            return
        _, revision, image, prompt = latest
        # Both changes happen between generations, as one operation.
        if prompt != self.process_state["prompt"]:
            self.update_prompt_embeds(prompt)
            self.process_state["prompt"] = prompt
        r = self.config["reference_image_resolution"]
        image = cv2.resize(image, (r["width"], r["height"]))
        self.reference_image = Image.fromarray(image)
        if self.latent_cache:
            self.latent_cache.invalidate()
        self.reset_history()
        self.loaded_revision = revision
        self.previous_meta = None

    def process_main(self):
        s = self.provenance
        try:
            actual = torch.cuda.get_device_name(0)
            if "H100" not in actual:
                raise RuntimeError(f"V2 B200-match path requires H100, received {actual}")
            # Step 4 switches that must exist before the model loads/compiles.
            switch_config = self.config.get("v2_switches", {})
            switch_record = apply_switches(switch_config)
            self.shared_state["switches"] = switch_record
            self.process_init()
            self.shared_state["gpu_name"] = actual
            if switch_record["cache_garment_latents"]:
                r = self.config["reference_image_resolution"]
                self.latent_cache = GarmentLatentCache(
                    self.pipe, (r["height"], r["width"]), self.shared_state)
            self.shared_state["model_ready"] = True
            from stability import GarmentStabilizer
            # Created lazily on the first nonzero strength, so sessions that never
            # ask for it pay nothing. The profile value is the starting strength.
            self.stabilizer = None
            self.GarmentStabilizer = GarmentStabilizer
            self.loaded_revision = 0
            self.previous_meta = None
            epoch, last_input = -1, -1
            while self.running.value and not s.stop.is_set():
                current_epoch = s.epoch.value
                if epoch != current_epoch:
                    epoch, last_input = current_epoch, -1
                    self.loaded_revision = 0
                    self.previous_meta = None
                    if self.latent_cache:
                        self.latent_cache.invalidate()
                    self.reset_history()
                self.conditioning(epoch)
                with s.input_lock:
                    seq = s.input_seq.value
                    revision = s.requested_revision.value
                    if (not s.input_valid.value or seq == last_input or not revision
                            or revision != self.loaded_revision or epoch != s.epoch.value):
                        sample = None
                    else:
                        sample = self.input_shared_tensor.to_numpy().copy()
                        meta = {"source_ts": s.input_ts.value, "input_seq": seq,
                                "input_arrival": s.input_arrival.value, "epoch": epoch,
                                "conditioning_revision": revision}
                if sample is None:
                    s.stop.wait(.003)
                    continue
                last_input = seq
                rgb = cv2.cvtColor(sample, cv2.COLOR_BGR2RGB)
                torch.cuda.synchronize()
                started = time.perf_counter()
                image = self.process_frame_with_pipeline(rgb)
                torch.cuda.synchronize()
                meta["pipeline_ms"] = (time.perf_counter() - started) * 1000
                stable_start = time.perf_counter()
                strength = float(s.temporal_strength.value)
                if strength > 0:
                    if self.stabilizer is None:
                        self.stabilizer = self.GarmentStabilizer(strength, self.config["v2_pose_model"])
                    self.stabilizer.strength = min(.15, max(0., strength))
                    image = self.stabilizer.apply(rgb, image)
                elif self.stabilizer is not None:
                    self.stabilizer.applied = False
                meta["stability_ms"] = (time.perf_counter() - stable_start) * 1000
                meta["stability_applied"] = bool(strength > 0 and self.stabilizer and self.stabilizer.applied)
                started = time.perf_counter()
                frames = self.interpolate_frames(self.convert_np_to_torch(image))
                meta["interpolation_ms"] = (time.perf_counter() - started) * 1000
                meta["generated_at"] = time.perf_counter()
                # An old session or superseded garment may finish, but never publish it.
                with s.input_lock:
                    if epoch != s.epoch.value or revision != s.requested_revision.value:
                        continue
                    with s.generated.get_lock():
                        s.generated.value += 1
                        meta["generated_seq"] = s.generated.value
                    prev = self.previous_meta or meta
                    meta["source_oldest_ts"] = prev["source_ts"] if meta["stability_applied"] else meta["source_ts"]
                    meta["previous_source_ts"] = prev["source_ts"]
                    meta["previous_source_oldest_ts"] = prev.get("source_oldest_ts", prev["source_ts"])
                    meta["previous_input_seq"] = prev["input_seq"]
                    meta["interpolation_count"] = len(frames)
                    with s.batch_lock:
                        self.output_batch_shared_tensor.copy_from(frames)
                        write_meta(s.batch_meta, meta)
                        s.batch_id.value += 1
                    self.previous_meta = meta.copy()
                self.last_processing_time.value = (meta["pipeline_ms"] + meta["interpolation_ms"] + meta["stability_ms"]) / 1000
                self.memory_reserved.value = torch.cuda.memory_reserved() // (1024 * 1024)
        except BaseException as exc:
            self.shared_state["fatal_error"] = f"{type(exc).__name__}: {exc}"
            print("V2 inference failed:", self.shared_state["fatal_error"], flush=True)
            raise
        finally:
            self.shared_state["model_ready"] = False
            s.stop.set()
            if getattr(self, "stabilizer", None):
                self.stabilizer.close()


def schedule(config, batch_name, output_name, s):
    h, w = config["resolution"]["height"], config["resolution"]["width"]
    count = 2 ** config["interpolation_exp"]
    batch = SharedTensor((count, h, w, 3), name=batch_name)
    output = SharedTensor((h, w, 3), name=output_name)
    last_batch, last_published_at = -1, None
    try:
        while not s.stop.is_set():
            with s.batch_lock:
                batch_id = s.batch_id.value
                if batch_id == last_batch or not batch_id:
                    frames = None
                else:
                    frames = batch.to_numpy().copy()
                    meta = read_meta(s.batch_meta)
            if frames is None:
                s.stop.wait(.002)
                continue
            if last_batch >= 0 and batch_id > last_batch + 1:
                s.superseded_batches.value += batch_id - last_batch - 1
            last_batch = batch_id
            now = time.perf_counter()
            cadence = (now - last_published_at) if last_published_at else (
                meta["pipeline_ms"] + meta["interpolation_ms"] + meta["stability_ms"]) / 1000
            last_published_at = now
            interval = min(max(cadence / count, .001), .2)
            # Read per batch: the page may switch pacing during the session.
            mode = SCHEDULER_MODES[s.scheduler_mode.value]
            sequence = list(enumerate(frames))
            if mode == "immediate_original":
                # Publish only the real picture, as soon as it exists. The
                # in-between frames are dropped: lower delay, fewer shown frames.
                sequence = sequence[-1:]
            for index, frame in sequence:
                # Stop replaying an obsolete interpolation batch as soon as a new one exists.
                if s.stop.is_set() or s.batch_id.value != batch_id:
                    break
                with s.input_lock:
                    if (meta["epoch"] != s.epoch.value or
                            meta["conditioning_revision"] != s.requested_revision.value):
                        break
                    with s.output_lock:
                        output.copy_from(frame)
                        item = {**meta, "interpolation_index": index,
                                "output_seq": s.published.value + 1,
                                "published_at": time.perf_counter()}
                        write_meta(s.output_meta, item)
                        s.published.value += 1
                        s.output_valid.value = True
                if index + 1 < count and len(sequence) > 1 and s.stop.wait(interval):
                    break
    finally:
        # Parent owns unlinking; subprocess handles only release their mappings.
        for tensor in (batch, output):
            shm = getattr(tensor, "shm", None)
            if shm:
                shm.close()

class StreamProcessor:
    def __init__(self, config_path):
        mp.set_start_method("spawn", force=True)
        with open(config_path, encoding="utf-8") as fp:
            self.config = json.load(fp)
        if self.config.get("enable_flow_upscaler", False):
            raise ValueError("Upscaling is outside this fixed-resolution H100 experiment")
        self.profile = self.config["v2_profile"]
        self.resolution = self.config["resolution"]
        h, w = self.resolution["height"], self.resolution["width"]
        self.state = State()
        self.input_shared_tensor = SharedTensor((h, w, 3), create=True)
        self.output_shared_tensor = SharedTensor((h, w, 3), create=True)
        self.output_batch_shared_tensor = SharedTensor((2 ** self.config["interpolation_exp"], h, w, 3), create=True)
        self.last_processing_time = mp.Value("f", 0)
        self.model_inference_subprocess = Inference(self.config,
            self.input_shared_tensor.name, self.output_batch_shared_tensor.name,
            mp.Value("b", False), self.last_processing_time,
            state=self.state, profile=self.profile)
        self.scheduler = None
        self._pending_prompt = self.config["default_prompt"]
        initial = self.config.get("v2_switches", {}).get("scheduler_mode", "paced")
        self.state.scheduler_mode.value = SCHEDULER_MODES.index(initial)
        self.state.temporal_strength.value = float(self.profile.get("temporal_strength", 0) or 0)

    def set_temporal_strength(self, value):
        """Per-session flicker-filter strength (0 = off .. 0.15); no model reload."""
        value = float(value)
        if not 0 <= value <= .15:
            raise ValueError("temporal_strength must be between 0 and 0.15")
        self.state.temporal_strength.value = value
        return value

    def get_temporal_strength(self):
        return float(self.state.temporal_strength.value)

    def set_scheduler_mode(self, mode):
        """Per-session pacing change on the running server; no model reload."""
        if mode not in SCHEDULER_MODES:
            raise ValueError(f"scheduler_mode must be one of {SCHEDULER_MODES}")
        self.state.scheduler_mode.value = SCHEDULER_MODES.index(mode)
        return mode

    def get_scheduler_mode(self):
        return SCHEDULER_MODES[self.state.scheduler_mode.value]

    @property
    def session_epoch(self):
        return self.state.epoch.value

    def begin_session(self):
        s = self.state
        with s.input_lock:
            s.epoch.value += 1
            s.requested_revision.value = 0
            s.input_valid.value = False
            self.input_shared_tensor.copy_from(np.zeros((self.resolution["height"], self.resolution["width"], 3), np.uint8))
            with s.output_lock:
                s.output_valid.value = False
                write_meta(s.output_meta, {})
        return s.epoch.value

    def offer_frame(self, frame, ts, epoch):
        s = self.state
        with s.input_lock:
            if epoch != s.epoch.value or s.stop.is_set():
                return False
            self.input_shared_tensor.copy_from(frame)
            s.input_seq.value += 1
            s.input_ts.value = ts
            s.input_arrival.value = time.perf_counter()
            s.input_valid.value = True
        return True

    def set_conditioning(self, image, prompt):
        s = self.state
        with s.input_lock:
            s.requested_revision.value += 1
            revision, epoch = s.requested_revision.value, s.epoch.value
            with s.output_lock:
                s.output_valid.value = False
            self.model_inference_subprocess.command_queue.put(("conditioning", (epoch, revision, image, prompt)))
        return revision

    def read_result(self):
        with self.state.output_lock:
            if not self.state.output_valid.value:
                return None
            return self.output_shared_tensor.to_numpy().copy(), read_meta(self.state.output_meta)

    def start(self):
        self.model_inference_subprocess.start()
        self.scheduler = mp.Process(target=schedule, args=(self.config,
            self.output_batch_shared_tensor.name, self.output_shared_tensor.name, self.state))
        self.scheduler.start()

    def stop(self):
        self.state.stop.set()
        self.model_inference_subprocess.running.value = False
        for process in (self.model_inference_subprocess.process, self.scheduler):
            if process:
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
        for tensor in (self.input_shared_tensor, self.output_shared_tensor, self.output_batch_shared_tensor):
            tensor.close_and_unlink()

    def counters(self):
        m = self.model_inference_subprocess
        error = m.shared_state.get("fatal_error")
        if not error and m.process and m.process.exitcode is not None and not self.state.stop.is_set():
            error = f"H100 worker exited ({m.process.exitcode})"
        return {"generated_total": self.state.generated.value,
                "scheduler_published_total": self.state.published.value,
                "superseded_batches": self.state.superseded_batches.value,
                "scheduler_mode": self.get_scheduler_mode(),
                "temporal_strength": self.get_temporal_strength(),
                "engine_error": error,
                "engine_ready": bool(m.shared_state.get("model_ready", False))}

    def get_input_tensor(self): return self.input_shared_tensor
    def get_output_tensor(self): return self.output_shared_tensor
    def get_resolution(self): return self.resolution
    def get_out_resolution(self): return self.resolution
    def is_ready(self): return bool(self.state.output_valid.value)
    def get_last_processing_time(self): return self.last_processing_time.value
    def get_reserved_memory(self): return self.model_inference_subprocess.memory_reserved.value
    def set_prompt(self, prompt): self._pending_prompt = prompt
    def enable_quantization(self): raise ValueError("INT8 is outside this experiment")
