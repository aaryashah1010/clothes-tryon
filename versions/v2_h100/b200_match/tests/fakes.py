"""Explicit CPU stand-ins. These never import torch, FluxRT or contact Modal."""
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import sys
import time
import types
import numpy as np

class SharedDict:
    def __init__(self):
        self.buffer = mp.Array('c', 16384, lock=False)
        self.lock = mp.RLock()
        self.buffer.value = b'{}'
    def __getitem__(self, key):
        return self.get(key)
    def get(self, key, default=None):
        with self.lock:
            return json.loads(self.buffer.value).get(key, default)
    def __setitem__(self, key, value):
        with self.lock:
            data = json.loads(self.buffer.value)
            data[key] = value
            self.buffer.value = json.dumps(data).encode()

class SharedTensor:
    def __init__(self, shape, name=None, create=False):
        self.shape = shape
        self.shm = shared_memory.SharedMemory(name=name, create=create, size=int(np.prod(shape)) if create else 0)
        self.name = self.shm.name
        self.array = np.ndarray(shape, dtype=np.uint8, buffer=self.shm.buf)
        if create:
            self.array[:] = 0
    def to_numpy(self):
        return self.array
    def copy_from(self, values):
        self.array[:] = values
    def close_and_unlink(self):
        self.shm.close()
        try:
            self.shm.unlink()
        except FileNotFoundError:
            pass

class FakeLowerGpuInference:
    def __init__(self, config, input_name, batch_name, updated, elapsed):
        self.config, self.input_name, self.batch_name = config, input_name, batch_name
        self.running = mp.Value('b', True)
        self.last_processing_time = elapsed
        self.memory_reserved = mp.Value('q', 0)
        self.command_queue = mp.Queue()
        self.shared_state = SharedDict()
        self.process = None
        self.test_block = mp.Value('b', False)
        self.test_entered, self.test_release = mp.Event(), mp.Event()
    def start(self):
        self.process = mp.Process(target=self.process_main)
        self.process.start()
    def process_init(self):
        h, w = self.config['resolution']['height'], self.config['resolution']['width']
        self.input_shared_tensor = SharedTensor((h, w, 3), name=self.input_name)
        self.output_batch_shared_tensor = SharedTensor((2 ** self.config['interpolation_exp'], h, w, 3), name=self.batch_name)
        # _encode_vae_image stands in for FluxRT's real method, shape-keyed like it:
        # same shape in -> same (deterministic) array out, so GarmentLatentCache's
        # verify-then-reuse logic can be exercised end-to-end through engine.py.
        self.pipe = types.SimpleNamespace(test_cache={}, spatial_cache={},
            _encode_vae_image=lambda image, generator=None: image.copy())
        self.update_controller = types.SimpleNamespace(reset_cache=lambda: None)
        self.process_state = {'prompt': self.config['default_prompt']}
        self.previous_frame = None
    def update_prompt_embeds(self, prompt):
        self.shared_state['last_prompt'] = prompt
    def process_frame_with_pipeline(self, rgb):
        if self.test_block.value:
            self.test_entered.set()
            if not self.test_release.wait(6):
                raise TimeoutError('CPU test gate timed out')
        time.sleep(.005)
        return rgb.copy()
    def convert_np_to_torch(self, image):
        return image
    def interpolate_frames(self, current):
        count = 2 ** self.config['interpolation_exp']
        previous = current if self.previous_frame is None else self.previous_frame
        frames = [np.uint8(previous * (1 - (i+1)/count) + current * ((i+1)/count))[..., ::-1] for i in range(count)]
        self.previous_frame = current.copy()
        return np.array(frames)

def install_gpu_stubs():
    cuda = types.SimpleNamespace(get_device_name=lambda index: 'H100 CPU TEST DOUBLE',
                                 synchronize=lambda: None, memory_reserved=lambda: 0)
    torch_stub = types.SimpleNamespace(cuda=cuda,
        compile=lambda model, **kwargs: model,
        equal=lambda a, b: bool(np.array_equal(a, b)))
    sys.modules['torch'] = torch_stub
    for name in ('fluxrt', 'fluxrt.stream_processor', 'experiments', 'experiments.lower_gpu'):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    utils = types.ModuleType('fluxrt.utils')
    utils.SharedTensor = SharedTensor
    sys.modules['fluxrt.utils'] = utils
    # The upstream per-frame profiler the noop switch replaces; counts calls so
    # tests can prove the patch took effect without editing FluxRT files.
    pipeline = types.ModuleType('fluxrt.stream_processor.pipeline')
    pipeline.profile_calls = {'count': 0}
    def _fake_profile(message):
        pipeline.profile_calls['count'] += 1
    pipeline.profile = _fake_profile
    sys.modules['fluxrt.stream_processor.pipeline'] = pipeline
    runtime = types.ModuleType('experiments.lower_gpu.runtime')
    runtime.LowerGpuInference = FakeLowerGpuInference
    sys.modules['experiments.lower_gpu.runtime'] = runtime

class FakeClock:
    def __init__(self): self.now = 1000.
    def time(self): return self.now
    def sleep(self, seconds): self.now += max(seconds, .001)
    async def asleep(self, seconds): self.sleep(seconds)
