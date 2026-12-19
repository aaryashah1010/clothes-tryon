"""Local V5 worker + paced scheduler, using saved FLUX stills and CPU doubles."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

import cv2
import numpy as np

from stage import ROOT, stage


V2 = ROOT.parent / "v2_h100/b200_match"


def stills():
    fixtures = Path(json.loads((V2 / "BUILD.json").read_text())["bundle"]) / "bench_fixtures"
    results = V2 / ".runtime/runpod/57292ad3e126/results-h100/paired_outputs/gpu_resident"
    records = sorted(results.glob("*.json"))
    if len(records) != 4:
        raise ValueError("Expected four local H100 benchmark pairs")
    for path in records:
        meta = json.loads(path.read_text())
        for key, folder in (("person", "people"), ("garment", "garments")):
            source = fixtures / folder / meta[key]
            if sha256(source.read_bytes()).hexdigest() != meta[key + "_sha256"]:
                raise ValueError("Fixture hash mismatch")
        rgb = cv2.cvtColor(cv2.imread(str(path.with_suffix(".png"))), cv2.COLOR_BGR2RGB)
        if rgb.shape != (432, 768, 3) or sha256(rgb.tobytes()).hexdigest()[:16] != meta["output_sha256"]:
            raise ValueError("H100 result mismatch")
        yield rgb


def run():
    worker = stage()
    sys.path[:0] = [str(worker), str(V2 / "tests"), str(V2)]
    import_module("fakes").install_gpu_stubs()
    engine = import_module("engine")
    assert Path(engine.__file__).parent == worker
    profile = json.loads((worker / "profiles/baseline.json").read_text())
    config = dict(resolution=dict(height=432, width=768), default_prompt="test",
                  reference_image_resolution=dict(height=512, width=512),
                  interpolation_exp=profile["interpolation_exponent"],
                  v2_pose_model="mock", v2_profile=profile)
    path = worker / "cpu-test.json"
    path.write_text(json.dumps(config))
    sp = engine.StreamProcessor(path)
    model = sp.model_inference_subprocess
    # Use threads here to inject saved images, without patching any V2 files.
    inference = Thread(target=model.process_main, daemon=True)
    scheduler = Thread(target=engine.schedule, args=(config, sp.output_batch_shared_tensor.name,
                                                      sp.output_shared_tensor.name, sp.state), daemon=True)
    camera = np.full((432, 768, 3), (32, 120, 200), np.uint8)
    roi = np.zeros(camera.shape[:2], np.float32)
    roi[120:400, 225:545] = 1
    results = list(stills())
    filtered = 0
    with patch("stability.GarmentStabilizer") as pose:
        pose.return_value.mask.return_value = roi
        inference.start()
        scheduler.start()
        try:
            epoch = sp.begin_session()
            seq = 0
            for strength in (0, .15):
                for original in results:
                    revision = sp.set_conditioning(camera, "test", "v5" if strength else "baseline")
                    for index, image in enumerate((original, original, cv2.add(original, (8, 8, 8, 0)))):
                        seq += 1
                        ts = seq * 150
                        model.process_frame_with_pipeline = lambda rgb: image.copy()
                        assert sp.offer_frame(camera, ts, epoch)
                        end = monotonic() + 20
                        while sp.state.published.value < seq * 4:
                            if sp.state.stop.is_set() or monotonic() > end:
                                raise RuntimeError(sp.counters())
                            sleep(.005)
                        output, meta = sp.read_result()
                        assert (meta["epoch"], meta["conditioning_revision"], meta["source_ts"]) == (epoch, revision, ts)
                        assert meta["interpolation_index"] == 3 and meta["interpolation_count"] == 4
                        assert meta["v5_strength"] == strength
                        delta = cv2.absdiff(output, image[:, :, ::-1])
                        if strength == 0 or index < 2:
                            assert not delta.any() and not meta["stability_applied"]
                        else:
                            assert not delta[roi == 0].any() and delta.max() <= 2
                            assert bool(meta["stability_applied"]) == bool(delta.any())
                            filtered += int(delta.any())
                        assert meta["source_oldest_ts"] == (ts-150 if delta.any() else ts)
                        if index == 0:
                            # No interpolation across a garment change.
                            batch = sp.output_batch_shared_tensor.to_numpy()
                            assert np.all(batch == original[:, :, ::-1])
            assert filtered and sp.counters()["scheduler_mode"] == "paced"
            print("4 verified stills;", seq, "inputs;", sp.state.published.value,
                  "CPU stand-in publications;", filtered, "perturbed frames filtered")
        finally:
            sp.state.stop.set()
            inference.join(10)
            scheduler.join(10)
            assert not inference.is_alive() and not scheduler.is_alive()
            sp.stop()
            model.command_queue.close()
            model.command_queue.join_thread()


if __name__ == "__main__":
    run()
