"""Stage the V5 worker from pinned inputs, without editing the source snapshot."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parent


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected hook: {before}")
    return text.replace(before, after)


def stage():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    inputs = {}
    for name, digest in manifest["sha256"].items():
        data = (ROOT / manifest["source"] / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected V2 input: {name}")
        inputs[name] = data
    engine = inputs["engine.py"].decode()
    for before, after in (
        ("from stability import GarmentStabilizer", "from quality import GarmentStabilizer, REASONS"),
        # Module-level import (the stabilizer import above sits inside a method).
        ("import multiprocessing as mp", "import multiprocessing as mp\nfrom prompt_policy import guard_prompt"),
        ("self.stabilizer.apply(rgb, image)", "self.stabilizer.apply(rgb, image, meta)"),
        ("self.stabilizer.applied = False", "self.stabilizer.reset()"),
        ('"published_at")  #', '"published_at", "v5_strength", "v5_reason")  #'),
        # Bind strength to the input snapshot, never to the completion time of FLUX.
        ('"conditioning_revision": revision}', '''"conditioning_revision": revision,
                                "v5_strength": s.temporal_strength.value}'''),
        ("strength = float(s.temporal_strength.value)", 'strength = meta["v5_strength"]'),
        ('                meta["stability_ms"] =', '''                meta["v5_reason"] = REASONS.index(self.stabilizer.reason) if strength else 0
                meta["stability_ms"] ='''),
        ("            s.requested_revision.value = 0", """            s.requested_revision.value = 0
            s.temporal_strength.value = 0"""),
        ("    def set_conditioning(self, image, prompt):", """    def set_conditioning(self, image, prompt, mode):
        if mode not in ("baseline", "v5"):
            raise ValueError("Expected baseline or v5")
        prompt = guard_prompt(prompt)"""),
        ("            s.requested_revision.value += 1", """            s.input_valid.value = False
            s.temporal_strength.value = .15 if mode == "v5" else 0
            s.requested_revision.value += 1"""),
    ):
        engine = replace(engine, before, after)
    compile(engine, "engine.py", "exec")
    inputs["engine.py"] = engine.encode()
    inputs["quality.py"] = (ROOT / "quality.py").read_bytes()
    inputs["prompt_policy.py"] = (ROOT / "prompt_policy.py").read_bytes()
    local = ROOT / ".local"
    local.mkdir(exist_ok=True)
    target = Path(mkdtemp(prefix="worker-", dir=local))
    for name, data in inputs.items():
        path = target / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    return target


if __name__ == "__main__":
    print(stage())
