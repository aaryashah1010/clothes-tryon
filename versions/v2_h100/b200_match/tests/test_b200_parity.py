"""Step 1 drift tests: everything that reaches the model must match the B200 path.

These tests READ the frozen V1 payload (never write it) and fail if this copy's
prompts, sizes, qualities, seed or rate control ever drift from the B200 demo.
"""
import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
V1 = PROJECT / "versions/v1_normal_b200"
B200_REFERENCE = PROJECT.parent / ".local_runs/full-lower-gpu-8241bf1a5b8b4d7b962841fa3393759d/results/gpu_resident"

# The exact instruction sentences, verified verbatim inside the frozen V1 built
# page. prompts.ts splits two of them across string concatenations, so our copy
# is normalised (quote-plus-quote joins removed) before the substring check.
PROMPT_SENTENCES = [
    "Replace all upper-body clothing, collar, sleeves and every print, logo or text on the original shirt "
    "with ONLY the reference garment and its design. Keep face, pose and background unchanged.",
    " The top has long sleeves covering both arms to the wrists in every frame.",
    " The top is a hoodie: the hood is always drawn behind the neck and shoulders.",
    " Keep the top open at the front as pictured in every frame; a shirt is always visible underneath, never bare chest.",
    " Keep the top closed as pictured in every frame; preserve its neckline, buttons, zip, belt and overlap.",
    " Keep the top partly open at the pictured gap and fastening height in every frame; never fully open or close it.",
    " Match the pictured front opening and fastenings in every frame.",
    " At a neckline gap, a shirt is always visible; never bare chest.",
    " Match the reference garment's pattern, stripe/check count, size and placement.",
    "Replace the person's trousers, skirt or shorts with the garment in the reference image, as it is worn in "
    "the reference. Keep the person's top, face, pose and background unchanged.",
    " These are full-length trousers: both legs are covered all the way down to the ankles in every frame. "
    "Never shorten them to shorts and never end them at the knee.",
    " The garment ends just below the knee and stays that length in every frame.",
    " These are shorts: they end above the knee in every frame, and the lower legs below them are bare.",
    "Wear reference top (above) and bottoms (below). Remove original clothes/prints/logos/text. Keep face/pose/background.",
    " The bottoms end just below the knee.",
    " The shorts end above the knee; lower legs stay bare.",
    " The trousers cover both legs to the ankles; never shorten to shorts.",
]

# Input fixture hashes recorded by the B200 reference run (bench_report.json).
B200_FIXTURE_SHA256 = {
    "people/cropped/person1_plaid_shirt.png": "5a3a943ca226e8ccb21cc5144299ad34fe29e09c07fead58afdbde2d5d1a851c",
    "people/cropped/img1.png": "7149bba3d064138c43886d0a3dc94a1c0bafb2e661dbd17178c283904302c776",
    "versions/v1_normal_b200/project/site/dist-share/garments/tee-doodle-yellow.png":
        "0d8914419015ade1167868ab4a7629f6b28cfb991305f5715318f19e2137dd58",
    "versions/v1_normal_b200/project/site/dist-share/garments/blazer-sage.png":
        "9b324ad1dfcab86c49eebe00b9b1ce93e496eed8104210fb38d62db8a139f1e1",
}


def v1_bundle():
    candidates = sorted((V1 / "project/site/dist-share/assets").glob("share-*.js"))
    scripts = [p for p in candidates if p.suffix == ".js" and "css" not in p.name]
    assert scripts, "frozen V1 built page not found"
    return scripts[0].read_text(encoding="utf-8")


def normalised(path: Path) -> str:
    # Join TypeScript string-literal concatenations: `"... " +\n  "..."` -> one string.
    text = path.read_text(encoding="utf-8").replace("\r", "")
    return re.sub(r'"\s*\+\s*\n?\s*"', "", text)


class PromptParityTests(unittest.TestCase):
    def test_every_instruction_sentence_matches_the_b200_page(self):
        bundle = v1_bundle()
        ours = normalised(ROOT / "site/src/core/prompts.ts")
        for sentence in PROMPT_SENTENCES:
            self.assertIn(sentence, bundle, f"V1 page lost: {sentence[:60]!r}")
            self.assertIn(sentence, ours, f"our prompts.ts drifted: {sentence[:60]!r}")
    def test_default_prompt_matches_the_b200_server(self):
        sentence = ("The person is wearing the clothing item from the reference image. "
                    "Keep the face, pose and background unchanged.")
        # Both files split the constant over two adjacent string literals.
        v1_server = re.sub(r'"\s*\n\s*"', "", (V1 / "project/server/live_server.py").read_text(encoding="utf-8"))
        ours = re.sub(r'"\s*\n\s*"', "", (ROOT / "server_h100.py").read_text(encoding="utf-8"))
        self.assertIn(sentence, v1_server)
        self.assertIn(sentence, ours)
    def test_prompt_cap_is_600_characters_in_both(self):
        self.assertIn("PROMPT_MAX_CHARS = 600", (ROOT / "site/src/core/config.ts").read_text(encoding="utf-8"))
        self.assertIn("[:600]", (ROOT / "server_h100.py").read_text(encoding="utf-8"))


class CameraAndGarmentParityTests(unittest.TestCase):
    def test_upload_rate_control_matches_the_b200_page(self):
        bundle = v1_bundle()
        rate = (ROOT / "site/src/core/rateControl.ts").read_text(encoding="utf-8")
        # Same congestion thresholds and bounds, and the same 0.75 starting quality.
        for token in ("Math.max(.5,e-.03)", "Math.min(.8,e+.01)", ">200", "<80", "=.75,"):
            self.assertIn(token, bundle)
        # Same thresholds and steps; the floor parameter defaults to the B200 0.5
        # (behavioural equality is unit-tested in site/tests/overrides.test.ts).
        for token in ("floor = 0.5", "quality - 0.03", "quality + 0.01",
                      "Math.min(0.8", "queueing > 200", "queueing < 80"):
            self.assertIn(token, rate)
        self.assertIn("jpegQuality = 0.75", (ROOT / "site/src/livegpu.ts").read_text(encoding="utf-8"))
    def test_garment_reference_build_matches_the_b200_page(self):
        bundle = v1_bundle()
        ours = (ROOT / "site/src/services/garmentImage.ts").read_text(encoding="utf-8")
        # 512x512 white square, 0.94 fit (minified as 481.28 = 512*0.94), JPEG 0.9.
        self.assertIn("481.28/Math.max", bundle)
        self.assertIn("`image/jpeg`,.9)", bundle)
        self.assertIn("GARMENT_REF = 512", ours)
        self.assertIn("GARMENT_REF * 0.94", ours)
        self.assertIn('toDataURL("image/jpeg", 0.9)', ours)
    def test_upload_crop_jpeg_is_092_in_both(self):
        self.assertIn("`image/jpeg`,.92)", v1_bundle())
        self.assertIn('"image/jpeg", 0.92', (ROOT / "site/src/garments.ts").read_text(encoding="utf-8"))


class ServerParityTests(unittest.TestCase):
    def test_output_jpeg_92_and_send_cap_20_are_forced(self):
        server = (ROOT / "server_h100.py").read_text(encoding="utf-8")
        self.assertIn("args.jpeg_quality, args.send_fps = 92, 20", server)
    def test_profiles_match_the_frozen_b200_quality_record(self):
        quality = json.loads((V1 / "version.json").read_text(encoding="utf-8"))["quality"]
        baseline = json.loads((ROOT / "profiles/baseline.json").read_text(encoding="utf-8"))
        self.assertEqual((baseline["width"], baseline["height"]), (quality["width"], quality["height"]))
        self.assertEqual(baseline["steps"], quality["steps"])
        self.assertEqual([baseline["reference_width"], baseline["reference_height"]], quality["reference"])
        self.assertEqual(baseline["jpeg_quality"], quality["jpeg_quality"])
        self.assertEqual(baseline["send_fps"], quality["send_fps"])
        self.assertEqual(baseline["interpolation_exponent"], quality["interpolation_exponent"])
        self.assertEqual(baseline["int8"], quality["int8"])
        self.assertEqual(baseline["spatial_cache"], quality["spatial_cache"])
        self.assertTrue(baseline["tiny_vae"] is quality["tiny_vae"] is True)
        # Step 2: B200 kept the encoder on the GPU; so do we.
        self.assertEqual(json.loads((V1 / "version.json").read_text())["text_encoder_offload"], "gpu_resident")
        self.assertEqual(baseline["text_encoder_offload"], "gpu_resident")
    def test_default_display_policy_equals_the_baseline_profile(self):
        baseline = json.loads((ROOT / "profiles/baseline.json").read_text(encoding="utf-8"))
        metrics = (ROOT / "site/src/v2Metrics.ts").read_text(encoding="utf-8")
        match = re.search(r"defaultPolicy: DisplayPolicy = \{([^}]*)\}", metrics)
        self.assertIsNotNone(match)
        body = match.group(1)
        self.assertIn('name: "baseline"', body)
        for key, field in (("hold_max_ms", "hold_max_ms"), ("blend_max_ms", "blend_max_ms"),
                           ("max_inflight", "max_inflight"), ("interpolation_exponent", "interpolation_exponent")):
            self.assertIn(f"{field}: {baseline[key]}", body)
        self.assertIn("adaptive_blend: true", body)
    def test_launch_uses_gpu_resident_and_baseline_default(self):
        launch = (ROOT / "launch.py").read_text(encoding="utf-8")
        self.assertIn('"text_encoder_offload": "gpu_resident"', launch)
        self.assertIn("default=DEFAULT_PROFILE", launch)
        self.assertIn('DEFAULT_PROFILE = "baseline"', (ROOT / "config.py").read_text(encoding="utf-8"))
    def test_bench_seed_matches_the_b200_reference_run(self):
        runner = (PROJECT / "versions/v2_h100/project/experiments/lower_gpu/bench_runner.py").read_text(encoding="utf-8")
        self.assertIn("default_seed=52", runner)


class FixtureParityTests(unittest.TestCase):
    def test_local_fixture_bytes_match_the_b200_runs_recorded_hashes(self):
        for relative, expected in B200_FIXTURE_SHA256.items():
            path = PROJECT / relative
            if "people/" in relative and not path.is_file():
                self.skipTest(f"private person fixture not on this machine: {relative}")
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected,
                             f"fixture drifted from the B200 reference inputs: {relative}")
    def test_b200_reference_outputs_exist_for_the_comparison(self):
        if not B200_REFERENCE.is_dir():
            self.skipTest("B200 reference folder not on this machine")
        report = json.loads((B200_REFERENCE / "bench_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["config_identity"]["text_encoder_offload"], "gpu_resident")
        for pair in ("print-shirt_plain-tee", "print-shirt_closed-blazer",
                     "plain-person_print-tee", "plain-person_closed-blazer"):
            self.assertTrue((B200_REFERENCE / "paired_outputs/gpu_resident" / f"{pair}.png").is_file(), pair)


if __name__ == "__main__":
    unittest.main()
