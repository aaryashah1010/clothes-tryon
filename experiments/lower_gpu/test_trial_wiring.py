"""Local regression checks for the isolated Modal trial's launch wiring.

Parses source only: importing this file cannot start Modal, import torch,
load models or request a GPU. These checks complement real CPU preflight;
they do not establish GPU compatibility or performance.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class TrialWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / "cloud_modal/lower_gpu_trial.py").read_text(encoding="utf-8"))
        helper = ast.parse((ROOT / "cloud_modal/mpeg_trial_core.py").read_text(encoding="utf-8"))
        cls.phases = next(
            ast.literal_eval(node.value)
            for node in helper.body
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name) and node.target.id == "PHASES"
        )
        cls.functions = {
            node.name: node for node in cls.tree.body if isinstance(node, ast.FunctionDef)
        }

    def test_every_literal_progress_phase_is_supported(self):
        checked = []
        for node in ast.walk(self.tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "write_phase" and len(node.args) > 2
                    and isinstance(node.args[2], ast.Constant)):
                phase = node.args[2].value
                checked.append(phase)
                self.assertIn(phase, self.phases)
        self.assertIn("running:compare", checked)

    def test_remote_environment_carries_app_and_gpu_selection(self):
        assignment = next(
            node for node in self.tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "TRIAL_ENV"
                    for target in node.targets)
        )
        self.assertIsInstance(assignment.value, ast.Dict)
        keys = {key.value for key in assignment.value.keys if isinstance(key, ast.Constant)}
        self.assertTrue({"LOWER_GPU_APP_NAME", "LOWER_GPU_SPEC", "LOWER_GPU_MARKERS",
                         "LOWER_GPU_MIN_VRAM_GIB"}.issubset(keys))

    def test_both_images_receive_the_remote_environment(self):
        exports = 0
        for node in ast.walk(self.tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "env" and node.args):
                continue
            value = node.args[0]
            direct = isinstance(value, ast.Name) and value.id == "TRIAL_ENV"
            unpacked = isinstance(value, ast.Dict) and any(
                key is None and isinstance(item, ast.Name) and item.id == "TRIAL_ENV"
                for key, item in zip(value.keys, value.values)
            )
            exports += int(direct or unpacked)
        self.assertGreaterEqual(exports, 2)

    def test_shared_helper_is_packaged_for_both_images(self):
        mounts = [
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_local_file" and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "/root/mpeg_trial_core.py"
        ]
        self.assertGreaterEqual(len(mounts), 2)

    def test_cpu_preflight_checks_actual_adapter_and_oom_class(self):
        text = ast.unparse(self.functions["preflight"])
        self.assertIn("from experiments.lower_gpu.runtime import LowerGpuInference", text)
        self.assertIn("torch.cuda.OutOfMemoryError", text)
        self.assertIn("RIFE-safetensors/flownet.safetensors", text)

    def test_controller_receives_explicit_approved_selection(self):
        calls = [node for node in ast.walk(self.functions["main"])
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and isinstance(node.func.value, ast.Name)
                 and node.func.value.id == "workflow" and node.func.attr == "remote"]
        self.assertEqual(len(calls), 1)
        keywords = {item.arg: item.value for item in calls[0].keywords}
        self.assertEqual(ast.unparse(keywords["approved_gpu"]), "GPU_SPEC")
        self.assertEqual(ast.unparse(keywords["approved_app"]), "APP_NAME")

    def test_remote_selection_guard_precedes_gpu_submission(self):
        workflow = self.functions["workflow"]
        submit = next(node for node in ast.walk(workflow)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and isinstance(node.func.value, ast.Name)
                      and node.func.value.id == "batch" and node.func.attr == "spawn")
        guards = [node for node in workflow.body if isinstance(node, ast.If)
                  and {"approved_gpu", "approved_app"}.issubset(
                      {name.id for name in ast.walk(node.test) if isinstance(name, ast.Name)})]
        self.assertTrue(guards)
        self.assertLess(guards[0].lineno, submit.lineno)
        self.assertTrue(any(isinstance(node, ast.Raise) for node in ast.walk(guards[0])))

    def test_absolute_deadline_can_only_shorten_the_window(self):
        values = [node.value for node in ast.walk(self.functions["workflow"])
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "deadline"
                          for target in node.targets)]
        self.assertTrue(any(isinstance(value, ast.Call)
                            and isinstance(value.func, ast.Name) and value.func.id == "min"
                            and [ast.unparse(item) for item in value.args] == ["deadline", "stop_deadline"]
                            for value in values))


if __name__ == "__main__":
    unittest.main()
