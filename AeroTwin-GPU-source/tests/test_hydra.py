"""Integration test exercised by pytest/CI with the config extra installed."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("hydra"), "Hydra not installed")
class HydraTests(unittest.TestCase):
    def test_experiment_writes_resolved_config_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "aerotwin.experiment",
                    "numerics.grid=16",
                    f"hydra.run.dir={output}",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["grid"], 16)
            self.assertTrue((output / "resolved.yaml").exists())
