"""Smoke checks for the portable WS2 analytical-baseline entry point."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_baselines.py"


class BaselinesCLI(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "input.h5"
        self.reference = self.root / "reference.npz"
        self.output = self.root / "output"

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--data", str(self.data),
             "--output", str(self.output), *args],
            cwd=self.root, capture_output=True, text=True, check=False,
        )

    def fixture(self, shape=(90000, 63, 63), dtype=np.float64):
        with h5py.File(self.data, "w") as file:
            file.create_dataset("data_k", shape=shape, dtype=dtype)
            file.create_dataset("coor", data=np.zeros((2, 90000)))

    def test_help_resolves_from_another_working_directory(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--reference", result.stdout)

    def test_informed_probe_requested_without_reference_has_clear_error(self):
        self.fixture()
        result = self.run_cli("--condition", "epie", "--methods", "obf")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--reference is required", result.stderr)
        self.assertFalse(self.output.exists())

    def test_moment_methods_do_not_need_reference(self):
        self.fixture()
        result = self.run_cli("--methods", "icom", "idpc", "--validate-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.output.exists())

    def test_wrong_scan_shape_is_rejected_before_computation(self):
        self.fixture(shape=(100, 63, 63))
        result = self.run_cli("--methods", "icom")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("(90000, 63, 63)", result.stderr)
        self.assertFalse(self.output.exists())

    def test_float32_input_is_rejected(self):
        self.fixture(dtype=np.float32)
        result = self.run_cli("--methods", "icom", "--validate-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("float64", result.stderr)

    def test_reference_must_have_two_complex_modes(self):
        self.fixture()
        np.savez(self.reference, probe=np.ones((1, 63, 63), dtype=np.complex128),
                 coor=np.zeros((2, 90000)))
        result = self.run_cli("--methods", "obf", "--reference", str(self.reference),
                              "--validate-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("two complex probe modes", result.stderr)

    def test_reference_coordinates_must_match(self):
        self.fixture()
        np.savez(self.reference, probe=np.ones((2, 63, 63), dtype=np.complex128),
                 coor=np.ones((2, 90000)))
        result = self.run_cli("--methods", "obf", "--reference", str(self.reference),
                              "--validate-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("coordinates do not match", result.stderr)

    def test_archived_cbed_calibration_can_replay_direct_methods(self):
        self.fixture()
        result = self.run_cli("--condition", "cbed", "--methods", "ssb", "wdd",
                              "--cbed-calibration", "archived", "--validate-only")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cbed_only_does_not_open_reference(self):
        self.fixture()
        result = self.run_cli("--condition", "cbed", "--methods", "obf",
                              "--reference", str(self.reference), "--validate-only")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
