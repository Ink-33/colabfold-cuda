"""Pure-CPU unit tests for gate_baseline.py GPU/chip discovery and --write guards."""
import os
import tempfile
import types
import unittest
from unittest import mock

import gate_baseline


class GateBaselineTest(unittest.TestCase):
    def test_default_env_prefers_cuda_driver_ordinal_over_nvidia_smi(self):
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(gate_baseline, "_cuda_name", return_value="NVIDIA H100 80GB HBM3") as cuda_mock, \
             mock.patch.object(gate_baseline.subprocess, "run",
                               return_value=types.SimpleNamespace(returncode=0, stdout="NVIDIA L4\n")) as smi_mock:
            self.assertEqual(gate_baseline.gpu(), "h100-80gb-hbm3")
            cuda_mock.assert_called_once()
            smi_mock.assert_not_called()

    def test_falls_back_to_nvidia_smi_when_libcuda_unavailable(self):
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(gate_baseline, "_cuda_name", return_value=None), \
             mock.patch.object(gate_baseline.subprocess, "run",
                               return_value=types.SimpleNamespace(returncode=0, stdout="NVIDIA L40S\n")) as smi_mock:
            self.assertEqual(gate_baseline.gpu(), "l40s")
            smi_mock.assert_called_once()

    def test_cuda_baseline_write_rejects_unknown_gpu(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(gate_baseline, "gpu", return_value="unknown"):
            # Read-only mode still falls back to shared A100 baseline for CPU-only gate imports.
            self.assertEqual(gate_baseline.cuda_baseline(d, write=False), os.path.join(d, "gate-baseline.json"))
            # --write must refuse to create gate-baseline.unknown.json.
            with self.assertRaises(RuntimeError):
                gate_baseline.cuda_baseline(d, write=True)

    def test_metal_baseline_write_rejects_unknown_chip(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(gate_baseline, "chip", return_value="unknown"):
            self.assertEqual(gate_baseline.baseline(d, write=False), os.path.join(d, "gate-baseline.m2.json"))
            with self.assertRaises(RuntimeError):
                gate_baseline.baseline(d, write=True)


    def test_gpu_normalizes_placeholder_nvidia_smi_strings_when_env_unset(self):
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
        for raw in ("N/A\n", "No devices were found\n"):
            with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(gate_baseline, "_cuda_name", return_value=None), \
                    mock.patch.object(gate_baseline.subprocess, "run",
                                      return_value=types.SimpleNamespace(returncode=0, stdout=raw)):
                self.assertEqual(gate_baseline.gpu(), "unknown")
                with self.assertRaises(RuntimeError):
                    gate_baseline.cuda_baseline(d, write=True)

    def test_chip_ignores_nonzero_sysctl_stdout(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gate_baseline.subprocess, "run",
                                  return_value=types.SimpleNamespace(returncode=1, stdout="sysctl: unknown oid\n")):
            self.assertEqual(gate_baseline.chip(), "unknown")
            with self.assertRaises(RuntimeError):
                gate_baseline.baseline(d, write=True)


if __name__ == "__main__":
    unittest.main()
