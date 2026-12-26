"""Pure-CPU unit tests for af2/gate.py guards."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load_gate():
    repo = HERE.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import gate_baseline
    spec = importlib.util.spec_from_file_location("af2_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")), \
         mock.patch.object(gate_baseline, "baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


class Af2GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def test_run_oracle_rejects_nan_even_with_valid_other_pass(self):
        out = (
            "  evoformer block 0 pair       relRMS 1.000e-06\n"
            "  evoformer pair               relRMS 2.000e-06\n"
            "  atom37 positions             relRMS 3.000e-06\n"
            "  atom37 positions             relRMS nan\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            with mock.patch.object(
                self.gate.subprocess, "run",
                return_value=subprocess.CompletedProcess(["cf-af2"], 0, out, ""),
            ):
                got, err = self.gate.run_oracle("data-x", 2, "w", fast=False, per_pass=False)
        self.assertIsNone(got)
        self.assertIsNotNone(err)
        self.assertIn("nan", err)

    def test_run_fold_checks_score_returncode_and_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "6mrr.pdb"

            def fake_fail_with_rmsd(cmd, **kwargs):
                if cmd[0].endswith("cf-af2"):
                    pdb.write_text("END\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500\n1 passes, 12.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 2, "CA RMSD 0.40 A\n", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_fail_with_rmsd):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)

            def fake_fail_empty(cmd, **kwargs):
                if cmd[0].endswith("cf-af2"):
                    pdb.write_text("END\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500\n1 passes, 12.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 1, "", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_fail_empty):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)
            self.assertIn("exit 1", got["error"])

    def test_main_handles_none_ms_and_exact_plddt_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            # 64.01 - 63.51 == 0.5000000000000071 in IEEE 754 float64
            baseline.write_text(json.dumps({"6mrr": {"rmsd": 10.000, "plddt": 63.51, "ptm": "0.8000"}}), encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            got = {"rmsd": 10.100, "plddt": 64.01, "ptm": "0.8000", "ms": None}
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr"]), \
                 mock.patch.object(self.gate, "run_fold", return_value=got):
                self.gate.main()

    def test_write_does_not_overwrite_baseline_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = {"6mrr": {"rmsd": 1.0, "plddt": 90.0, "ptm": "0.8000"}}
            baseline.write_text(json.dumps(original), encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr", "--write"]), \
                 mock.patch.object(self.gate, "run_fold", return_value={"error": "failed"}):
                with self.assertRaises(SystemExit) as cm:
                    self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(json.loads(baseline.read_text(encoding="utf-8")), original)


if __name__ == "__main__":
    unittest.main()
