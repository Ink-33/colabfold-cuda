"""Pure-CPU unit tests for af3/gate.py guards."""
import contextlib
import importlib.util
import io
import json
import os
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
    spec = importlib.util.spec_from_file_location("af3_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


class Af3GateRunTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def _make_side_effect(self, pdb_path, second_result, with_timing=True):
        state = {"n": 0}

        def _fake_run(cmd, **kwargs):
            state["n"] += 1
            if state["n"] == 1:
                with open(pdb_path, "w", encoding="utf-8") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")
                out = "mean pLDDT 90.00  pTM 0.8500\n"
                if with_timing:
                    out += "total 123.4 ms\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return second_result

        return _fake_run

    def test_score_failure_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "case1.pdb")
            bad_score = subprocess.CompletedProcess(
                ["score.py"], 1, stdout="", stderr="ValueError: non-finite coordinates\n"
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, bad_score)):
                got = self.gate.run("case1", "af3", [], [], ["ref.pdb"])
            self.assertIn("error", got)
            self.assertIn("unscored", got["error"])

    def test_bonds_failure_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "case2.pdb")
            bad_bonds = subprocess.CompletedProcess(["bonds.py"], 1, stdout="", stderr="URLError: offline\n")
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, bad_bonds)):
                got = self.gate.run("case2", "af3", [], [], None, codes="GOL")
            self.assertIn("error", got)
            self.assertIn("bonds failed", got["error"])

    def test_bonds_dash_fails_for_requested_classes_and_allows_absent_unrequested(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "lig.pdb")
            dash_lig = subprocess.CompletedProcess(
                ["bonds.py"], 0,
                stdout="mainchain 0.012 (50)  sidechain 0.015 (80)  peptide 0.010 (49)  nucleic -  ligand -\n",
                stderr="",
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, dash_lig)):
                got = self.gate.run("lig", "af3", [], [], None, codes="GOL,SEP")
            self.assertIn("error", got)
            self.assertIn("ligand", got["error"])

            pdb_dna = os.path.join(tmp, "dna.pdb")
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb_dna, dash_lig)):
                got_dna = self.gate.run("dna", "af3", [], [], None, codes="DA,DC,DG,DT")
            self.assertIn("error", got_dna)
            self.assertIn("nucleic", got_dna["error"])

            # Modified base (5CM) + DNA requires both nucleic and ligand classes.
            pdb_5cm = os.path.join(tmp, "dna5cm.pdb")
            only_nuc = subprocess.CompletedProcess(
                ["bonds.py"], 0,
                stdout="mainchain -  sidechain -  peptide -  nucleic 0.044 (40)  ligand -\n",
                stderr="",
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb_5cm, only_nuc)):
                got_5cm = self.gate.run("dna5cm", "af3", [], [], None, codes="DA,DC,DG,DT,5CM")
            self.assertIn("error", got_5cm)
            self.assertIn("ligand", got_5cm["error"])

            # Pure DNA case passes when nucleic is present and ligand is '-'.
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb_dna, only_nuc)):
                got_dna_ok = self.gate.run("dna", "af3", [], [], None, codes="DA,DC,DG,DT")
            self.assertNotIn("error", got_dna_ok)
            self.assertEqual(got_dna_ok["nucleic"], 0.044)
            self.assertNotIn("ligand", got_dna_ok)

            # Pure ligand case passes when ligand is present and nucleic is '-'.
            only_lig = subprocess.CompletedProcess(
                ["bonds.py"], 0,
                stdout="mainchain 0.012 (50)  sidechain 0.015 (80)  peptide 0.010 (49)  nucleic -  ligand 0.022 (6)\n",
                stderr="",
            )
            with mock.patch.object(self.gate.subprocess, "run", side_effect=self._make_side_effect(pdb, only_lig)):
                got_lig_ok = self.gate.run("lig", "af3", [], [], None, codes="GOL")
            self.assertNotIn("error", got_lig_ok)
            self.assertEqual(got_lig_ok["ligand"], 0.022)
            self.assertNotIn("nucleic", got_lig_ok)

    def test_stale_affinity_json_removed_before_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = os.path.join(tmp, "aff.pdb")
            stale_aff = os.path.join(tmp, "aff_affinity.json")
            with open(stale_aff, "w", encoding="utf-8") as f:
                f.write('{"stale": true}\n')

            def _fake_run(cmd, **kwargs):
                with open(pdb, "w", encoding="utf-8") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")
                out = (
                    f"-> {self.gate.ATP_STANDARDISED}\n"
                    "mean pLDDT 95.00  pTM 0.9500\n"
                    "affinity: log10(IC50 / uM) -0.1421  binder probability 0.3305\n"
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=_fake_run):
                got = self.gate.run("aff", "boltz2", ["--affinity=B"], [], None)
            self.assertIn("error", got)
            self.assertIn("affinity", got["error"])
            self.assertFalse(os.path.exists(stale_aff))

    def test_atomic_baseline_write_preserves_existing_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "gate-baseline.json"
            original = '{"af3-6mrr": {"plddt": 87.77, "ptm": "0.7653", "rmsd": 0.616}}\n'
            base_path.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(base_path)
            self.gate.TMP = tmp
            nan_result = {"rmsd": 0.6, "plddt": float("nan"), "ptm": "0.7653", "ms": 10.0}
            with mock.patch.object(self.gate, "run", return_value=nan_result), \
                 mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=af3-6mrr"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(ValueError):
                    self.gate.main()
            self.assertEqual(base_path.read_text(encoding="utf-8"), original)
            self.assertFalse(Path(str(base_path) + ".part").exists())

    def test_write_refused_when_case_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "gate-baseline.json"
            original = '{"af3-6mrr": {"plddt": 87.77, "ptm": "0.7653", "rmsd": 0.616}}\n'
            base_path.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(base_path)
            self.gate.TMP = tmp
            with mock.patch.object(self.gate, "run", return_value={"error": "fold failed"}), \
                 mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=af3-6mrr"]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    self.gate.main()
            self.assertEqual(ctx.exception.code, 1)
            self.assertEqual(base_path.read_text(encoding="utf-8"), original)

    def test_served_seeds_cleans_stale_pdbs_and_catches_called_process_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            stale = Path(tmp) / "served-seed-a.pdb"
            stale.write_text("ATOM stale\n", encoding="utf-8")

            class FakeProc:
                def poll(self):
                    return None
                def terminate(self):
                    pass
                def wait(self):
                    return 0

            def fake_popen(cmd, stdout=None, stderr=None):
                stdout.write("serving\n")
                stdout.flush()
                return FakeProc()

            def fake_run(cmd, **kwargs):
                raise subprocess.CalledProcessError(2, cmd, output=b"", stderr=b"client boom\n")

            with mock.patch.object(self.gate.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                err = self.gate.served_seeds()
            self.assertIsInstance(err, str)
            self.assertIn("exit 2", err)
            self.assertFalse(stale.exists())

    def test_served_seeds_startup_timeout_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp

            class HangingProc:
                def __init__(self):
                    self.terminated = False
                def poll(self):
                    return None
                def terminate(self):
                    self.terminated = True
                def wait(self):
                    return 0

            proc = HangingProc()
            run_mock = mock.Mock()
            with mock.patch.object(self.gate.subprocess, "Popen", return_value=proc), \
                 mock.patch.object(self.gate.subprocess, "run", run_mock), \
                 mock.patch.object(self.gate.time, "sleep", lambda _: None):
                err = self.gate.served_seeds()
            self.assertIsInstance(err, str)
            self.assertIn("timed out", err)
            self.assertTrue(proc.terminated)
            run_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
