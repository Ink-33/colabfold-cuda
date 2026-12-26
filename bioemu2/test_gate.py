"""Pure-CPU unit tests for bioemu2/gate.py guards."""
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
    spec = importlib.util.spec_from_file_location("bioemu2_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


def write_ca_pdb(path, coords):
    lines = []
    for idx, (x, y, z) in enumerate(coords, 1):
        lines.append(f"ATOM  {idx:5d}  CA  ALA A{idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C\n")
    lines.append("END\n")
    Path(path).write_text("".join(lines), encoding="utf-8")


class BioEmu2GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def test_bonds_checks_returncode(self):
        with mock.patch.object(
            self.gate.subprocess, "run",
            return_value=subprocess.CompletedProcess(["bonds.py"], 1, "", "bad residue\n"),
        ):
            got = self.gate.bonds("dummy.pdb", "GOL,SEP")
        self.assertIn("error", got)
        self.assertIn("bonds:", got["error"])

    def test_score6mrr_rejects_ca_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            short_pdb = Path(tmp) / "short.pdb"
            write_ca_pdb(short_pdb, [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0)])
            score = self.gate.fold_cases("")["6mrr"][2]
            got = score([str(short_pdb)])
        self.assertIn("error", got)
        self.assertIn("CA atoms", got["error"])

    def test_chain_ok_handles_single_ca_without_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            one_ca = Path(tmp) / "one.pdb"
            write_ca_pdb(one_ca, [(0.0, 0.0, 0.0)])
            med, ok = self.gate.chain_ok(str(one_ca))
        self.assertFalse(ok)
        self.assertNotEqual(med, med)  # NaN

    def test_propagation_handles_single_frame_without_zero_division(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            start = Path(tmp) / "6mrr.pdb"
            write_ca_pdb(start, [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0)])
            with mock.patch.object(self.gate, "fold", return_value=([str(start)], "ok", None)):
                got = self.gate.propagation("")
        self.assertIn("error", got)
        self.assertIn("at least 2", got["error"])

    def test_only_accepts_6mrr_propagation_and_rejects_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.BASELINE = str(Path(tmp) / "missing.json")
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr-propagation"]), \
                 mock.patch.object(self.gate, "propagation", return_value={"frames": 2, "step1": 1.0, "caca": 3.8}) as prop:
                self.gate.main()
            prop.assert_called_once()

        for bad in (["gate.py", "--only"], ["gate.py", "--only=folds", "--only=6mrr"], ["gate.py", "--only=unknown-arm"]):
            with mock.patch.object(sys, "argv", bad):
                with self.assertRaises(SystemExit):
                    self.gate.main()

    def test_only_oracles_fails_when_zero_oracles_ran(self):
        with mock.patch.object(sys, "argv", ["gate.py", "--only=oracles"]):
            with self.assertRaises(SystemExit) as cm:
                self.gate.main()
        self.assertEqual(cm.exception.code, 1)

    def test_write_does_not_overwrite_baseline_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = {"6mrr": {"rmsd": 1.0, "mean": 1.1, "best": 0.9, "caca": 3.8}}
            baseline.write_text(json.dumps(original), encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr", "--write"]), \
                 mock.patch.object(self.gate, "fold", return_value=(None, "oom\n", None)):
                with self.assertRaises(SystemExit) as cm:
                    self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(json.loads(baseline.read_text(encoding="utf-8")), original)


if __name__ == "__main__":
    unittest.main()
