"""Check fold tolerances at the precision of the reported metrics."""
import ast
from decimal import Decimal
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
BASE = json.loads((HERE / "gate-baseline.json").read_text(encoding="utf-8"))


def fold_check():
    # Importing gate.py probes the device. Compile just the tolerances and the baseline branch.
    path = HERE / "gate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def names(expr):
        return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}

    limits = [n for n in tree.body if isinstance(n, ast.Assign)
              and any(key.startswith("TOL_") for key in names(n.targets[0]))]
    branch, = [n for n in ast.walk(tree) if isinstance(n, ast.If) and names(n.test) == {"want", "write"}]
    return compile(ast.Module([*limits, branch], type_ignores=[]), str(path), "exec")


CHECK = fold_check()


def held(got, want):
    state = dict(got=got, want=want, write=False, failed=0, json=json, Decimal=Decimal)
    exec(CHECK, state)
    return state["failed"] == 0


class FoldGateTests(unittest.TestCase):
    def test_printed_boundaries(self):
        # Limits in units of the last printed digit, computed independently in decimal.
        metrics = (("plddt", 100, 50), ("ptm", 10000, 100), ("rmsd", 1000, 50),
                   ("ligand", 1000, 10), ("nucleic", 1000, 10))
        cases = dict(BASE)
        # A 0.50 pLDDT step across 64 can subtract to slightly more than 0.50.
        cases["relative"] = {"plddt": 63.51, "rmsd": 10.000}
        cases["fractional"] = {"plddt": 64.01, "rmsd": 10.099}  # 0.10099 allows 0.100 but not 0.101
        for rmsd in (5.800, 10.100, 19.400):
            cases[f"relative-equality-{rmsd}"] = {"plddt": 90.0, "rmsd": rmsd}
        for name, want in cases.items():
            for key, scale, limit in metrics:
                if want.get(key) is None:
                    continue
                center = Decimal(str(want[key])) * scale
                if key == "rmsd":
                    limit = max(limit, center / 100)
                for sign in (-1, 1):
                    for step in (int(limit) - 1, int(limit), int(limit) + 1):
                        value = (center + sign * step) / scale
                        got = dict(want)
                        got[key] = f"{value:.4f}" if key == "ptm" else float(value)
                        with self.subTest(case=name, metric=key, value=got[key]):
                            self.assertEqual(held(got, want), step <= limit)

    def test_missing_metrics(self):
        want = BASE["1qys"]
        self.assertFalse(held(dict(want, rmsd=None), want))
        self.assertTrue(held(want, {"plddt": want["plddt"]}))
        self.assertTrue(held(want, dict(want, ptm=None, rmsd=None)))
        for key in ("ligand", "nucleic", "covalent"):
            want = next(row for row in BASE.values() if key in row)
            got = dict(want)
            del got[key]
            self.assertFalse(held(got, want), key)

    def test_covalent_is_strict(self):
        want = BASE["kras-sotorasib"]
        for distance in (2.19, 2.20, 2.21):
            self.assertEqual(held(dict(want, covalent=distance), want), distance < 2.2)

    def test_iptm_is_not_compared(self):
        row = BASE["1brs-complex"]
        self.assertTrue(held(dict(row, iptm="0.9000"), dict(row, iptm="0.1000")))


def load_gate():
    repo = HERE.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import gate_baseline
    spec = importlib.util.spec_from_file_location("ef2_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")), \
         mock.patch.object(gate_baseline, "baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


class GateGuardTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def test_run_fold_checks_score_returncode_and_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "6mrr.pdb"

            def fake_run(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text("END\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500 sampler 10.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 2, "CA RMSD 0.50 A\n", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)

            def fake_run_empty(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text("END\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500 sampler 10.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 1, "", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run_empty):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)
            self.assertIn("exit 1", got["error"])

    def test_run_fold_checks_bonds_returncode(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "rna-hairpin.pdb"

            def fake_run(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text("END\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 80.00 pTM 0.7000 sampler 12.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 1, "", "ccd missing\n")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                got = self.gate.run_fold("rna-hairpin", [], None, "A,C,G,U")
            self.assertIn("error", got)
            self.assertIn("bonds:", got["error"])

    def test_run_fold_kras_missing_covalent_atom_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "kras-sotorasib.pdb"

            def fake_run(cmd, **kwargs):
                if cmd[0].endswith("cf-ef2"):
                    pdb.write_text(
                        "ATOM      1  SG  CYS A  12       1.000   2.000   3.000  1.00 90.00           S\n",
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 88.00 pTM 0.8200 sampler 20.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 0, "ligand 0.010\n", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run):
                got = self.gate.run_fold("kras-sotorasib", [], None, "MOV")
            self.assertIn("error", got)
            self.assertIn("C25", got["error"])

    def test_run_oracle_rejects_nan(self):
        out = (
            "  trunk pass 3 out               relRMS nan\n"
            "  denoiser, step 0               relRMS 1.000e-06\n"
            "  confidence pLDDT per atom      relRMS 1.000e-06\n"
        )
        with mock.patch.object(
            self.gate.subprocess, "run",
            return_value=subprocess.CompletedProcess(["cf-ef2"], 0, out, ""),
        ):
            got, err = self.gate.run_oracle("data-x", fast=False)
        self.assertIsNone(got)
        self.assertIsNotNone(err)

    def test_only_validation_rejects_unknown_and_bare_flag(self):
        for bad in (["gate.py", "--only"], ["gate.py", "--only=folds", "--only=6mrr"], ["gate.py", "--only=bogus"]):
            with mock.patch.object(sys, "argv", bad):
                with self.assertRaises(SystemExit):
                    self.gate.main()

    def test_main_handles_none_ms_and_skips_baseline_write_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = {"6mrr": {"rmsd": 1.0, "plddt": 90.0, "ptm": "0.8000"}}
            baseline.write_text(json.dumps(original), encoding="utf-8")
            self.gate.BASELINE = str(baseline)

            # First: timing missing (ms=None) must print cleanly without TypeError
            ok_result = {"rmsd": 1.0, "plddt": 90.0, "ptm": "0.8000", "ms": None}
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr"]), \
                 mock.patch.object(self.gate, "run_fold", return_value=ok_result):
                self.gate.main()

            # Second: --write with a failure must NOT overwrite BASELINE
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr", "--write"]), \
                 mock.patch.object(self.gate, "run_fold", return_value={"error": "boom"}):
                with self.assertRaises(SystemExit) as cm:
                    self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(json.loads(baseline.read_text(encoding="utf-8")), original)


if __name__ == "__main__":
    unittest.main()
