"""Pure-CPU end-to-end tests for bench/foldbench/prepare.py failure handling and atomic writes."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PREPARE_PY = Path(__file__).resolve().with_name("prepare.py")


def _write_af3_stub(stub_dir: Path):
    for rel in ("alphafold3", "alphafold3/common", "alphafold3/constants"):
        p = stub_dir / rel
        p.mkdir(parents=True, exist_ok=True)
        (p / "__init__.py").write_text("", encoding="utf-8")
    (stub_dir / "alphafold3" / "structure.py").write_text("", encoding="utf-8")
    (stub_dir / "alphafold3" / "constants" / "chemical_components.py").write_text(
        "class Ccd(dict): pass\n", encoding="utf-8"
    )
    (stub_dir / "alphafold3" / "common" / "folding_input.py").write_text(
        """
import json
class Input:
    def __init__(self, seq):
        self._seq = seq
    @classmethod
    def from_mmcif(cls, text, ccd):
        if "BAD" in text:
            raise ValueError("corrupt mmcif")
        return cls(text.strip())
    def to_json(self):
        return json.dumps({"sequences": [{"protein": {"id": ["A"], "sequence": self._seq}}]})
""",
        encoding="utf-8",
    )


class PreparePyTest(unittest.TestCase):
    def test_all_failed_prints_diagnostics_preserves_manifest_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stub = root / "stubs"
            _write_af3_stub(stub)
            fb = root / "fb"
            (fb / "targets").mkdir(parents=True)
            with (fb / "targets" / "monomer_protein.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["pdb_id"])
                w.writeheader()
                w.writerow({"pdb_id": "MISSING1"})
            truth = root / "truth"
            truth.mkdir()
            out = root / "out"
            out.mkdir()
            prior = out / "manifest.csv"
            prior.write_text("prior\n", encoding="utf-8")

            env = {**os.environ, "PYTHONPATH": str(stub)}
            r = subprocess.run(
                [sys.executable, str(PREPARE_PY), "--foldbench", str(fb), "--truth", str(truth), "--out", str(out)],
                env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("IndexError", r.stderr)
            self.assertIn("0 jobs written, 1 failed", r.stdout)
            self.assertIn("FAILED MISSING1", r.stdout)
            self.assertEqual(prior.read_text(encoding="utf-8"), "prior\n")

    def test_partial_failure_writes_valid_jobs_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stub = root / "stubs"
            _write_af3_stub(stub)
            fb = root / "fb"
            (fb / "targets").mkdir(parents=True)
            with (fb / "targets" / "monomer_protein.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["pdb_id"])
                w.writeheader()
                w.writerow({"pdb_id": "GOOD1"})
                w.writerow({"pdb_id": "BAD1"})
            truth = root / "truth"
            truth.mkdir()
            (truth / "GOOD1.cif").write_text("ACDEF\n", encoding="utf-8")
            (truth / "BAD1.cif").write_text("BAD\n", encoding="utf-8")
            out = root / "out"

            env = {**os.environ, "PYTHONPATH": str(stub)}
            r = subprocess.run(
                [sys.executable, str(PREPARE_PY), "--foldbench", str(fb), "--truth", str(truth), "--out", str(out)],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 1)
            self.assertIn("1 jobs written, 1 failed", r.stdout)
            self.assertIn("FAILED BAD1", r.stdout)
            job = json.loads((out / "jobs" / "GOOD1.json").read_text(encoding="utf-8"))
            self.assertEqual(job["name"], "GOOD1")
            self.assertTrue((out / "manifest.csv").is_file())


if __name__ == "__main__":
    unittest.main()
