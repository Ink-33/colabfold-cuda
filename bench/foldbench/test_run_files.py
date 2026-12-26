"""Regression cases for file selection and report publication."""
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

if __package__:
    from . import run, test_prepare, test_score
else:
    import run
    import test_prepare
    import test_score


class RunFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_prepare_reads_only_the_named_target_directory(self):
        stub = self.root / "stub"
        test_prepare._write_af3_stub(stub)
        src = self.root / "data[1]"
        out = self.root / "out"
        for directory, target in ((src, "T1"), (self.root / "data1", "T2")):
            tables = directory / "targets"
            tables.mkdir(parents=True)
            (tables / "monomer_protein.csv").write_text(f"pdb_id\n{target}\n")
            (self.root / f"{target}.cif").write_text("ABC\n")
        result = subprocess.run(
            [sys.executable, test_prepare.PREPARE_PY, "--foldbench", src, "--truth", self.root, "--out", out],
            env={**os.environ, "PYTHONPATH": str(stub)}, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with (out / "manifest.csv").open() as f:
            self.assertEqual([row["pdb_id"] for row in csv.DictReader(f)], ["T1"])

    def test_retry_cannot_pass_on_a_stale_file_or_delete_another_run(self):
        selected = self.root / "run[1]"
        neighbor = self.root / "run1"
        for directory in (selected, neighbor):
            pred = directory / "pred" / "T1"
            pred.mkdir(parents=True)
            (pred / "T1.cif").write_text("previous")
            (pred / "T1_seed1_sample0.cif").write_text("sample")
        status = selected / "status.csv"
        status.write_text("pdb_id,exit,seconds,tokens\nT1,1,1,10\n")
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\n")
        subset = self.root / "subset.txt"
        subset.write_text("T1\n")
        args = [f"--data={self.root}", f"--run={selected}", f"--subset={subset}", "--model=x"]
        with mock.patch.object(run, "_sh", return_value=None), \
             mock.patch.object(run.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")), \
             mock.patch("sys.stdout", new=io.StringIO()), self.assertRaises(SystemExit) as exc:
            run.main(args)
        with status.open() as f:
            code = next(csv.DictReader(f))["exit"]

        def outputs(directory):
            return {p.name: p.read_text() for p in (directory / "pred" / "T1").glob("*.cif")}

        self.assertEqual(
            (exc.exception.code, code, outputs(selected), outputs(neighbor)),
            (1, "empty", {}, {"T1.cif": "previous", "T1_seed1_sample0.cif": "sample"}),
        )

    def test_cleanup_treats_the_target_as_literal_but_expands_sample_patterns(self):
        selected = self.root / "T[1]_sample0.cif"
        other = self.root / "T1_sample0.cif"
        selected.write_text("old")
        other.write_text("keep")
        run.clear_stale_outputs(str(self.root), "T[1]")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [other.name])

    def check_summary(self, body, success):
        evaluate = (
            "import pathlib, sys\n"
            "raw = pathlib.Path(sys.argv[sys.argv.index('--evaluation_dir')+1]) / 'run' / 'raw'\n"
            "raw.mkdir(parents=True)\n"
            "(raw / 'monomer_protein_ost.csv').write_text('pdb_id,chain_id,lddt\\nT1,A,0.8\\n')\n"
        )
        stub, fb, truth, directory = test_score.ScorePyTest()._build_layout(
            self.root, evaluate, {"monomer_protein": [{"pdb_id": "T1", "chain_id": "A"}]},
        )
        (fb / "task_score_summary.py").write_text(
            "import pathlib, sys\nout = pathlib.Path(sys.argv[sys.argv.index('--output_path')+1])\n" + body
        )
        summary = directory / "summary.csv"
        summary.write_text("previous\n")
        envdir = self.root / "bin"
        if test_score._make_ost_python(envdir) is None:
            self.skipTest("requires an executable wrapper")
        result = subprocess.run(
            [sys.executable, test_score.SCORE_PY, "--run", directory, "--foldbench", fb,
             "--truth", truth, "--ost", envdir],
            env={**os.environ, "PYTHONPATH": str(stub)}, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        self.assertNotIn("previous", result.stdout)
        self.assertEqual(summary.read_text(), "current\n" if success else "previous\n")
        self.assertEqual((directory / "coverage.csv").exists(), success)
        if success:
            self.assertIn("current", result.stdout)
        else:
            self.assertIn("task_score_summary.py", result.stderr)

    def test_success_without_a_new_summary_fails(self):
        self.check_summary("", False)

    def test_empty_summary_fails(self):
        self.check_summary("out.write_text('')", False)

    def test_blank_summary_fails(self):
        self.check_summary("out.write_text(' \\n')", False)

    def test_failed_summary_preserves_previous_report(self):
        self.check_summary("out.write_text('partial')\nsys.exit(7)", False)

    def test_new_summary_replaces_previous_report(self):
        self.check_summary("out.write_text('current\\n')", True)


if __name__ == "__main__":
    unittest.main()
