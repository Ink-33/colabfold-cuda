"""Pure-CPU end-to-end tests for bench/foldbench/score.py (relative --ost, stale artifacts, DOCKQ lddt)."""
import csv
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCORE_PY = Path(__file__).resolve().with_name("score.py")


def _write_biotite_stub(stub_dir: Path):
    pkg = stub_dir / "biotite" / "structure" / "io"
    pkg.mkdir(parents=True, exist_ok=True)
    for p in (stub_dir / "biotite", stub_dir / "biotite" / "structure", pkg):
        (p / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "pdbx.py").write_text(
        """
class _Arr:
    def __init__(self, vals):
        self._vals = list(vals)
    def tolist(self):
        return list(self._vals)
    def __len__(self):
        return len(self._vals)

class CIFData:
    def __init__(self, vals):
        self.vals = list(vals)

class CIFColumn:
    def __init__(self, data):
        self.data = data
    def as_array(self):
        return _Arr(self.data.vals)
    def __len__(self):
        return len(self.data.vals)

class CIFCategory(dict):
    pass

class CIFFile:
    def __init__(self, text):
        self.text = text
        self.block = {
            "atom_site": {
                "group_PDB": CIFColumn(CIFData(["ATOM"])),
                "label_entity_id": CIFColumn(CIFData(["1"])),
            }
        }
    @classmethod
    def read(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(f.read())
    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("POST:" + self.text)
""",
        encoding="utf-8",
    )


def _make_ost_python(ost_dir: Path):
    """Create a tiny wrapper named 'python' (or 'python.exe' shim via sys.executable) for --ost."""
    ost_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # On Windows, copy/symlink isn't needed if we run a .bat? subprocess.run([os.path.join(ost, "python"), ...])
        # resolves python.exe on Windows; use a hardlink/copy of sys.executable only when needed, or skip on win.
        return None
    py = ost_dir / "python"
    py.write_text(f"#!/bin/sh\nexec {sys.executable!r} \"$@\"\n", encoding="utf-8")
    py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return py


class ScorePyTest(unittest.TestCase):
    def _build_layout(self, root: Path, eval_body: str, tasks_data: dict, pred_text="V1"):
        stub = root / "stubs"
        _write_biotite_stub(stub)
        fb = root / "fb"
        (fb / "targets").mkdir(parents=True)
        for t in ("interface_protein_protein", "interface_antibody_antigen", "interface_protein_ligand",
                  "interface_protein_peptide", "interface_protein_dna", "interface_protein_rna",
                  "monomer_protein", "monomer_dna", "monomer_rna"):
            rows = tasks_data.get(t, [])
            fields = list(rows[0].keys()) if rows else ["pdb_id", "chain_id"]
            with (fb / "targets" / f"{t}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
        (fb / "evaluate.py").write_text(eval_body, encoding="utf-8")
        (fb / "task_score_summary.py").write_text(
            "import argparse, pathlib\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--output_path', required=True)\n"
            "ap.add_argument('--targets', nargs='+', required=True)\n"
            "args, _ = ap.parse_known_args()\n"
            "pathlib.Path(args.output_path).write_text(','.join(args.targets) + '\\n', encoding='utf-8')\n",
            encoding="utf-8",
        )
        truth = root / "truth"
        truth.mkdir()
        subset = root / "subset.txt"
        subset.write_text("T1\n", encoding="utf-8")
        run = root / "run"
        pdir = run / "pred" / "T1"
        pdir.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"subset": str(subset)}), encoding="utf-8")
        (pdir / "T1_sample0.cif").write_text(pred_text, encoding="utf-8")
        with (pdir / "T1_ranking_scores.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["seed", "sample", "ranking_score"])
            w.writeheader()
            w.writerow({"seed": "42", "sample": "0", "ranking_score": "0.9"})
        return stub, fb, truth, run

    def test_relative_ost_and_stale_post_and_raw_cleanup(self):
        if os.name == "nt":
            self.skipTest("POSIX sh wrapper required for --ost/python")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ost_dir = root / "ost" / "bin"
            _make_ost_python(ost_dir)
            eval_body = (
                "import argparse, csv, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--evaluation_dir', required=True)\n"
                "ap.add_argument('--algorithm_name', required=True)\n"
                "ap.add_argument('--targets', nargs='+', required=True)\n"
                "args, _ = ap.parse_known_args()\n"
                "raw = pathlib.Path(args.evaluation_dir) / args.algorithm_name / 'raw'\n"
                "raw.mkdir(parents=True, exist_ok=True)\n"
                "if 'monomer_protein' in args.targets:\n"
                "    with (raw / 'monomer_protein_ost.csv').open('w', newline='') as f:\n"
                "        w = csv.DictWriter(f, fieldnames=['pdb_id', 'chain_id', 'lddt'])\n"
                "        w.writeheader(); w.writerow({'pdb_id': 'T1', 'chain_id': 'A', 'lddt': '0.85'})\n"
            )
            stub, fb, truth, run = self._build_layout(
                root, eval_body,
                {"monomer_protein": [{"pdb_id": "T1", "chain_id": "A"}]},
                pred_text="V1",
            )
            # Pre-seed a stale raw table for another task to ensure it is deleted before evaluate.py runs.
            stale_raw = run / "eval" / "run" / "raw" / "monomer_dna_ost.csv"
            stale_raw.parent.mkdir(parents=True, exist_ok=True)
            stale_raw.write_text("pdb_id,chain_id,lddt\nT1,A,0.99\n", encoding="utf-8")

            env = {**os.environ, "PYTHONPATH": str(stub)}
            # Pass relative --ost path from cwd=root.
            r1 = subprocess.run(
                [sys.executable, str(SCORE_PY), "--run", "run", "--foldbench", "fb", "--truth", "truth",
                 "--ost", "ost/bin"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            self.assertFalse(stale_raw.exists(), "stale raw CSV was not cleaned")
            post_cif = run / "eval" / "post" / "T1_seed42_sample0.cif"
            self.assertEqual(post_cif.read_text(encoding="utf-8"), "POST:V1")

            # Overwrite prediction with newer mtime and verify eval/post is regenerated.
            pred_cif = run / "pred" / "T1" / "T1_sample0.cif"
            time.sleep(0.05)
            pred_cif.write_text("V2", encoding="utf-8")
            os.utime(pred_cif, (time.time() + 5, time.time() + 5))
            r2 = subprocess.run(
                [sys.executable, str(SCORE_PY), "--run", "run", "--foldbench", "fb", "--truth", "truth",
                 "--ost", "ost/bin"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertEqual(post_cif.read_text(encoding="utf-8"), "POST:V2")

    def test_dockq_task_requires_finite_ost_lddt(self):
        if os.name == "nt":
            self.skipTest("POSIX sh wrapper required for --ost/python")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ost_dir = root / "ost" / "bin"
            _make_ost_python(ost_dir)
            eval_body = (
                "import argparse, csv, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--evaluation_dir', required=True)\n"
                "ap.add_argument('--algorithm_name', required=True)\n"
                "args, _ = ap.parse_known_args()\n"
                "raw = pathlib.Path(args.evaluation_dir) / args.algorithm_name / 'raw'\n"
                "raw.mkdir(parents=True, exist_ok=True)\n"
                "with (raw / 'interface_protein_dna_dockqv2.csv').open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=['pdb_id', 'interface_chain_id_1', 'interface_chain_id_2', 'dockq_score'])\n"
                "    w.writeheader(); w.writerow({'pdb_id': 'T1', 'interface_chain_id_1': 'A', 'interface_chain_id_2': 'B', 'dockq_score': '0.5'})\n"
                "with (raw / 'interface_protein_dna_ost.csv').open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=['pdb_id', 'interface_chain_id_1', 'interface_chain_id_2', 'lddt'])\n"
                "    w.writeheader(); w.writerow({'pdb_id': 'T1', 'interface_chain_id_1': 'A', 'interface_chain_id_2': 'B', 'lddt': 'nan'})\n"
            )
            stub, fb, truth, run = self._build_layout(
                root, eval_body,
                {"interface_protein_dna": [{"pdb_id": "T1", "interface_chain_id_1": "A", "interface_chain_id_2": "B"}]},
            )
            env = {**os.environ, "PYTHONPATH": str(stub)}
            r = subprocess.run(
                [sys.executable, str(SCORE_PY), "--run", str(run), "--foldbench", str(fb),
                 "--truth", str(truth), "--ost", str(ost_dir)],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("no task has a scored target", r.stderr)


if __name__ == "__main__":
    unittest.main()
