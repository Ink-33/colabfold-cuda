"""Pure-CPU unit tests for bench/foldbench/{subset,msa,run}.py."""
import csv
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class FoldBenchHarnessTests(unittest.TestCase):
    def test_subset_small_pool_not_starved_and_rejects_negative_or_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = tmp / "manifest.csv"
            with open(manifest, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["pdb_id", "tokens", "tasks"])
                w.writeheader()
                w.writerow({"pdb_id": "1abc", "tokens": "120", "tasks": "monomer_protein"})
            out = tmp / "subset.txt"

            # Pool of size 1 with --scale=0.05 (want=1): leading quartiles are empty, must still pick 1abc.
            r = subprocess.run(
                [sys.executable, str(HERE / "subset.py"), str(manifest), f"--out={out}", "--scale=0.05"],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(out.read_text(encoding="utf-8").strip().splitlines(), ["1abc"])

            # Negative scale must fail non-zero without clobbering out.
            r_neg = subprocess.run(
                [sys.executable, str(HERE / "subset.py"), str(manifest), f"--out={out}", "--scale=-1"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r_neg.returncode, 0)
            self.assertEqual(out.read_text(encoding="utf-8").strip().splitlines(), ["1abc"])

            # Empty match must exit non-zero without clobbering existing out.
            within = tmp / "empty.txt"
            within.write_text("9zzz\n", encoding="utf-8")
            r_empty = subprocess.run(
                [sys.executable, str(HERE / "subset.py"), str(manifest), f"--out={out}", f"--within={within}"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(r_empty.returncode, 0)
            self.assertEqual(out.read_text(encoding="utf-8").strip().splitlines(), ["1abc"])

    def test_msa_cleans_partial_output_and_handles_lowercase_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "jobs").mkdir()
            (tmp / "jobs" / "1abc.json").write_text(
                json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "acde"}}]}),
                encoding="utf-8",
            )
            subset = tmp / "subset.txt"
            subset.write_text("1abc\n", encoding="utf-8")

            # Fake msa-search that writes partial corrupt file and exits 1 with error on stdout only.
            bad_search = tmp / "bad_search.py"
            bad_search.write_text(
                "import sys\nopen(sys.argv[1], 'w').write('{corrupt')\nprint('server overloaded')\nsys.exit(1)\n",
                encoding="utf-8",
            )
            bad_wrapper = tmp / "bad_search.sh"
            bad_wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {bad_search} \"$@\"\n", encoding="utf-8")
            bad_wrapper.chmod(bad_wrapper.stat().st_mode | stat.S_IXUSR)

            r1 = subprocess.run(
                [sys.executable, str(HERE / "msa.py"), f"--data={tmp}", f"--subset={subset}",
                 f"--msa-search={bad_wrapper}"],
                capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 1)
            self.assertIn("server overloaded", r1.stdout)
            self.assertFalse((tmp / "msa" / "1abc.json").exists())

            # Now succeed with lowercase sequence in msa-search output.
            good_search = tmp / "good_search.py"
            good_search.write_text(
                "import json, sys\n"
                "json.dump({'sequences': [{'protein': {'sequence': 'acde', 'unpairedMsa': '>q\\nACDE\\n', 'pairedMsa': ''}}]}, open(sys.argv[1], 'w'))\n",
                encoding="utf-8",
            )
            good_wrapper = tmp / "good_search.sh"
            good_wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {good_search} \"$@\"\n", encoding="utf-8")
            good_wrapper.chmod(good_wrapper.stat().st_mode | stat.S_IXUSR)

            r2 = subprocess.run(
                [sys.executable, str(HERE / "msa.py"), f"--data={tmp}", f"--subset={subset}",
                 f"--msa-search={good_wrapper}"],
                capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            out_job = json.loads((tmp / "inputs" / "1abc.json").read_text(encoding="utf-8"))
            self.assertEqual(out_job["sequences"][0]["protein"]["unpairedMsa"], ">q\nACDE\n")

    def test_run_cleans_stale_sample_files_and_handles_missing_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "data"
            run_dir = tmp / "run"
            (data / "inputs").mkdir(parents=True)
            (data / "inputs" / "1abc.json").write_text("{}", encoding="utf-8")
            with open(data / "manifest.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["pdb_id", "tokens", "tasks"])
                w.writeheader()
                w.writerow({"pdb_id": "1abc", "tokens": "100", "tasks": "monomer_protein"})
            subset = tmp / "subset.txt"
            subset.write_text("1abc\n", encoding="utf-8")

            # Pre-seed stale sample outputs alongside failed status.
            pred_dir = run_dir / "pred" / "1abc"
            pred_dir.mkdir(parents=True)
            stale_sample = pred_dir / "1abc_seed42_sample0.cif"
            stale_conf = pred_dir / "1abc_seed42_sample0_confidences.json"
            stale_sample.write_text("stale", encoding="utf-8")
            stale_conf.write_text("stale", encoding="utf-8")

            # Fake cf-af3 outside any git repo that only writes 1abc.cif.
            fake_bin = tmp / "fake_af3.sh"
            fake_py = tmp / "fake_af3.py"
            fake_py.write_text(
                "import sys\n"
                "out = [a.split('=', 1)[1] for a in sys.argv if a.startswith('--out=')][0]\n"
                "open(out, 'w').write('data_1abc\\n')\n",
                encoding="utf-8",
            )
            fake_bin.write_text(f"#!/bin/sh\nexec {sys.executable} {fake_py} \"$@\"\n", encoding="utf-8")
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

            r = subprocess.run(
                [sys.executable, str(HERE / "run.py"), f"--data={data}", f"--subset={subset}",
                 "--model=af3", f"--run={run_dir}", f"--binary={fake_bin}"],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertFalse(stale_sample.exists())
            self.assertFalse(stale_conf.exists())
            meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertIsNone(meta["commit"])
            self.assertIsNone(meta["dirty"])


if __name__ == "__main__":
    unittest.main()
