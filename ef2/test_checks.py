"""Pure-CPU unit tests for ef2/check_parking.py and ef2/check_inference.py."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_inference
import check_parking


class Ef2ChecksTests(unittest.TestCase):
    def test_parking_run_isolates_per_call_outputs(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            calls = [0]

            def fake_run(cmd, cwd, **kwargs):
                calls[0] += 1
                if calls[0] == 1:
                    for i in range(3):
                        for suf in (".pdb", "_confidences.json", "_summary_confidences.json"):
                            (cwd / f"fold{i}{suf}").write_text(f"batch-{i}")
                    return subprocess.CompletedProcess(cmd, 0, "ok\n", "")
                # Missing outputs on the second call must fail instead of reading stale files from call 1.
                return subprocess.CompletedProcess(cmd, 0, "tower parked off the device\ntower back on the device\n", "")

            with mock.patch.object(check_parking.subprocess, "run", side_effect=fake_run):
                check_parking.run(work, [68, 725, 737], [])
                with self.assertRaises(FileNotFoundError):
                    check_parking.run(work, [68, 1850, 737], [], parking=True)

    def test_batch_rejects_nan_confidence_arrays(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)

            def fake_run(cwd, *args, **kwargs):
                np.save(cwd / "first_pair_chains_iptm.npy", np.full((2, 2), np.nan, dtype=np.float32))
                np.save(cwd / "second_pair_chains_iptm.npy", np.full((1, 1), np.nan, dtype=np.float32))
                np.save(cwd / "second_iptm.npy", np.float32(0.0))
                np.save(cwd / "second_ptm.npy", np.float32(np.nan))

            with mock.patch.object(check_inference, "run", side_effect=fake_run):
                with self.assertRaises(AssertionError):
                    check_inference.batch(work)

    def test_resident_rejects_matching_nan_arrays(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)

            def fake_run(cwd, *args, **kwargs):
                out = Path([a.split("=", 1)[1] for a in args if a.startswith("--out=")][0])
                out.write_text(out.stem)
                if out.stem == "masked":
                    for k in range(6):
                        np.save(cwd / f"masked_{k}.npy", np.array([np.nan], dtype=np.float32))

            def fake_served(port, server, cases, root):
                sdir = Path(root) / "served-ef2"
                sdir.mkdir(parents=True, exist_ok=True)
                for k in range(6):
                    np.save(sdir / f"masked-1_{k}.npy", np.array([np.nan], dtype=np.float32))
                return []

            with mock.patch.object(check_inference, "weights", return_value=("t", "e")), \
                    mock.patch.object(check_inference, "run", side_effect=fake_run), \
                    mock.patch.object(check_inference, "served", side_effect=fake_served):
                with self.assertRaises(AssertionError):
                    check_inference.resident(work)

    def test_arrays_rejects_nan_dropout_logits(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            n = len(check_inference.SEQ)

            def fake_run(cwd, *args, **kwargs):
                out = [a.split("=", 1)[1] for a in args if a.startswith("--out=")][0]
                if out == "plain/export.cif":
                    for suf in (".cif", "_confidences.json", "_summary_confidences.json"):
                        (cwd / ("plain/export" + suf)).write_text("{}")
                elif out == "export.cif":
                    for suf in (".cif", "_confidences.json", "_summary_confidences.json"):
                        (cwd / ("export" + suf)).write_text("{}")
                    np.save(cwd / "export_distogram_logits.npy", np.zeros((n, n, 128), dtype=np.float32))
                elif out == "drop.cif":
                    np.save(cwd / "drop_distogram_logits.npy", np.full((n, n, 128), np.nan, dtype=np.float32))

            with mock.patch.object(check_inference, "run", side_effect=fake_run):
                with self.assertRaises(AssertionError):
                    check_inference.arrays(work, 1)


if __name__ == "__main__":
    unittest.main()
