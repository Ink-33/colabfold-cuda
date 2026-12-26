"""Pure-CPU unit tests for dev/tools/check-multigpu.py."""
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().with_name("check-multigpu.py")
SPEC = importlib.util.spec_from_file_location("check_multigpu", MOD_PATH)
cm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cm)


class CheckMultiGpuTest(unittest.TestCase):
    def test_empty_cuda_visible_devices_returns_zero(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False), \
             mock.patch.object(cm.subprocess, "run") as smi:
            self.assertEqual(cm.gpu_count(), 0)
            smi.assert_not_called()

    def test_fold_removes_stale_output_and_rejects_empty_file(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "5caj-1.pdb"
            out.write_text("STALE PDB\n", encoding="utf-8")
            args = types.SimpleNamespace(model="")
            with mock.patch.object(cm, "Peak") as peak_cls, \
                 mock.patch.object(cm.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=0, stdout="", stderr="")):
                peak_cls.return_value.__enter__.return_value = types.SimpleNamespace(peak={})
                res = cm.fold(args, 1, [], out)
            self.assertFalse(res["ok"])
            self.assertFalse(out.exists())

            # Empty (0-byte) output written by cf-af3 must also fail ok.
            def write_empty(cmd, **kw):
                out.write_bytes(b"")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(cm, "Peak") as peak_cls, \
                 mock.patch.object(cm.subprocess, "run", side_effect=write_empty):
                peak_cls.return_value.__enter__.return_value = types.SimpleNamespace(peak={})
                res2 = cm.fold(args, 1, [], out)
            self.assertFalse(res2["ok"])

    def test_rmsd_returns_none_on_nonzero_exit(self):
        with mock.patch.object(cm.subprocess, "run",
                               return_value=types.SimpleNamespace(returncode=1, stdout="CA RMSD 0.000\n", stderr="")):
            self.assertIsNone(cm.rmsd("a.pdb", "b.pdb", "A"))

    def test_main_rejects_zero_gpus_and_uses_distinct_paths_for_one_gpu(self):
        with mock.patch.object(sys, "argv", ["check-multigpu.py", "--skip-build", "--sizes="]), \
             mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            with self.assertRaises(SystemExit) as ctx:
                cm.main()
            self.assertNotEqual(ctx.exception.code, 0)

        # With --gpus=1, one and many must write to distinct files (not overwrite each other).
        with tempfile.TemporaryDirectory() as td:
            seen_outs = []

            def fake_fold(args, gpus, flags, out):
                seen_outs.append(Path(out).name)
                Path(out).write_text("ATOM\n", encoding="utf-8")
                return {"gpus": gpus, "ok": True, "wall_s": 0.1, "peak_mib": {}, "plddt": 90.0}

            with mock.patch.object(sys, "argv", ["check-multigpu.py", "--skip-build", "--gpus=1", "--sizes=",
                                                 f"--out={td}"]), \
                 mock.patch.object(cm, "fold", side_effect=fake_fold), \
                 mock.patch.object(cm, "rmsd", return_value=0.12), \
                 mock.patch.object(cm.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=0, stdout="GPU 0: Test\n", stderr="")):
                cm.main()
            self.assertEqual(seen_outs, ["5caj-1.pdb", "5caj-1b.pdb", "1tim-1.pdb", "1tim-1b.pdb"])

    def test_main_exits_nonzero_when_any_fold_fails(self):
        with tempfile.TemporaryDirectory() as td:
            def fail_fold(args, gpus, flags, out):
                return {"gpus": gpus, "ok": False, "wall_s": 0.1, "peak_mib": {}}

            with mock.patch.object(sys, "argv", ["check-multigpu.py", "--skip-build", "--gpus=2", "--sizes=",
                                                 f"--out={td}"]), \
                 mock.patch.object(cm, "fold", side_effect=fail_fold), \
                 mock.patch.object(cm.subprocess, "run",
                                   return_value=types.SimpleNamespace(returncode=0, stdout="GPU 0\nGPU 1\n", stderr="")):
                with self.assertRaises(SystemExit) as ctx:
                    cm.main()
                self.assertEqual(ctx.exception.code, 1)
                report = json.loads((Path(td) / "multigpu-report.json").read_text(encoding="utf-8"))
                self.assertEqual(len(report["correctness"]), 2)


if __name__ == "__main__":
    unittest.main()
