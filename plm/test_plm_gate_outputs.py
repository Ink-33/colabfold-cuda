"""CPU-only parity checks with synthetic embedding files and no model binaries."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location("plm_gate", Path(__file__).with_name("gate.py"))
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def embeddings(rows=2, width=960, dtype="<f4", last=0.0):
    header = repr({"descr": dtype, "fortran_order": False, "shape": (rows, width)}).encode()
    header += b" " * (-(11 + len(header)) % 64) + b"\n"
    prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
    return prefix + bytes(4 * (rows * width - 1)) + struct.pack("<f", last)


class PlmGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture = self.root / "fixtures" / "bioemu2" / "6mrr.json"
        fixture.parent.mkdir(parents=True)
        fixture.write_text(json.dumps({"sequences": [{"protein": {"sequence": "AC"}}]}))
        self.output = io.StringIO()

    def compare(self, folded, standalone=None, model="esmc-300m"):
        def write(cmd, *, check, cwd):
            if "--out=solo" in cmd:
                (cwd / "solo_embeddings.npy").write_bytes(folded if standalone is None else standalone)
            else:
                (cwd / "fold_plm_embeddings.npy").write_bytes(folded)

        with mock.patch.object(sys, "argv", ["gate.py", model]), mock.patch.object(gate, "ROOT", self.root), \
             mock.patch.object(gate.subprocess, "run", side_effect=write), contextlib.redirect_stdout(self.output):
            gate.main()

    def reject_matching(self, data):
        with self.assertRaises(AssertionError):
            self.compare(data)
        self.assertNotIn("PASS", self.output.getvalue())

    def test_empty_files(self):
        self.reject_matching(b"")

    def test_truncated_last_float(self):
        self.reject_matching(embeddings()[:-1])

    def test_trailing_bytes(self):
        self.reject_matching(embeddings() + b"\0\0\0\0")

    def test_same_size_wrong_residue_axis(self):
        self.reject_matching(embeddings(rows=960, width=2))

    def test_wrong_model_width(self):
        self.reject_matching(embeddings(width=1152))

    def test_wrong_dtype(self):
        self.reject_matching(embeddings(dtype="<i4"))

    def test_header_types_are_significant(self):
        self.reject_matching(embeddings().replace(b"False", b"0    "))
        self.reject_matching(embeddings().replace(b"(2, 960)", b"(2.,960)"))

    def test_nan_in_last_element(self):
        self.reject_matching(embeddings(last=float("nan")))

    def test_matching_infinities(self):
        for x in (float("inf"), -float("inf")):
            self.reject_matching(embeddings(last=x))

    def test_signed_zero_difference_still_fails_byte_comparison(self):
        with self.assertRaises(AssertionError):
            self.compare(embeddings(), embeddings(last=-0.0))
        self.assertNotIn("PASS", self.output.getvalue())

    def test_all_models_and_modes(self):
        for model, width in (("esmc-300m", 960), ("esmc-600m", 1152), ("esmc-6b", 2560), ("esm2-3b", 2560)):
            self.output = io.StringIO()
            self.compare(embeddings(width=width, last=-0.25), model=model)
            self.assertEqual(self.output.getvalue().splitlines(),
                             [f"PASS {model} --f32", f"PASS {model} --no-fp8", f"PASS {model}"])


if __name__ == "__main__":
    unittest.main()
