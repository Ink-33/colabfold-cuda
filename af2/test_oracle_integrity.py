"""CPU-only AF2 oracle regressions with synthetic tensors and native-format logs."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

if __package__:
    from . import oracle
    from .test_gate import load_gate
else:
    import oracle
    from test_gate import load_gate


class NativeDumpTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "model.idx"
        self.data = self.root / "model.bin"
        np.array([7, 11, 19], dtype=np.int32).tofile(self.data)

    def check_invalid(self, entry):
        self.index.write_text(entry + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "aatype"):
            oracle.read_native(self.root)

    def test_truncated_whole_words(self):
        self.check_invalid("i aatype 1 3")

    def test_negative_offset_cannot_read_from_end(self):
        self.check_invalid("i aatype -2 1")

    def test_negative_length_cannot_drop_last_word(self):
        self.check_invalid("i aatype 0 -1")

    def test_duplicate_cannot_replace_tensor(self):
        self.check_invalid("i aatype 0 2\ni aatype 2 1")

    def test_unknown_kind_cannot_reinterpret_bits(self):
        self.check_invalid("x aatype 0 3")

    def test_metadata_and_edge_slices(self):
        self.index.write_text(
            "\nm meta/model model_1_ptm\nm meta/tokens 2\ni aatype 1 2\nt empty 3 0\n",
            encoding="utf-8",
        )
        got = oracle.read_native(self.root)
        self.assertEqual(got["meta/model"], "model_1_ptm")
        self.assertEqual(got["meta/tokens"], 2)
        np.testing.assert_array_equal(got["aatype"], [11, 19])
        self.assertEqual(got["empty"].size, 0)

    def test_failed_export_preserves_the_published_pair(self):
        oracle.write_native(self.root, {"o/full/pair": [1, 2]})
        before = self.index.read_bytes(), self.data.read_bytes()
        # Same byte count as the old tensor. Its index would still look valid.
        with self.assertRaises((ValueError, TypeError)):
            oracle.write_native(self.root, {"o/embed/pair": [8, 9], "o/full/pair": ["bad"]})
        self.assertEqual((self.index.read_bytes(), self.data.read_bytes()), before)
        np.testing.assert_array_equal(oracle.read_native(self.root)["o/full/pair"], [1, 2])

    def check_interrupted_backup(self, source):
        oracle.write_native(self.root, {"old": [1, 2]})
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        replace = Path.replace

        def interrupt(src, dest):
            if dest == self.index:
                self.assertTrue(self.data.is_file())
                self.assertEqual(self.data.read_bytes(), before["model.bin"])
            result = replace(src, dest)
            if src == source:  # The rename succeeded but its caller never saw a return.
                raise KeyboardInterrupt
            return result

        with mock.patch.object(Path, "replace", interrupt), self.assertRaises(KeyboardInterrupt):
            oracle.write_native(self.root, {"new": [8, 9]})
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)
        np.testing.assert_array_equal(oracle.read_native(self.root)["old"], [1, 2])

    def test_interrupt_after_index_backup(self):
        self.check_interrupted_backup(self.index)

    def test_interrupt_after_binary_backup(self):
        self.check_interrupted_backup(self.data)

    def test_failed_binary_publish_and_restore_keep_the_previous_pair(self):
        oracle.write_native(self.root, {"old": [1, 2]})
        before = self.index.read_bytes(), self.data.read_bytes()
        replace = Path.replace
        attempts = []

        def block_binary(src, dest):
            if dest == self.data:
                attempts.append(src)
                raise OSError("binary destination unavailable")
            return replace(src, dest)

        with mock.patch.object(Path, "replace", block_binary), self.assertRaises(OSError) as error:
            oracle.write_native(self.root, {"new": [8, 9]})
        self.assertEqual(len(attempts), 2)
        self.assertFalse(self.index.exists())
        self.assertFalse(self.data.exists())
        backup = attempts[-1].parent
        self.assertTrue(backup.is_dir())
        self.assertEqual(list(self.root.iterdir()), [backup])
        self.assertIn(str(backup), str(error.exception))
        self.assertEqual(((backup / "model.idx").read_bytes(), (backup / "model.bin").read_bytes()), before)
        np.testing.assert_array_equal(oracle.read_native(backup)["old"], [1, 2])

    def test_blocked_index_restores_old_binary(self):
        self.index.mkdir()
        before = self.data.read_bytes()
        with self.assertRaises(OSError):
            oracle.write_native(self.root, {"new": [0.5]})
        self.assertEqual(self.data.read_bytes(), before)

    def test_blocked_first_index_leaves_no_unindexed_binary(self):
        dest = self.root / "fresh"
        (dest / "model.idx").mkdir(parents=True)
        with self.assertRaises(OSError):
            oracle.write_native(dest, {"new": [0.5]})
        self.assertFalse((dest / "model.bin").exists())

    def test_successful_replacement_keeps_format_and_sibling_files(self):
        marker = self.root / "other"
        marker.write_bytes(b"keep")
        oracle.write_native(self.root, {"old": [1]})
        oracle.write_native(self.root, {"first": np.arange(6).reshape(2, 3)[:, ::2], "last": [0.5]})
        self.assertEqual(self.index.read_text(), "t first 0 4\nt last 4 1\n")
        self.assertEqual(self.data.read_bytes(), np.array([0, 2, 3, 5, 0.5], np.float32).tobytes())
        self.assertEqual(marker.read_bytes(), b"keep")
        self.assertEqual(set(self.root.iterdir()), {self.data, self.index, marker})


def pass_log(i, pair="2.000e-06", atoms="3.000e-06"):
    return (f"pass {i}:\n  pair                         relRMS {pair}\n"
            f"  atom37 positions             relRMS {atoms}\n")


class PassLogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(sys, "path", sys.path.copy()):
            self.gate = load_gate()
        self.gate.TMP = tmp.name

    def run_log(self, text, passes=2):
        child = subprocess.CompletedProcess(["cf-af2"], 0, text, "")
        with mock.patch.object(self.gate.subprocess, "run", return_value=child):
            return self.gate.run_oracle("data-x", passes, "weights", fast=False, per_pass=True)

    def test_nan_duplicate_cannot_disappear_before_valid_row(self):
        got, err = self.run_log(pass_log(0) + pass_log(1, pair="nan") + pass_log(1))
        self.assertIsNone(got)
        self.assertIsNotNone(err)

    def test_extra_pass_with_missing_atoms_cannot_disappear(self):
        got, err = self.run_log(pass_log(0) + pass_log(1) + "pass 2:\n  pair  relRMS 1e-6\n")
        self.assertIsNone(got)
        self.assertIsNotNone(err)

    def test_rejects_missing_and_nonfinite_values(self):
        for text in (pass_log(0), pass_log(0) + pass_log(1, atoms="inf"),
                     pass_log(0) + pass_log(1, pair="1e999")):
            with self.subTest(text=text):
                got, err = self.run_log(text)
                self.assertIsNone(got)
                self.assertIsNotNone(err)

    def test_maxima_are_independent_and_tap_preamble_is_not_a_pass(self):
        prefix = "pass 0 against the reference:\n  evoformer pair  (no oracle o/full/pair)\n"
        self.assertEqual(self.run_log(prefix + pass_log(0, pair="5e-6") + pass_log(1, atoms="7e-6")),
                         ((7e-6, 5e-6, None), None))
        self.assertEqual(self.run_log(prefix + pass_log(0), passes=1), ((3e-6, 2e-6, None), None))


if __name__ == "__main__":
    unittest.main()
