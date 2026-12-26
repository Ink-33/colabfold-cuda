"""CPU-only walk checks using synthetic output from the C++ dump step."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


SMALL_META = """m meta/msaFeatures 0
m meta/loops 3
m meta/samplerSteps 15
m meta/lmDropout 0
m f/confidence/distanceEmbedding#0 128
"""
BIND = "b f/embed src 0 4"


def unit_view(rank):
    axes = " 1" * rank
    return f"p f/embed 1 v {rank}{axes} 0{axes} src 0{axes}"


def released_walks(body=BIND, *, fast_body=None, loops=20):
    chunks = []
    for tag in ("esmfold2", "esmfold2_fast", "esmfold2_1", "esmfold2_1_fast"):
        v21 = "_1" in tag
        chunks += [f"=== {tag} ===", f"m meta/loops {loops if v21 else 3}",
                   f"m meta/samplerSteps {68 if v21 else 14}", "m meta/blocks 48",
                   "m f/embed#0 4"]
        if tag == "esmfold2_1_fast" and fast_body is not None:
            chunks.append(fast_body)
        elif body:
            chunks.append(body)
    return "\n".join(chunks) + "\n"


class WalkValidationTests(unittest.TestCase):
    def run_gate(self, script, dump, optimize=0):
        # Compile the Python gate with the requested assertion policy, including
        # the top-level checks in check_small_walk. Only the compiler and dump
        # processes are mocked.
        path = Path(__file__).with_name(script)
        code = compile(path.read_bytes(), str(path), "exec", optimize=optimize)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            shapes = Path(tmp) / "shapes.json"
            shapes.write_text(json.dumps({"shapes": {
                "esmfold2_lm600m": {"src": [2, 2]}, "esmfold2_lm300m": {"src": [2, 2]},
            }}))
            with mock.patch.object(sys, "argv", [str(path), str(shapes)]), \
                    mock.patch.object(subprocess, "run"), \
                    mock.patch.object(subprocess, "check_output", return_value=dump), \
                    contextlib.redirect_stdout(output):
                exec(code, {"__file__": str(path), "__name__": "__main__"})
        return json.loads(output.getvalue())

    def small(self, line, optimize=0):
        return self.run_gate("check_small_walk.py", SMALL_META + line, optimize)

    def released(self, dump, optimize=0):
        return self.run_gate("check_esmfold2_1_walk.py", dump, optimize)

    def test_valid_reversed_view_and_schema(self):
        view = "p f/embed 4 v 2 2 2 0 2 1 src 2 -2 1"
        expected = [dict(model=model, tensors=1, walk_lines=6, all_source_and_view_bounds_valid=True)
                    for model in ("esmfold2_lm600m", "esmfold2_lm300m")]
        for opt in (0, 1):
            self.assertEqual(self.small(view, opt), expected)

    def test_small_optimized_rejects_overrun(self):
        with self.assertRaises(AssertionError):
            self.small("b f/embed src 1 4", optimize=1)

    def test_small_optimized_rejects_wrong_dropout(self):
        dump = SMALL_META.replace("meta/lmDropout 0", "meta/lmDropout 0.25") + BIND
        with self.assertRaisesRegex(AssertionError, "expected meta/lmDropout == 0"):
            self.run_gate("check_small_walk.py", dump, optimize=1)

    def test_missing_final_stride_cannot_drop_an_axis(self):
        with self.assertRaises(AssertionError):
            self.small("p f/embed 4 v 2 2 2 0 2 1 src 0 2")

    def test_missing_stride_on_second_operand(self):
        with self.assertRaises(AssertionError):
            self.small("p f/embed 4 x 2 2 2 0 2 1 src 0 2 1 src 0 2")

    def test_negative_dimension_cannot_look_like_reversed_view(self):
        with self.assertRaises(AssertionError):
            self.small("p f/embed 4 v 1 -1 2 1 src 2 1")

    def test_zero_rank_view_is_rejected(self):
        for opt in (0, 1, 2):
            with self.assertRaises(AssertionError):
                self.small(unit_view(0), opt)

    def test_rank_seven_view_is_rejected(self):
        for opt in (0, 1, 2):
            with self.assertRaises(AssertionError):
                self.small(unit_view(7), opt)

    def test_loader_rank_limits_are_inclusive(self):
        for rank in (1, 6):
            for opt in (0, 1, 2):
                reports = self.small(unit_view(rank), opt)
                self.assertEqual(len(reports), 2)
                for report in reports:
                    self.assertTrue(report["all_source_and_view_bounds_valid"])

    def test_small_metadata_alone_cannot_certify_bounds(self):
        with self.assertRaises(AssertionError):
            self.small("")

    def test_released_valid_pairs_and_schema(self):
        expected = [dict(model=model, meta_loops=20, default_passes=21, meta_sampler_steps=68,
                         walk_lines=5, tensor_lines_identical_to_2_0=True)
                    for model in ("esmfold2_1", "esmfold2_1_fast")]
        for opt in (0, 1):
            self.assertEqual(self.released(released_walks(), opt), expected)

    def test_released_optimized_rejects_stale_loops(self):
        with self.assertRaises(AssertionError):
            self.released(released_walks(loops=3), optimize=1)

    def test_released_optimized_rejects_fast_tensor_drift(self):
        dump = released_walks(fast_body="b f/embed src 0 3")
        with self.assertRaisesRegex(AssertionError, "tensor walk diverged"):
            self.released(dump, optimize=1)

    def test_released_shape_metadata_alone_cannot_certify_parity(self):
        with self.assertRaises(AssertionError):
            self.released(released_walks(body=""))


if __name__ == "__main__":
    unittest.main()
