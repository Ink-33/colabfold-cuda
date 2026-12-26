"""CPU-only checks for false matches using the synthetic native and JAX batch fixture."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from . import test_batch_parity as fixtures
else:
    import test_batch_parity as fixtures


class BatchIntegrityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mod = fixtures.load_mod()
        self.native, self.meta, self.tensors, self.jax = fixtures.make_matching_case(self.root)

    def compare(self, *args):
        fixtures.write_native(self.native, self.meta, self.tensors)
        dump = self.root / "dump.json"
        dump.write_text(json.dumps({"inputs": self.jax}), encoding="utf-8")
        return fixtures.run_cli(self.mod, self.native, dump, *args)

    def expect_difference(self, field, *args):
        code, output = self.compare(*args)
        self.assertEqual(code, 1, output)
        self.assertIn(field, output)
        self.assertNotIn("every compared field identical", output)

    def test_nan_tolerance_cannot_hide_displaced_atom(self):
        self.jax["ref_pos"]["data"][0] = 10.0
        self.expect_difference("--ref-pos-tol", "--ref-pos-tol=nan")

    def test_overflow_tolerance_cannot_hide_displaced_atom(self):
        self.jax["ref_pos"]["data"][0] = 10.0
        self.expect_difference("--ref-pos-tol", "--ref-pos-tol=1e999")

    def test_finite_tolerance_includes_boundary_only(self):
        self.jax["ref_pos"]["data"][0] = 0.25
        code, output = self.compare("--ref-pos-tol=0.25")
        self.assertEqual(code, 0, output)
        self.expect_difference("DIFF ref_pos:", "--ref-pos-tol=0.249")

    def test_msa_pool_depth_cannot_disagree_with_packed_rows(self):
        self.meta["batch.sequences"] = 2
        self.expect_difference("batch.sequences")

    def test_msa_depth_excludes_jax_padding_and_is_not_the_draw_cap(self):
        self.meta.update({"batch.sequences": 1, "batch.numMsa": 512})
        for field in ("msa", "deletion_matrix", "msa_mask"):
            self.jax[field]["shape"][0] += 1
            self.jax[field]["data"].extend([0, 0])
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def test_live_query_mask_tail_without_indices_cannot_disappear(self):
        mask = self.jax["tokens_to_queries:gather_mask"]
        mask["shape"] = [2, 32]
        mask["data"].extend([1] + [0] * 31)
        self.expect_difference("DIFF tokens_to_queries: shape")

    def test_matched_dead_query_padding_is_allowed(self):
        for suffix in ("gather_idxs", "gather_mask"):
            field = self.jax["tokens_to_queries:" + suffix]
            field["shape"] = [2, 32]
            field["data"].extend([0] * 32)
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def set_padded_template(self, repeat):
        self.meta.update({"template.passes": 2, "template.0.repeat": 1, "template.1.repeat": repeat})
        self.jax["template_aatype"]["data"][2:] = [0] * 6

    def test_missing_repeated_template_cannot_be_replaced_with_zeros(self):
        self.set_padded_template(3)
        self.expect_difference("template.1.aatype")

    def test_positive_fraction_cannot_disable_a_missing_template(self):
        self.set_padded_template(0.5)
        self.expect_difference("template.1.repeat")

    def test_negative_fraction_cannot_disable_a_missing_template(self):
        self.set_padded_template(-0.5)
        self.expect_difference("template.1.repeat")

    def test_nonfinite_repeat_on_missing_template(self):
        for repeat in (float("nan"), float("inf"), -float("inf")):
            self.set_padded_template(repeat)
            self.expect_difference("template.1.repeat")

    def test_fractional_repeat_with_a_real_tensor_cannot_be_truncated(self):
        self.meta["template.0.repeat"] = 4.5
        self.expect_difference("template.0.repeat")

    def test_fractional_pass_count_cannot_be_truncated(self):
        self.meta["template.passes"] = 1.5
        self.expect_difference("template.passes")

    def test_fractional_slot_count_cannot_be_truncated(self):
        self.meta["template.templates"] = 4.5
        self.expect_difference("template.templates")

    def test_real_repeated_zero_template_is_valid(self):
        self.set_padded_template(3)
        self.tensors["template.1.aatype"] = ("i", np.zeros(2, dtype=np.int32))
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def test_zero_repeat_does_not_require_an_active_template(self):
        self.meta.update({"template.passes": 2, "template.1.repeat": 0})
        code, output = self.compare()
        self.assertEqual(code, 0, output)

    def test_padding_without_declared_passes_remains_valid(self):
        self.meta["template.0.repeat"] = 1
        del self.meta["template.passes"]
        self.jax["template_aatype"]["data"][2:] = [0] * 6
        code, output = self.compare()
        self.assertEqual(code, 0, output)


if __name__ == "__main__":
    unittest.main()
