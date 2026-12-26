"""Pure-CPU unit tests for dev/tools/af3/batch_parity.py."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "batch_parity.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("af3_batch_parity_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_native(dirpath, meta, tensors):
    """Write a native model.idx + model.bin pair with strict LF."""
    idx_lines = []
    chunks = []
    off = 0
    for k, v in meta.items():
        idx_lines.append(f"m {k} {v}")
    for k, (kind, arr) in tensors.items():
        dt = np.float32 if kind == "t" else np.int32
        flat = np.asarray(arr, dtype=dt).ravel()
        words = flat.view("<u4")
        idx_lines.append(f"{kind} {k} {off} {words.size}")
        chunks.append(words)
        off += int(words.size)
    bin_arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<u4")
    (dirpath / "model.idx").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    bin_arr.tofile(dirpath / "model.bin")


def make_matching_case(root, T=2, dense=24, n_templates=4):
    """Build a minimal identical native dir + JAX dump json."""
    ndir = root / "native"
    ndir.mkdir(parents=True, exist_ok=True)

    aatype = np.array([1, 2][:T], dtype=np.int32)
    asym = np.zeros(T, dtype=np.int32)
    entity = np.zeros(T, dtype=np.int32)
    sym = np.zeros(T, dtype=np.int32)
    res_idx = np.arange(T, dtype=np.int32)
    tok_idx = np.arange(T, dtype=np.int32)
    seq_mask = np.ones(T, dtype=np.float32)
    is_dna = np.zeros(T, dtype=np.int32)
    is_rna = np.zeros(T, dtype=np.int32)
    is_lig = np.zeros(T, dtype=np.int32)
    del_mean = np.zeros(T, dtype=np.float32)
    profile = np.zeros((T, 31), dtype=np.float32)
    profile[:, 1] = 1.0

    ref_mask = np.zeros((T, dense), dtype=np.float32)
    ref_mask[:, :2] = 1.0
    ref_elem = np.zeros((T, dense), dtype=np.int32)
    ref_elem[:, :2] = 6
    ref_charge = np.zeros((T, dense), dtype=np.float32)
    ref_chars = np.zeros((T, dense, 4), dtype=np.int32)
    ref_uid = np.zeros((T, dense), dtype=np.int32)
    for t in range(T):
        ref_uid[t, :2] = t + 1
    pred_mask = ref_mask.copy()
    ref_pos = np.zeros((T, dense, 3), dtype=np.float32)
    ref_pos[:, 1, 0] = 1.5

    # 1 MSA row: aatype=1, del=0, mask=1 -> packed = 1 | (0 << 8) | (1 << 16)
    msa_row = np.ones((1, T), dtype=np.int32)
    del_row = np.zeros((1, T), dtype=np.int32)
    msa_mask_row = np.ones((1, T), dtype=np.int32)
    msa_packed = (msa_row & 0xff) | ((del_row & 0xff) << 8) | ((msa_mask_row & 1) << 16)

    n_sub = 1
    q_idx = np.zeros(n_sub * 32, dtype=np.int32)
    q_mask = np.zeros(n_sub * 32, dtype=np.float32)
    q_idx[0], q_mask[0] = 0, 1.0
    k_idx = np.zeros(n_sub * 128, dtype=np.int32)
    k_mask = np.zeros(n_sub * 128, dtype=np.float32)
    k_idx[0], k_mask[0] = 0, 1.0
    q2ta_idx = np.zeros(T * dense, dtype=np.int32)
    q2ta_mask = np.zeros(T * dense, dtype=np.float32)
    q2ta_mask[0] = 1.0
    pb_idx = np.zeros(T, dtype=np.int32)
    pb_mask = np.ones(T, dtype=np.float32)

    tmpl_rows = np.tile(np.full((1, T), 31, dtype=np.int32), (n_templates, 1))

    meta = {
        "batch.tokens": T,
        "batch.dense": dense,
        "batch.subsets": n_sub,
        "template.passes": 1,
        "template.templates": n_templates,
        "template.0.repeat": n_templates,
    }
    tensors = {
        "batch.aatype": ("i", aatype),
        "batch.features.asymId": ("i", asym),
        "batch.features.entityId": ("i", entity),
        "batch.features.symId": ("i", sym),
        "batch.features.residueIndex": ("i", res_idx),
        "batch.features.tokenIndex": ("i", tok_idx),
        "batch.seqMask": ("t", seq_mask),
        "batch.isDna": ("i", is_dna),
        "batch.isRna": ("i", is_rna),
        "batch.isLigand": ("i", is_lig),
        "batch.deletionMean": ("t", del_mean),
        "batch.profile": ("t", profile),
        "batch.refMask": ("t", ref_mask),
        "batch.refElement": ("i", ref_elem),
        "batch.refCharge": ("t", ref_charge),
        "batch.refAtomNameChars": ("i", ref_chars),
        "batch.refSpaceUid": ("i", ref_uid),
        "batch.predDenseAtomMask": ("t", pred_mask),
        "batch.refPos": ("t", ref_pos),
        "batch.msaPacked": ("i", msa_packed),
        "batch.tokenAtomsToQueries.indices": ("i", q_idx),
        "batch.tokenAtomsToQueries.mask": ("t", q_mask),
        "batch.tokensToQueries.indices": ("i", q_idx),
        "batch.tokensToQueries.mask": ("t", q_mask),
        "batch.queriesToKeys.indices": ("i", k_idx),
        "batch.queriesToKeys.mask": ("t", k_mask),
        "batch.tokensToKeys.indices": ("i", k_idx),
        "batch.tokensToKeys.mask": ("t", k_mask),
        "batch.queriesToTokenAtoms.indices": ("i", q2ta_idx),
        "batch.queriesToTokenAtoms.mask": ("t", q2ta_mask),
        "batch.tokenAtomsToPseudoBeta.indices": ("i", pb_idx),
        "batch.tokenAtomsToPseudoBeta.mask": ("t", pb_mask),
        "template.0.aatype": ("i", tmpl_rows[0]),
    }

    def jv(arr):
        a = np.asarray(arr)
        return {"shape": list(a.shape), "data": a.ravel().tolist()}

    jax_inputs = {
        "aatype": jv(aatype),
        "asym_id": jv(asym),
        "entity_id": jv(entity),
        "sym_id": jv(sym),
        "residue_index": jv(res_idx),
        "token_index": jv(tok_idx),
        "seq_mask": jv(seq_mask),
        "is_dna": jv(is_dna),
        "is_rna": jv(is_rna),
        "is_ligand": jv(is_lig),
        "deletion_mean": jv(del_mean),
        "profile": jv(profile),
        "ref_mask": jv(ref_mask),
        "ref_element": jv(ref_elem),
        "ref_charge": jv(ref_charge),
        "ref_atom_name_chars": jv(ref_chars),
        "ref_space_uid": jv(ref_uid),
        "pred_dense_atom_mask": jv(pred_mask),
        "ref_pos": jv(ref_pos),
        "msa": jv(msa_row),
        "deletion_matrix": jv(del_row),
        "msa_mask": jv(msa_mask_row),
        "token_atoms_to_queries:gather_idxs": jv(q_idx.reshape(n_sub, 32)),
        "token_atoms_to_queries:gather_mask": jv(q_mask.reshape(n_sub, 32)),
        "tokens_to_queries:gather_idxs": jv(q_idx.reshape(n_sub, 32)),
        "tokens_to_queries:gather_mask": jv(q_mask.reshape(n_sub, 32)),
        "queries_to_keys:gather_idxs": jv(k_idx.reshape(n_sub, 128)),
        "queries_to_keys:gather_mask": jv(k_mask.reshape(n_sub, 128)),
        "tokens_to_keys:gather_idxs": jv(k_idx.reshape(n_sub, 128)),
        "tokens_to_keys:gather_mask": jv(k_mask.reshape(n_sub, 128)),
        "queries_to_token_atoms:gather_idxs": jv(q2ta_idx),
        "queries_to_token_atoms:gather_mask": jv(q2ta_mask),
        "token_atoms_to_pseudo_beta:gather_idxs": jv(pb_idx),
        "token_atoms_to_pseudo_beta:gather_mask": jv(pb_mask),
        "template_aatype": jv(tmpl_rows),
    }
    return ndir, meta, tensors, jax_inputs


def run_cli(mod, ndir, jpath, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), mock.patch.object(
        sys, "argv", [str(SCRIPT), str(ndir), str(jpath), *extra]
    ):
        try:
            mod.main()
            code = 0
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, buf.getvalue()


class BatchParityTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_mod()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _run(self, meta, tensors, jax_inputs, *extra):
        ndir = self.root / "native"
        ndir.mkdir(parents=True, exist_ok=True)
        write_native(ndir, meta, tensors)
        jpath = self.root / "dump.json"
        jpath.write_text(json.dumps({"inputs": jax_inputs}), encoding="utf-8")
        return run_cli(self.mod, ndir, jpath, *extra)

    def test_identical_batch_passes(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 0, out)
        self.assertIn("every compared field identical", out)
        for name in ("asym_id", "entity_id", "sym_id", "residue_index", "token_index"):
            self.assertIn(f"ok   {name}:", out)

    def test_batch_features_mismatches_caught(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        tensors["batch.features.entityId"] = ("i", np.array([0, 9], dtype=np.int32))
        tensors["batch.features.symId"] = ("i", np.array([0, 3], dtype=np.int32))
        tensors["batch.features.tokenIndex"] = ("i", np.array([0, 5], dtype=np.int32))
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        for name in ("entity_id", "sym_id", "token_index"):
            self.assertIn(f"DIFF {name}:", out)

    def test_missing_native_token_feature_fails(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        del tensors["batch.features.entityId"]
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        self.assertIn("entity_id", out)

    def test_nan_and_same_sign_inf_rejected(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        tensors["batch.deletionMean"] = ("t", np.array([np.nan, 0.0], dtype=np.float32))
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFF deletion_mean:", out)

        _, meta2, tensors2, jax2 = make_matching_case(self.root)
        tensors2["batch.deletionMean"] = ("t", np.array([np.inf, 0.0], dtype=np.float32))
        jax2["deletion_mean"] = {"shape": [2], "data": [float("inf"), 0.0]}
        code2, out2 = self._run(meta2, tensors2, jax2)
        self.assertEqual(code2, 1, out2)
        self.assertIn("DIFF deletion_mean:", out2)

    def test_ref_pos_nan_not_hidden_by_intra_token_distance(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        pos = tensors["batch.refPos"][1].copy()
        pos[0, 0, 0] = np.nan
        tensors["batch.refPos"] = ("t", pos)
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFF ref_pos:", out)
        self.assertIn("worst nan A apart", out)

    def test_dead_slot_ref_mask_and_pred_dense_atom_mask_caught(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        rm = tensors["batch.refMask"][1].copy()
        rm[0, 5] = -1.0
        tensors["batch.refMask"] = ("t", rm)
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFF ref_mask:", out)

        _, meta2, tensors2, jax2 = make_matching_case(self.root)
        pm = tensors2["batch.predDenseAtomMask"][1].copy()
        pm[0, 5] = 1.0
        tensors2["batch.predDenseAtomMask"] = ("t", pm)
        code2, out2 = self._run(meta2, tensors2, jax2)
        self.assertEqual(code2, 1, out2)
        self.assertIn("DIFF pred_dense_atom_mask:", out2)

    def test_template_aatype_missing_and_non_four_slots(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        del tensors["template.0.aatype"]
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        self.assertIn("template_aatype", out)

        # 6 template slots: difference in slot 5 must not be silently ignored.
        _, meta6, tensors6, jax6 = make_matching_case(self.root, n_templates=6)
        meta6["template.passes"] = 6
        meta6["template.templates"] = 6
        del meta6["template.0.repeat"]
        for s in range(6):
            meta6[f"template.{s}.repeat"] = 1
            row = np.full(2, 31, dtype=np.int32)
            if s == 5:
                row[0] = 7
            tensors6[f"template.{s}.aatype"] = ("i", row)
        code6, out6 = self._run(meta6, tensors6, jax6)
        self.assertEqual(code6, 1, out6)
        self.assertIn("DIFF template_aatype:", out6)

        # Extra native template rows (5 vs 4) must not be silently truncated to 4.
        _, meta5, tensors5, jax5 = make_matching_case(self.root, n_templates=4)
        meta5["template.templates"] = 5
        meta5["template.0.repeat"] = 5
        code5, out5 = self._run(meta5, tensors5, jax5)
        self.assertEqual(code5, 1, out5)
        self.assertIn("DIFF template_aatype: shape", out5)

    def test_read_bin_blank_lines_and_truncation(self):
        ndir = self.root / "bin_test"
        ndir.mkdir()
        (ndir / "model.idx").write_text("\nm batch.tokens 2\n\ni batch.aatype 0 2\n\n", encoding="utf-8")
        np.array([1, 2], dtype=np.int32).view("<u4").tofile(ndir / "model.bin")
        got = self.mod.read_bin(str(ndir))
        self.assertEqual(got["batch.tokens"], 2.0)
        self.assertEqual(got["batch.aatype"].tolist(), [1, 2])

        # Truncated model.bin (only 1 word instead of 2) must raise ValueError.
        np.array([1], dtype=np.int32).view("<u4").tofile(ndir / "model.bin")
        with self.assertRaises(ValueError):
            self.mod.read_bin(str(ndir))

    def test_shape_mismatch_reported_in_output(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        tensors["batch.profile"] = ("t", np.zeros((2, 10), dtype=np.float32))
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFF profile: shape", out)

    def test_non_24_dense_width(self):
        _, meta, tensors, jax = make_matching_case(self.root, dense=32)
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 0, out)
        self.assertIn("every compared field identical", out)

    def test_flat_gather_length_mismatch_and_show_all(self):
        _, meta, tensors, jax = make_matching_case(self.root)
        tensors["batch.queriesToTokenAtoms.indices"] = ("i", np.zeros(10, dtype=np.int32))
        tensors["batch.queriesToTokenAtoms.mask"] = ("t", np.zeros(10, dtype=np.float32))
        code, out = self._run(meta, tensors, jax)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFF queries_to_token_atoms:", out)

        _, meta2, tensors2, jax2 = make_matching_case(self.root)
        idx = tensors2["batch.queriesToTokenAtoms.indices"][1].copy()
        idx[0] = 9
        tensors2["batch.queriesToTokenAtoms.indices"] = ("i", idx)
        code2, out2 = self._run(meta2, tensors2, jax2, "--show=all")
        self.assertEqual(code2, 1, out2)
        self.assertIn("queries_to_token_atoms[0]:", out2)


if __name__ == "__main__":
    unittest.main()
