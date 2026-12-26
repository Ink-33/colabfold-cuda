"""Pure-CPU unit tests for af3/boltz2_affinity_msa_check.py and af3/boltz2_affinity_crop_check.py."""
import contextlib
import importlib.util
import io
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
MSA_SCRIPT = HERE / "boltz2_affinity_msa_check.py"
CROP_SCRIPT = HERE / "boltz2_affinity_crop_check.py"


def load_msa_mod():
    spec = importlib.util.spec_from_file_location("boltz2_affinity_msa_check_under_test", MSA_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_native_bin(dirpath, meta, tensors):
    dirpath.mkdir(parents=True, exist_ok=True)
    idx_lines = [f"m {k} {v}" for k, v in meta.items()]
    chunks = []
    off = 0
    for k, (kind, arr) in tensors.items():
        dt = np.float32 if kind == "t" else np.int32
        words = np.asarray(arr, dtype=dt).ravel().view("<u4")
        idx_lines.append(f"{kind} {k} {off} {words.size}")
        chunks.append(words)
        off += int(words.size)
    raw = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<u4")
    (dirpath / "model.idx").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    raw.tofile(dirpath / "model.bin")


def make_msa_pair(root):
    boltz_dir = root / "boltz"
    mine_dir = root / "mine"
    boltz_dir.mkdir(parents=True, exist_ok=True)
    T = 2
    profile33 = np.zeros((T, 33), dtype=np.float32)
    profile33[:, 2] = 1.0  # Boltz index 2 -> native index 0 (ALA)
    aff_profile33 = profile33.copy()
    del_mean = np.array([0.25, 0.5], dtype=np.float32)
    del_mean_aff = np.zeros(T, dtype=np.float32)
    msa = np.zeros((3, T), dtype=np.int32)
    msa_paired = np.zeros((3, T), dtype=np.int32)
    token_pad_mask = np.ones(T, dtype=np.int32)

    profile31 = np.zeros((T, 31), dtype=np.float32)
    profile31[:, 0] = 1.0
    aff_profile31 = profile31.copy()

    npz_data = {
        "profile": profile33,
        "profile_affinity": aff_profile33,
        "deletion_mean": del_mean,
        "deletion_mean_affinity": del_mean_aff,
        "msa": msa,
        "msa_paired": msa_paired,
        "token_pad_mask": token_pad_mask,
    }
    meta = {"batch.tokens": T, "batch.sequences": 3}
    tensors = {
        "batch.profile": ("t", profile31),
        "batch.deletionMean": ("t", del_mean),
        "batch.affinityProfile": ("t", aff_profile31),
    }
    return boltz_dir, mine_dir, npz_data, meta, tensors


class Boltz2AffinityMsaCheckTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_msa_mod()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _run_compare(self, boltz_dir, mine_dir, npz_data, meta, tensors):
        np.savez(boltz_dir / "affinity_feats.npz", **npz_data)
        write_native_bin(mine_dir, meta, tensors)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                self.mod.compare(str(boltz_dir), str(mine_dir))
                code = 0
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
        return code, buf.getvalue()

    def test_identical_finite_passes(self):
        boltz_dir, mine_dir, npz, meta, tensors = make_msa_pair(self.root)
        code, out = self._run_compare(boltz_dir, mine_dir, npz, meta, tensors)
        self.assertEqual(code, 0, out)
        self.assertIn("identical", out)

    def test_nan_in_pad_or_dn_column_rejected(self):
        boltz_dir, mine_dir, npz, meta, tensors = make_msa_pair(self.root)
        npz["profile"][0, 0] = np.nan
        code, out = self._run_compare(boltz_dir, mine_dir, npz, meta, tensors)
        self.assertNotEqual(code, 0, out)

    def test_nan_in_native_profile_rejected(self):
        boltz_dir, mine_dir, npz, meta, tensors = make_msa_pair(self.root)
        p = tensors["batch.profile"][1].copy()
        p[0, 0] = np.nan
        tensors["batch.profile"] = ("t", p)
        code, out = self._run_compare(boltz_dir, mine_dir, npz, meta, tensors)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFFER", out)
        self.assertIn("batch.profile", out)

    def test_same_sign_inf_rejected(self):
        boltz_dir, mine_dir, npz, meta, tensors = make_msa_pair(self.root)
        npz["deletion_mean"][0] = np.inf
        dm = tensors["batch.deletionMean"][1].copy()
        dm[0] = np.inf
        tensors["batch.deletionMean"] = ("t", dm)
        code, out = self._run_compare(boltz_dir, mine_dir, npz, meta, tensors)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFFER", out)
        self.assertIn("batch.deletionMean", out)


def make_boltz_stubs(tok_tokens, crop_tokens, atoms=()):
    """Create minimal stub modules for boltz.data.* so crop check runs on pure CPU."""
    boltz = types.ModuleType("boltz")
    data = types.ModuleType("boltz.data")
    types_mod = types.ModuleType("boltz.data.types")
    inf_mod = types.ModuleType("boltz.data.module.inferencev2")
    tok_mod = types.ModuleType("boltz.data.tokenize.boltz2")
    crop_mod = types.ModuleType("boltz.data.crop.affinity")
    module_pkg = types.ModuleType("boltz.data.module")
    tok_pkg = types.ModuleType("boltz.data.tokenize")
    crop_pkg = types.ModuleType("boltz.data.crop")

    class FakeRecord:
        id = "rec1"

    class Manifest:
        @staticmethod
        def load(_path):
            return types.SimpleNamespace(records=[FakeRecord()])

    class StructureV2:
        pass

    class Boltz2Tokenizer:
        def tokenize(self, _inp):
            return types.SimpleNamespace(
                tokens=tok_tokens,
                structure=types.SimpleNamespace(atoms=atoms),
            )

    class AffinityCropper:
        def crop(self, _tok, max_tokens=256, max_atoms=2048):
            return types.SimpleNamespace(tokens=crop_tokens)

    types_mod.Manifest = Manifest
    types_mod.StructureV2 = StructureV2
    inf_mod.load_input = lambda **kwargs: object()
    tok_mod.Boltz2Tokenizer = Boltz2Tokenizer
    crop_mod.AffinityCropper = AffinityCropper

    return {
        "boltz": boltz,
        "boltz.data": data,
        "boltz.data.types": types_mod,
        "boltz.data.module": module_pkg,
        "boltz.data.module.inferencev2": inf_mod,
        "boltz.data.tokenize": tok_pkg,
        "boltz.data.tokenize.boltz2": tok_mod,
        "boltz.data.crop": crop_pkg,
        "boltz.data.crop.affinity": crop_mod,
    }


def encode_atom_name(name):
    vals = [ord(c) - 32 for c in name[:4]]
    return vals + [0] * (4 - len(vals))


class Boltz2AffinityCropCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out_dir = self.root / "boltz_out"
        (self.out_dir / "boltz_results_job" / "processed").mkdir(parents=True)
        self.job = self.root / "job.json"
        self.job.write_text("{}\n", encoding="utf-8")

    def _run_crop_script(self, tok_tokens, crop_tokens, fake_subproc, atoms=(), extra_args=()):
        work = self.root / "work"
        stubs = make_boltz_stubs(tok_tokens, crop_tokens, atoms=atoms)
        argv = [str(CROP_SCRIPT), str(self.out_dir), "rec1", "af3-featurise", str(self.job), "B", str(work), *extra_args]
        buf = io.StringIO()
        with mock.patch.dict(sys.modules, stubs), \
             mock.patch.object(subprocess, "run", side_effect=fake_subproc), \
             mock.patch.object(sys, "argv", argv), \
             contextlib.redirect_stdout(buf):
            try:
                runpy.run_path(str(CROP_SCRIPT), run_name="__main__")
                code = 0
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
        return code, buf.getvalue()

    def _write_full(self, target_dir, T=2, D=2):
        ref_mask = np.zeros((T, D), dtype=np.float32)
        ref_mask[:, 0] = 1.0
        chars = np.zeros((T, D, 4), dtype=np.int32)
        chars[0, 0] = encode_atom_name("CA")
        if T > 1:
            chars[1, 0] = encode_atom_name("C1")
        write_native_bin(
            target_dir,
            {"batch.tokens": T, "batch.dense": D},
            {
                "batch.refMask": ("t", ref_mask),
                "batch.refAtomNameChars": ("i", chars),
                "batch.isLigand": ("i", np.array([0, 1][:T], dtype=np.int32)),
                "batch.isDna": ("i", np.zeros(T, dtype=np.int32)),
                "batch.isRna": ("i", np.zeros(T, dtype=np.int32)),
            },
        )

    def _write_crop(self, target_dir, asym, resi, lig):
        write_native_bin(
            target_dir,
            {"batch.tokens": len(asym), "batch.dense": 2},
            {
                "batch.asymId": ("i", np.array(asym, dtype=np.int32)),
                "batch.residueIndex": ("i", np.array(resi, dtype=np.int32)),
                "batch.isLigand": ("i", np.array(lig, dtype=np.int32)),
            },
        )

    def test_identical_crop_passes(self):
        toks = [
            {"asym_id": 0, "res_idx": 0, "mol_type": 0, "center_coords": [0.0, 0.0, 0.0], "atom_idx": 0, "atom_num": 1, "res_name": "ALA"},
            {"asym_id": 1, "res_idx": 0, "mol_type": 3, "center_coords": [1.0, 0.0, 0.0], "atom_idx": 1, "atom_num": 1, "res_name": "LIG"},
        ]
        def fake_subproc(cmd, **kwargs):
            target = Path(cmd[1])
            if target.name == "full":
                self._write_full(target, T=2)
            else:
                self._write_crop(target, [1, 2], [1, 1], [0, 1])
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        code, out = self._run_crop_script(toks, toks, fake_subproc)
        self.assertEqual(code, 0, out)
        self.assertIn("identical", out)

    def test_differ_exits_nonzero(self):
        toks = [
            {"asym_id": 0, "res_idx": 0, "mol_type": 0, "center_coords": [0.0, 0.0, 0.0]},
            {"asym_id": 0, "res_idx": 1, "mol_type": 0, "center_coords": [1.0, 0.0, 0.0]},
        ]
        def fake_subproc(cmd, **kwargs):
            target = Path(cmd[1])
            if target.name == "full":
                self._write_full(target, T=2)
            else:
                # Native keeps only residue 0 while Boltz keeps 0 and 1.
                self._write_crop(target, [1], [1], [0])
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        code, out = self._run_crop_script(toks, toks, fake_subproc)
        self.assertEqual(code, 1, out)
        self.assertIn("DIFFER:", out)

    def test_stale_crop_cleaned_and_featurise_failure_rejected(self):
        toks = [
            {"asym_id": 0, "res_idx": 0, "mol_type": 0, "center_coords": [0.0, 0.0, 0.0]},
        ]
        work = self.root / "work"
        # Seed a stale matching crop directory from a previous run.
        self._write_crop(work / "crop", [1], [1], [0])

        def fake_subproc(cmd, **kwargs):
            target = Path(cmd[1])
            if target.name == "full":
                self._write_full(target, T=1)
                return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
            # Crop featurise fails without writing anything.
            return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="crop crashed\n")

        code, out = self._run_crop_script(toks, toks, fake_subproc)
        self.assertNotEqual(code, 0, out)
        self.assertFalse((work / "crop" / "model.idx").exists())

    def test_atoms_nan_center_coords_rejected(self):
        toks = [
            {"asym_id": 0, "res_idx": 0, "mol_type": 0, "center_coords": [float("nan"), 0.0, 0.0],
             "atom_idx": 0, "atom_num": 1, "res_name": "ALA"},
        ]
        atoms = [{"name": "CA", "coords": [0.0, 0.0, 0.0]}]

        def fake_subproc(cmd, **kwargs):
            target = Path(cmd[1])
            if target.name == "full":
                self._write_full(target, T=1)
            else:
                self._write_crop(target, [1], [1], [0])
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        code, out = self._run_crop_script(toks, toks, fake_subproc, atoms=atoms, extra_args=("--atoms",))
        self.assertEqual(code, 1, out)
        self.assertIn("off", out)


if __name__ == "__main__":
    unittest.main()
