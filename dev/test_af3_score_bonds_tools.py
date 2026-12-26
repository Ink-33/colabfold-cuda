"""CPU regressions for af3/score.py, af3/bonds.py, dev/tools/helico_contacts_from_pdb.py, and dev/tools/export_msap.py.

Run from the repository root: python3 -m unittest dev/test_af3_score_bonds_tools.py
"""
import contextlib
import importlib.util
import io
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = next(p for p in (Path.cwd(), *Path(__file__).resolve().parents) if (p / "af3/score.py").is_file())


def load(path, *args, **modules):
    spec = importlib.util.spec_from_file_location("subject", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "argv", [path, *args]), patch.object(sys, "path", sys.path[:]):
        spec.loader.exec_module(module)
    return module


def cli(module, *args):
    output = io.StringIO()
    with contextlib.redirect_stdout(output), patch.object(sys, "argv", [module.__file__, *map(str, args)]):
        try:
            module.main()
        except SystemExit as exc:
            status = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
            return status, output.getvalue()
    return 0, output.getvalue()


def atom(num, x, name="CA", code="ALA", ins=" ", alt=" ", chain="A"):
    return (f"ATOM  {num:5} {(' ' + name):4}{alt}{code:>3} {chain}{num:4}{ins}   "
            f"{x:8.3f}{0:8.3f}{0:8.3f}  1.00 20.00           C\n")


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.pdb = self.tmp / "input.pdb"


class CoordinatesTests(Files):
    def test_insertions_are_distinct_from_alternates(self):
        s = load("af3/score.py", numpy=None)
        self.pdb.write_text(atom(10, 0) + atom(10, 3.8, ins="A", alt="A") +
                            atom(10, 4.2, ins="A", alt="B") + atom(11, 7.6))
        residues = s.ca(self.pdb)
        p, _, order = s.paired(residues, residues)
        self.assertEqual(len(p), 3)
        self.assertEqual([row[0] for row in order], [0, 3.8, 7.6])

    def test_insertions_count_both_bonds(self):
        b = load("af3/bonds.py")
        text = "".join(atom(10, x, "C1", "ABC", ins) + atom(10, x + 1.5, "O1", "ABC", ins)
                       for ins, x in ((" ", 0), ("A", 4)))
        rms, n = b.bond_geometry(text, {}, {"ABC": [("C1", "O1", 1.4)]})["ligand"]
        self.assertEqual(n, 2)
        self.assertAlmostEqual(rms, 0.1)

    def test_component_lookup_uses_requested_code(self):
        b = load("af3/bonds.py")
        b.HERE = str(self.tmp)
        (self.tmp / "reference-conformers.json").write_text("{}")
        self.pdb.write_text(atom(1, 0, "C1", "ABC") + atom(1, 1.5, "O1", "ABC"))
        cif = (b"_chem_comp.id ABC\nloop_\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
               b"_chem_comp_atom.model_Cartn_x\n_chem_comp_atom.model_Cartn_y\n_chem_comp_atom.model_Cartn_z\n"
               b"C1 C 0 0 0\nO1 O 1.4 0 0\n#\n_chem_comp_bond.atom_id_1 C1\n_chem_comp_bond.atom_id_2 O1\n")
        with patch.object(b.urllib.request, "urlopen", return_value=io.BytesIO(cif)) as get:
            code, out = cli(b, self.pdb, " abc ")
        get.assert_called_once_with(b.ccd_url("ABC"), timeout=60)
        self.assertEqual(code, 0)
        self.assertIn("ligand 0.100 (1)", out)

    def test_singleton_chain_has_no_spacing(self):
        s = load("af3/score.py", numpy=None)
        self.pdb.write_text(atom(1, 0) + atom(1, 1, chain="B") + atom(2, 4.8, chain="B"))
        for args, count in [((), 1), (("A,B",), 3)]:
            with self.subTest(args=args):
                code, out = cli(s, self.pdb, self.pdb, *args)
                self.assertEqual(code, 0)
                self.assertIn(f"CA RMSD 0.000 A over {count}", out)
                self.assertIn("CA-CA median -", out)

    def test_thin_rigid_fit_without_numpy(self):
        s = load("af3/score.py", numpy=None)
        p = [(1.5*i, round(2.3*math.sin(math.radians(100*i)), 3), round(2.3*math.cos(math.radians(100*i)), 3))
             for i in range(100)]
        for other in (p, [(z + 4, x + 8, y - 5) for x, y, z in p]):
            self.assertLess(s.kabsch_rmsd(p, other), 0.0005)

    def test_proper_rotations_and_degenerate_inputs(self):
        s = load("af3/score.py", numpy=None)
        p = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
        self.assertAlmostEqual(s.kabsch_rmsd(p, [(-x, y, z) for x, y, z in p]), 2.0)
        self.assertAlmostEqual(s.kabsch_rmsd([(0, 0, 0), (2, 0, 0)], [(0, 0, 0), (0, 3, 0)]), 0.5)
        with self.assertRaises(ValueError):
            s.kabsch_rmsd(p, [*p[:3], (math.nan, 1, 2)])

    def test_unknown_cb_keeps_its_index(self):
        h = load("dev/tools/helico_contacts_from_pdb.py")
        self.pdb.write_text(atom(1, 0) + atom(2, 0, code="GLY") +
                            "".join(atom(i, i * 4) for i in range(3, 8)) +
                            atom(8, 8) + atom(8, 7, "CB"))
        self.assertEqual(h.contacts_from_pdb(self.pdb, "A"), (8, [(2, 8)]))


class CheckpointsTests(Files):
    names = ("model_cuex.bin", "contact.bin", "confind_contact.bin")

    def populate(self, folder, files):
        folder.mkdir(parents=True)
        for name in files:
            (folder / name).touch()

    def sources(self, folder, download):
        paths = []

        class Done(Exception):
            pass

        def capture(path, **kwargs):
            paths.append(Path(path))
            if len(paths) == 3:
                raise Done
            return {}

        with self.assertRaises(Done), contextlib.redirect_stdout(io.StringIO()):
            load("dev/tools/export_msap.py", str(self.tmp / "output"), f"--weights={folder}",
                 torch=SimpleNamespace(load=capture), numpy=SimpleNamespace(),
                 huggingface_hub=SimpleNamespace(snapshot_download=download))
        return paths

    def test_incomplete_snapshots_cannot_mix(self):
        snapshots = self.tmp / "cache" / "repo" / "snapshots"
        self.populate(snapshots / "one", self.names[:1])
        self.populate(snapshots / "two", self.names[1:])
        fetched = self.tmp / "download"
        self.populate(fetched, self.names)
        paths = self.sources(self.tmp / "cache", lambda *a, **kw: str(fetched))
        self.assertEqual(paths, [fetched / name for name in self.names])

    def test_literal_checkpoint_directory(self):
        folder = self.tmp / "weights[old]"
        self.populate(folder, self.names)
        paths = self.sources(folder, lambda *a, **kw: self.fail("local checkpoint should be used"))
        self.assertEqual(paths, [folder / name for name in self.names])

    def test_complete_cached_snapshot_does_not_need_download(self):
        folder = self.tmp / "repo" / "snapshots" / "full"
        self.populate(folder, self.names)
        paths = self.sources(self.tmp, lambda *a, **kw: self.fail("complete cache should be used"))
        self.assertEqual(paths, [folder / name for name in self.names])


if __name__ == "__main__":
    unittest.main(verbosity=2)
