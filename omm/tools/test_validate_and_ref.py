"""Pure-CPU unit tests for omm/tools/validate.py, omm/ref/prolate.py, and omm/ref/nonbonded.py."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REF_DIR = TOOLS_DIR.parent / "ref"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class OmmValidateAndRefTests(unittest.TestCase):
    def test_validate_rejects_nan_and_fixes_step_count(self):
        val = load_module("omm_validate_under_test", TOOLS_DIR / "validate.py")
        # Exact multiple must not add an extra reporting interval.
        self.assertEqual(val.ommmd_steps(steps=1000, equil=200, sample=100), 1200)
        self.assertEqual(val.ommmd_steps(steps=1050, equil=200, sample=100), 1300)

        nan_stdout = (
            "120 degrees of freedom\n"
            "t 1.0 ps  potential -100.0 kJ/mol  temperature 300.0 K  total -50.0\n"
            "t 2.0 ps  potential -nan kJ/mol  temperature nan K  total nan\n"
            "t 3.0 ps  potential -99.0 kJ/mol  temperature 301.0 K  total -49.0\n"
        )
        with self.assertRaises(ValueError):
            val.parse_ommmd_output(nan_stdout, equil_ps=0.5)

        ok_stdout = (
            "120 degrees of freedom\n"
            "t 1.0 ps  potential -100.0 kJ/mol  temperature 300.0 K  total -50.0\n"
            "t 2.0 ps  potential -99.5 kJ/mol  temperature 300.5 K  total -49.5\n"
        )
        t, E, PE, T, rho, nd = val.parse_ommmd_output(ok_stdout, equil_ps=0.5)
        self.assertEqual(nd, 120)
        self.assertIsNone(rho)
        np.testing.assert_allclose(t, [0.5, 1.5])
        np.testing.assert_allclose(E, [-50.0, -49.5])

    def test_prolate_cache_keys_degree_and_preserves_nan(self):
        if str(REF_DIR) not in sys.path:
            sys.path.insert(0, str(REF_DIR))
        prolate = load_module("omm_prolate_under_test", REF_DIR / "prolate.py")
        prolate._fits.clear()
        p6 = prolate.psi0_poly(8.0, deg=6)
        p12 = prolate.psi0_poly(8.0, deg=12)
        self.assertEqual(len(p6), 7)
        self.assertEqual(len(p12), 13)

        self.assertTrue(np.isnan(prolate.psi0(8.0, np.nan)))
        self.assertTrue(np.isnan(prolate.psi0_exact(8.0, np.nan)))
        pr = prolate.Prolate(8.0)
        self.assertTrue(np.isnan(pr.dpsi(np.nan)))

    def test_nonbonded_rejects_non_cubic_box_and_handles_neg_tiny_coord(self):
        if str(REF_DIR) not in sys.path:
            sys.path.insert(0, str(REF_DIR))
        esp_mod = load_module("omm_esp_under_test", REF_DIR / "esp.py")
        nb = load_module("omm_nonbonded_under_test", REF_DIR / "nonbonded.py")
        esp = esp_mod.ESP(L=3.0, rc=0.9, c=6.0, P=4, c1=6.0, nf=16)

        base = dict(
            N=2,
            rc=0.9,
            pos=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
            q=np.array([1.0, -1.0]),
            sig=np.array([0.3, 0.3]),
            eps=np.array([0.5, 0.5]),
            ei=np.array([], dtype=np.int32),
            ej=np.array([], dtype=np.int32),
            eqq=np.array([], dtype=np.float64),
            esig=np.array([], dtype=np.float64),
            eeps=np.array([], dtype=np.float64),
        )

        # Non-cubic box must raise ValueError instead of silently using box[0].
        orth = dict(base, box=np.array([3.0, 4.0, 5.0]))
        with self.assertRaises(ValueError):
            nb.nonbonded(orth, esp)

        # Coordinate -1e-17 wraps via np.mod(-1e-17, 3.0) == 3.0 which crashes cKDTree without boundary clamp.
        edge = dict(base, box=np.array([3.0, 3.0, 3.0]), pos=np.array([[-1e-17, 0.0, 0.0], [0.5, 0.0, 0.0]]))
        E, F, parts, npairs = nb.nonbonded(edge, esp)
        self.assertTrue(np.isfinite(E))
        self.assertTrue(np.all(np.isfinite(F)))
        self.assertEqual(npairs, 1)


if __name__ == "__main__":
    unittest.main()
