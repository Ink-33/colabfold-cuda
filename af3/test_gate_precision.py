"""Check AF3 fold tolerances at the precision of the printed metrics."""
import ast
from decimal import Decimal
import json
from pathlib import Path
import unittest


HERE = Path(__file__).resolve().parent


def fold_check():
    # Importing gate.py probes the device. Compile just the tolerances and the baseline branch.
    path = HERE / "gate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    def names(expr):
        return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}

    limits = [n for n in tree.body if isinstance(n, ast.Assign)
              and any(key.startswith("TOL_") for key in names(n.targets[0]))]
    branch, = [n for n in ast.walk(tree) if isinstance(n, ast.If) and names(n.test) == {"want", "write"}]
    return compile(ast.Module([*limits, branch], type_ignores=[]), str(path), "exec")


CHECK = fold_check()


def held(got, want):
    state = dict(got=got, want=want, write=False, failed=0, json=json)
    exec(CHECK, state)
    return state["failed"] == 0


class FoldGateTests(unittest.TestCase):
    def test_printed_boundaries(self):
        # Absolute limits in units of the last printed digit.
        metrics = (("plddt", 100, 50), ("ptm", 10000, 100), ("rmsd", 1000, 50),
                   ("ligand", 1000, 10), ("nucleic", 1000, 10),
                   ("affinity", 10000, 500), ("binder", 10000, 100))
        cases = {}
        for filename in ("gate-baseline.json", "gate-baseline.gh200-480gb.json"):
            rows = json.loads((HERE / filename).read_text(encoding="utf-8"))
            cases.update((f"{filename}/{name}", row) for name, row in rows.items())
        # A 0.50 pLDDT step across 64 can subtract to slightly more than 0.50.
        cases["extra"] = {"plddt": 63.51, "ptm": "0.8500", "rmsd": 10.000, "binder": 0.3305}
        for name, want in cases.items():
            for key, scale, limit in metrics:
                if want.get(key) is None:
                    continue
                center = Decimal(str(want[key])) * scale
                for sign in (-1, 1):
                    for step in (limit - 1, limit, limit + 1):
                        value = (center + sign * step) / scale
                        got = dict(want)
                        got[key] = f"{value:.4f}" if key == "ptm" else float(value)
                        with self.subTest(case=name, metric=key, value=got[key]):
                            self.assertEqual(held(got, want), step <= limit)

    def test_optional_metrics(self):
        required = {"plddt": 90.00, "ptm": "0.8500"}
        row = dict(required, rmsd=0.547, ligand=0.036, nucleic=0.038, affinity=-0.2101, binder=0.3147)
        self.assertTrue(held(row, required))
        self.assertTrue(held(row, dict(required, rmsd=None)))
        self.assertFalse(held(dict(row, rmsd=None), row))
        for key in ("ligand", "nucleic", "affinity", "binder"):
            got = dict(row)
            del got[key]
            self.assertFalse(held(got, row), key)

    def test_iptm_is_ignored(self):
        row = {"plddt": 90.00, "ptm": "0.8500"}
        self.assertTrue(held(dict(row, iptm="0.9000"), dict(row, iptm="0.1000")))


if __name__ == "__main__":
    unittest.main()
