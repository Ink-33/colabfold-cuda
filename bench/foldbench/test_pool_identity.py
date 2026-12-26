"""CPU-only regressions for the identity of FoldBench's top-ranked sample."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import pool
else:
    import pool


def write_run(root, name, ranks, scores):
    run = root / name
    table = run / "eval" / "run"
    (table / "raw").mkdir(parents=True, exist_ok=True)
    with (table / "prediction_reference.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pdb_id", "seed", "sample", "ranking_score"])
        for row in ranks:
            writer.writerow(["8abc", *row])
    with (table / "raw" / pool.FILES[0]).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pdb_id", "interface_chain_id_1", "interface_chain_id_2", "seed", "sample", "dockq_score"])
        for row in scores:
            writer.writerow(["8abc", "A", "B", *row])
    return run


class PoolIdentityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reference = [(42, 0, 0.9)]
        write_run(self.root, "default", self.reference, [(42, 0, 0.8)])

    def compare(self, ranks, scores):
        write_run(self.root, "mode", ranks, scores)
        return subprocess.run(
            [sys.executable, pool.__file__, "default:mode"], cwd=self.root, capture_output=True, text=True,
        )

    def assert_rejected(self, result, reason):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(reason, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNotIn("pooled", result.stdout)
        self.assertNotIn("PASS", result.stdout)

    def test_fractional_sample_cannot_overwrite_a_loss(self):
        result = self.compare(self.reference, [(42, 0, 0.1), (42, "0.5", 0.9)])
        self.assert_rejected(result, "sample")

    def test_fractional_reference_cannot_select_an_integer_sample(self):
        result = self.compare([(42, "0.25", 0.9)], [(42, 0, 0.9)])
        self.assert_rejected(result, "sample")

    def test_seed_pairing_rejects_fractional_seeds(self):
        other = write_run(self.root, "other", [("42.0000000000000001", 0, 1)], [])
        with self.assertRaisesRegex(ValueError, "seed"):
            pool.paired_by_seed([self.root / "default"], [other])

    def test_malformed_or_nonfinite_sample_is_still_invalid(self):
        for value in ("_0", "nan", ""):
            run = write_run(self.root, "bad", [(42, value, 1)], [])
            with self.assertRaises(ValueError):
                pool.top(run)

    def test_adjacent_integer_seeds_stay_distinct_in_pairing(self):
        seed = 2**53
        first = write_run(self.root, "first", [(seed, 0, 1)], [])
        second = write_run(self.root, "second", [(seed + 1, 0, 1)], [])
        self.assertEqual(pool.paired_by_seed([first, second], [second, first]), [first, second])

    def test_tied_ranks_prefer_lower_seed_before_lower_sample(self):
        seed = 2**53
        run = write_run(self.root, "ties", [(seed + 1, 0, 1), (seed, 1, 1)],
                        [(seed + 1, 0, 0.9), (seed, 1, 0.1)])
        self.assertEqual(pool.top(run), {("8abc", "A", "B"): 0.1})

    def test_conflicting_top_dockq_is_rejected_in_either_order(self):
        rows = [(42, 0, 0.1), (42, 0, 0.9)]
        for scores in (rows, rows[::-1]):
            self.assert_rejected(self.compare(self.reference, scores), "conflicting DockQ")

    def test_conflicting_rankings_cannot_promote_a_sample(self):
        ranks = self.reference + [(42, 1, 0.6), (42, 1, 1.0)]
        self.assert_rejected(self.compare(ranks, [(42, 0, 0.1), (42, 1, 0.9)]), "conflicting ranking_score")

    def test_equivalent_rows_and_integral_decimal_ids_still_pass(self):
        ranks = self.reference + [("42.0", "0.0", "9e-1")]
        result = self.compare(ranks, [("4.2e1", 0, 0.23), (42, "0.0", "0.230")])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 interfaces", result.stdout)
        self.assertIn("PASS", result.stdout)

    def test_lower_ranked_sample_cannot_rescue_a_real_loss(self):
        result = self.compare(self.reference + [(42, 1, 0.6)], [(42, 0, 0.1), (42, 1, 0.9)])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("[-100.00, -100.00]", result.stdout)
        self.assertIn("FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
