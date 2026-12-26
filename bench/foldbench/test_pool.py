import csv
import os
import tempfile
import unittest

import pool


def _write_run(root, ref_rows, raw_rows):
    ref_dir = os.path.join(root, "eval", "run")
    raw_dir = os.path.join(ref_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    with open(os.path.join(ref_dir, "prediction_reference.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "seed", "sample", "ranking_score"])
        w.writerows(ref_rows)
    with open(os.path.join(raw_dir, pool.FILES[0]), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "interface_chain_id_1", "interface_chain_id_2", "seed", "sample", "dockq_score"])
        w.writerows(raw_rows)


class PoolTopTests(unittest.TestCase):
    def test_nan_ranking_score_does_not_beat_finite_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "mode-run")
            _write_run(
                run,
                ref_rows=[
                    ["8abc", "42", "0", "nan"],
                    ["8abc", "42", "1", "0.85"],
                    ["8abc", "42", "2", "0.40"],
                ],
                raw_rows=[
                    ["8abc", "A", "B", "42", "0", "0.01"],
                    ["8abc", "A", "B", "42", "1", "0.75"],
                    ["8abc", "A", "B", "42", "2", "0.30"],
                ],
            )
            got = pool.top(run)
            self.assertEqual(got, {("8abc", "A", "B"): 0.75})

    def test_raw_target_missing_from_reference_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, "mode-run")
            _write_run(
                run,
                ref_rows=[["8abc", "42", "0", "0.90"]],
                raw_rows=[
                    ["8abc", "A", "B", "42", "0", "0.60"],
                    ["9missing", "A", "B", "42", "0", "0.80"],
                ],
            )
            got = pool.top(run + os.sep)
            self.assertEqual(got, {("8abc", "A", "B"): 0.60})

    def test_target_without_a_finite_ranking_is_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, listed = os.path.join(tmp, "mode-run"), set()
            _write_run(
                run,
                ref_rows=[["8abc", "0", "0", "nan"], ["8abc", "1", "0", ""], ["8xyz", "0", "0", "0.90"]],
                raw_rows=[["8abc", "A", "B", "0", "0", "0.30"], ["8xyz", "A", "B", "0", "0", "0.60"]],
            )
            self.assertEqual(pool.top(run, listed), {("8xyz", "A", "B"): 0.60})
            self.assertEqual(listed, {("8abc", "A", "B"), ("8xyz", "A", "B")})

    def test_runs_are_paired_by_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = {}
            for arm in "ab":
                for seed in (0, 1):
                    runs[arm, seed] = os.path.join(tmp, f"{arm}{seed}")
                    _write_run(runs[arm, seed], [["8abc", str(seed), "0", "0.9"]], [["8abc", "A", "B", str(seed), "0", "0.6"]])
            a = [runs["a", 0], runs["a", 1]]
            self.assertEqual(pool.paired_by_seed(a, [runs["b", 1], runs["b", 0]]), [runs["b", 0], runs["b", 1]])
            self.assertEqual(pool.paired_by_seed(a[:1], [runs["b", 1]]), [runs["b", 1]])


if __name__ == "__main__":
    unittest.main()
