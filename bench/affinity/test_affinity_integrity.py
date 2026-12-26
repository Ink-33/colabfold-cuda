"""CPU-only tests of the affinity runner and report using synthetic results."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with mock.patch.dict(sys.modules, prepare=load("prepare")):
    run = load("run")
    score = load("score")


class RunnerTests(unittest.TestCase):
    def prediction(self, value, prob):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prediction.json"
            path.write_text(json.dumps({"affinity_pred_value": value, "affinity_probability_binary": prob}))
            return run.result(path, 0, "case.log")

    def test_boolean_prediction_is_not_a_number(self):
        for value, prob in [(0.5, True), (False, 0.5)]:
            got = self.prediction(value, prob)
            self.assertIn("error", got)
            self.assertNotIn("prob", got)

    def test_numeric_predictions_keep_endpoints_and_numeric_strings(self):
        for prob in (0, 1, "0.5"):
            self.assertEqual(self.prediction("-2.5", prob), {"rc": 0, "value": -2.5, "prob": float(prob)})

    def measure(self, arm, report):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "cuda").mkdir()
            args = SimpleNamespace(cuda="cf-af3", weights=tmp)
            rows = [{"target": "T", "cid": "1"}]

            def start(cmd, **kwargs):
                (tmp / ("server_" + arm) / "pid").touch()
                return mock.Mock(**{"poll.return_value": None, "wait.return_value": 0})

            def job(cmd, log, limit):
                log.write_text("affinity: Boltz-2's second pass, " + report + "\n")
                path = tmp / "cuda" / f"T_1_{arm}_affinity.json"
                path.write_text(json.dumps({"affinity_pred_value": -2.5, "affinity_probability_binary": 0.7}))
                return 0, 1.0

            with mock.patch.object(run.subprocess, "Popen", side_effect=start), \
                 mock.patch.object(run, "run", side_effect=job):
                return run.measure(arm, tmp, rows, args, tmp, 0)

    def test_sample_count_is_not_a_suffix_match(self):
        with self.assertRaisesRegex(RuntimeError, "Unexpected pocket precision"):
            self.measure("fast", "5 recycles, 200 steps, 13 samples (fast)")

    def test_other_pocket_settings_must_also_match(self):
        for report in ("4 recycles, 200 steps, 3 samples (float32)", "5 recycles, 20 steps, 3 samples (float32)"):
            with self.assertRaisesRegex(RuntimeError, "Unexpected pocket precision"):
                self.measure("float32", report)

    def test_both_precision_arms_and_wrong_arm(self):
        for arm in ("float32", "fast"):
            data = self.measure(arm, f"5 recycles, 200 steps, 3 samples ({arm})")
            self.assertEqual(data["scores"]["T_1"]["prob"], 0.7)
        with self.assertRaisesRegex(RuntimeError, "Unexpected pocket precision"):
            self.measure("fast", "5 recycles, 200 steps, 3 samples (float32)")


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        target = self.root / "T"
        target.mkdir()
        self.rows = [{"cid": str(i), "active": str(int(i < 125))} for i in range(1000)]
        for arm in score.ARMS:
            for i in range(20):
                scores = {f"T_{j}": {"rc": 0, "prob": 1 - j / 1000, "value": j - 500}
                          for j in range(i * 50, (i + 1) * 50)}
                path = target / f"{i:02d}_{arm}.json"
                path.write_text(json.dumps({"arm": arm, "wall": 50, "scores": scores}))
        self.last = target / "19_fast.json"

    def report(self):
        return score.score(self.root, "T", self.rows)

    def test_complete_ranked_cohort(self):
        result = self.report()
        for arm in score.ARMS:
            self.assertEqual(result[arm + "_auroc"], 1)
            self.assertEqual(result[arm + "_hits"], 10)
            self.assertEqual(result[arm + "_ef1"], 8)
            self.assertEqual(result[arm + "_seconds"], 1)
        self.assertAlmostEqual(result["prob_rho"], 1)
        self.assertEqual(result["shared_top10"], 10)

    def test_invalid_labels_can_still_sum_to_125(self):
        self.rows[0]["active"], self.rows[-1]["active"] = "2", "-1"
        with self.assertRaises(ValueError):
            self.report()

    def reject_record(self, **changes):
        data = json.loads(self.last.read_text())
        data["scores"]["T_999"].update(changes)
        self.last.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.report()

    def test_failed_job_with_leftover_scores(self):
        self.reject_record(rc=124)

    def test_reported_error_with_zero_exit(self):
        self.reject_record(error="invalid prediction")

    def test_saved_boolean_probability(self):
        self.reject_record(prob=True)

    def test_saved_boolean_value(self):
        self.reject_record(value=False)

    def test_invalid_elapsed_time_in_last_block(self):
        data = json.loads(self.last.read_text())
        for wall in (float("nan"), float("inf"), -1, 0, True):
            data["wall"] = wall
            self.last.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                self.report()

    def test_overflow_of_finite_block_times(self):
        for i in (18, 19):
            path = self.root / "T" / f"{i}_fast.json"
            data = json.loads(path.read_text())
            data["wall"] = 1e308
            path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.report()

    def test_overflow_of_finite_affinity_difference(self):
        for arm, value in (("fast", 1e308), ("float32", -1e308)):
            path = self.root / "T" / f"19_{arm}.json"
            data = json.loads(path.read_text())
            data["scores"]["T_999"]["value"] = value
            path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.report()


if __name__ == "__main__":
    unittest.main()
