"""An explicitly selected comparison must run, even in a mixed selection."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

if __package__:
    from .test_gate import load_gate
else:
    from test_gate import load_gate


class OracleSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "baseline.json"
        self.base.write_text("{}\n")
        self.gate = load_gate()
        self.gate.BASELINE = str(self.base)
        self.gate.METAL = False
        self.gate.fold_cases = lambda: []
        self.gate.oracle_cases = lambda: []
        self.gate.served_arm = self.gate.batch_arm = self.gate.samples_arm = lambda: 0

    def invoke(self, *flags):
        with mock.patch.object(sys, "argv", ["gate", *flags]), mock.patch("sys.stdout", new=io.StringIO()):
            self.gate.main()

    def test_explicit_empty_comparison_fails(self):
        with self.assertRaises(SystemExit) as exc:
            self.invoke("--only=oracles")
        self.assertEqual(exc.exception.code, 1)

    def test_other_success_cannot_mask_missing_comparison_or_rewrite_baseline(self):
        with self.assertRaises(SystemExit) as exc:
            self.invoke("--only=served,oracles", "--write")
        self.assertEqual(exc.exception.code, 1)
        self.assertEqual(self.base.read_text(), "{}\n")

    def test_unselected_or_optional_comparisons_still_skip(self):
        self.invoke("--only=served")
        self.invoke()

    def test_available_comparison_runs_both_modes(self):
        self.gate.oracle_cases = lambda: [("example", "data")]
        values = dict.fromkeys(self.gate.ORACLE_SEAMS, 0.0)
        self.gate.run_oracle = mock.Mock(return_value=(values, None))
        self.invoke("--only=oracles")
        self.assertEqual(self.gate.run_oracle.call_args_list, [mock.call("data", False), mock.call("data", True)])


if __name__ == "__main__":
    unittest.main()
