"""The recorded precision may move by exactly the inclusive tolerance."""
import io
import sys
import tempfile
import unittest
from unittest import mock

if __package__:
    from . import gate
else:
    import gate


class PrecisionBoundary(unittest.TestCase):
    def check_change(self, before, after, expected):
        prior = {"case": {"full_L5": before}}
        current = {"case": {"full_L5": after}}
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(sys, "argv", ["gate", "--only=contacts", f"--tmp={tmp}"]), \
             mock.patch.object(gate, "BINARY", __file__), \
             mock.patch.object(gate, "cases", return_value=[{"case": "case"}]), \
             mock.patch.object(gate, "gate_baseline"), \
             mock.patch.object(gate, "read_baseline", return_value=prior), \
             mock.patch.object(gate, "contacts_arm", return_value=(current, [])), \
             mock.patch("sys.stdout", new=io.StringIO()):
            code = 0
            try:
                gate.main()
            except SystemExit as exc:
                code = exc.code
            self.assertEqual(code, expected)

    def test_inclusive_increase(self):
        self.check_change(0.58, 0.60, 0)

    def test_inclusive_decrease(self):
        self.check_change(0.60, 0.58, 0)

    def test_one_unit_inside_and_outside(self):
        self.check_change(0.58, 0.5999, 0)
        self.check_change(0.58, 0.6001, 1)
        self.check_change(0.60, 0.5799, 1)


if __name__ == "__main__":
    unittest.main()
