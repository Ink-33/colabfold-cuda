"""Pure-CPU unit tests for served.py lifecycle, reap, startup timeout, and edge cases."""
import os
import subprocess
import tempfile
import unittest
from unittest import mock

import served


class ServedTests(unittest.TestCase):
    def test_empty_cases_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_srv = served.served("af3", ["cf-af3"], [], tmp)
            self.assertTrue(p_srv)
            p_bat = served.batched("af3", ["cf-af3"], [], tmp)
            self.assertTrue(p_bat)
            self.assertGreater(served.batch_arm("af3", [], tmp), 0)

    def test_compare_reports_non_finite_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = os.path.join(tmp, "cold.pdb")
            warm = os.path.join(tmp, "warm.pdb")
            with open(cold, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
            with open(warm, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2         nan   0.000   0.000  1.00  0.00           C\n")
            got = served.compare(cold, warm)
            self.assertIsInstance(got, str)
            self.assertIn("non-finite", got)

    def test_served_reaps_killed_server_and_times_out_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = os.path.join(tmp, "cold.pdb")
            with open(cold, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")

            class HungProc:
                def __init__(self, *args, **kwargs):
                    self.rc = None
                    self.killed = False
                    self.waits = []

                def poll(self):
                    return self.rc

                def wait(self, timeout=None):
                    self.waits.append(timeout)
                    if timeout is not None:
                        raise subprocess.TimeoutExpired(["cf-af3"], timeout)
                    self.rc = -9
                    return self.rc

                def kill(self):
                    self.killed = True

            proc_holder = []

            def fake_popen(*args, **kwargs):
                p = HungProc(*args, **kwargs)
                proc_holder.append(p)
                return p

            ok_feat = subprocess.CompletedProcess(["feat"], 0, "", "")
            with mock.patch.object(served.subprocess, "run", return_value=ok_feat), \
                    mock.patch.object(served.subprocess, "Popen", side_effect=fake_popen):
                problems = served.served("af3", ["cf-af3"], [("c1", ["feat", "{dir}"], [], cold)], tmp, startup_timeout=0.05)

            self.assertEqual(len(problems), 1)
            self.assertIn("did not start", problems[0])
            self.assertEqual(len(proc_holder), 1)
            self.assertTrue(proc_holder[0].killed)
            self.assertEqual(proc_holder[0].waits, [60, None])
            self.assertEqual(proc_holder[0].poll(), -9)

    def test_served_handles_corrupt_done_file_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = os.path.join(tmp, "cold.pdb")
            with open(cold, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")

            class FakeProc:
                def __init__(self, cmd, cwd=None, stdout=None, stderr=None):
                    self.rc = None
                    stdout.write("serving\n")
                    stdout.flush()
                    jobs_dir = [a.split("=", 1)[1] for a in cmd if a.startswith("--serve=")][0]
                    for k in (0, 1):
                        open(os.path.join(jobs_dir, f"{k:03d}.done"), "w").write("")

                def poll(self):
                    return self.rc

                def wait(self, timeout=None):
                    self.rc = 0
                    return 0

                def kill(self):
                    self.rc = -9

            ok_feat = subprocess.CompletedProcess(["feat"], 0, "", "")
            with mock.patch.object(served.subprocess, "run", return_value=ok_feat), \
                    mock.patch.object(served.subprocess, "Popen", side_effect=FakeProc):
                problems = served.served("af3", ["cf-af3"], [("c1", ["feat", "{dir}"], [], cold)], tmp)

            self.assertEqual(len(problems), 2)
            self.assertTrue(all("invalid exit status" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
