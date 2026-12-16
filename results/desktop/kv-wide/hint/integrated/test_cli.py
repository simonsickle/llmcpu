"""Linux regression checks for the ordinary launcher observer. No model required."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

import cli


class Observer(unittest.TestCase):
    def test_session_filter(self):
        # The spawned parent and its child share a group. Only the child
        # belongs in the observed list. The test itself is in another group.
        code = """
import os, subprocess, sys
with subprocess.Popen([sys.executable, '-BS', '-c', 'import sys; sys.stdin.buffer.read(1)'],
                      stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as p:
    print(p.pid, flush=True)
    sys.stdin.buffer.read(1)
    p.communicate(input=b'x', timeout=10)
"""
        with subprocess.Popen([sys.executable, "-BS", "-c", code],
                              start_new_session=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as parent:
            try:
                direct = int(parent.stdout.readline())
                self.assertEqual(os.getpgid(direct), parent.pid)
                self.assertEqual(list(cli.children(parent)), [Path("/proc") / str(direct)])
                self.assertNotEqual(os.getpgrp(), parent.pid)
            finally:
                parent.communicate(input=b"x", timeout=15)
        self.assertEqual(parent.returncode, 0)

    def test_rejection_records_stay_separate(self):
        for name in ("q3-fresh", "q3-window", "q3-fields"):
            rejected = cli.HERE / "rejected" / ("release90-cli-" + name + ".log")
            self.assertEqual(rejected.read_text(), "REJECT no matching local server observed\n")
            self.assertFalse(rejected.with_suffix(".json").exists())


if __name__ == "__main__":
    unittest.main()
