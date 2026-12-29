import contextlib
import io
import runpy
import sys
import unittest
from pathlib import Path
from unittest import mock


class Tests(unittest.TestCase):
    def test_project(self):
        script = str(Path(__file__).with_name("main.py"))
        with mock.patch.object(sys, "argv", [script]), contextlib.redirect_stdout(io.StringIO()):
            g = runpy.run_path(script)
        self.assertGreater((g['forward'](g['Xte'])[1].argmax(1) == g['yte']).mean(), 0.93)


if __name__ == "__main__":
    unittest.main()
