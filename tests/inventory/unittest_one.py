"""Run one unittest module in an isolated interpreter, returning machine-readable results."""
import contextlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest



class TimedResult(unittest.TextTestResult):
    def startTest(self, test):
        super().startTest(test)
        self.passed = None
        self.start = time.perf_counter()

    def stopTest(self, test):
        elapsed = time.perf_counter() - self.start
        rows.append([test.id(), "pass" if test is self.passed else "fail", elapsed])
        super().stopTest(test)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed = test


def offline(event, args):
    if event == "open" and isinstance(args[0], str) and "qwenstein-build-tools" in args[0].lower():
        raise ImportError(f"offline test accessed external tools: {args[0]}")


if __name__ == "__main__":
    # Tests compare registered absolute paths with resolved paths (e.g. /var on macOS).
    tempfile.tempdir = str(Path(tempfile.gettempdir()).resolve())
    path = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(path.parent))
    sys.addaudithook(offline)
    rows = []
    with contextlib.redirect_stdout(sys.stderr):
        module = importlib.import_module(path.stem)
        if Path(module.__file__).resolve() != path:
            raise ImportError(f"shadowed {path}")
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        result = unittest.TextTestRunner(resultclass=TimedResult).run(suite)
        for name, loaded in list(sys.modules.items()):
            if "." not in name and (local := path.with_name(name + ".py")).exists():
                if Path(loaded.__file__).resolve() != local:
                    raise ImportError(f"shadowed {local}")
    print(json.dumps(rows))
    sys.exit(not result.wasSuccessful())
