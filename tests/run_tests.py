"""Stdlib test runner (no pytest needed): discovers test_* functions in
this folder, supplies a tmp_path where requested, reports pass/fail.
Usage: python tests/run_tests.py"""
import importlib.util
import inspect
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main() -> int:
    passed = failed = 0
    failures = []
    for path in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in sorted(dir(module)):
            if not name.startswith("test_"):
                continue
            fn = getattr(module, name)
            if not callable(fn):
                continue
            try:
                if "tmp_path" in inspect.signature(fn).parameters:
                    with tempfile.TemporaryDirectory() as tmp:
                        fn(Path(tmp))
                else:
                    fn()
                passed += 1
                print(f"PASS {path.stem}::{name}")
            except Exception:
                failed += 1
                failures.append(f"{path.stem}::{name}")
                print(f"FAIL {path.stem}::{name}")
                traceback.print_exc(limit=3)
    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", ", ".join(failures))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
