#!/usr/bin/env python3
"""Runs every test_*.py in this folder (each in its own Python process) and prints one line
per test file and a summary. No CARLA server needed.

Usage:  python run_all.py [-v]      (-v: also print each test's own output)
Exit code 0 = every test file passed.
"""
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    """Runs the test files; returns the exit code (0 = all passed)."""
    verbose = "-v" in sys.argv[1:]
    failed = []
    for path in sorted(glob.glob(os.path.join(HERE, "test_*.py"))):
        name = os.path.basename(path)
        t0 = time.time()
        proc = subprocess.run([sys.executable, path], cwd=HERE, capture_output=True, text=True)
        ok = proc.returncode == 0
        print(f"{'PASS' if ok else 'FAIL'}  {name:26s} {time.time() - t0:5.1f} s")
        if verbose or not ok:
            print(proc.stdout + proc.stderr)
        if not ok:
            failed.append(name)
    print(f"\n{'ALL TEST FILES PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
