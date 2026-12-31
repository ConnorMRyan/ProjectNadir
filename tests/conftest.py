"""Make the top-level modules importable and keep test runs out of the repo's logs.

safe_wrappers.py and run_benchmark.py open their log files in the current
directory when they are imported, and overflow_safety.log is tracked by git.
Importing them once from a scratch directory sends that output there instead.
"""
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

_original_dir = os.getcwd()
os.chdir(tempfile.mkdtemp(prefix="projectnadir-tests-"))
try:
    import run_benchmark  # noqa: F401
finally:
    os.chdir(_original_dir)
