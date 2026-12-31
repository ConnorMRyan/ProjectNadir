"""Run each optimizer, and the command line, on small problems."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from benchmark_config import base_optimizer_params, get_benchmark_configs
from conftest import REPO_ROOT
from run_benchmark import run_single_trial

SPHERE = get_benchmark_configs()["Sphere_2D"]


# Optimizers whose trials crash today. The marker is strict: once one works, its
# test fails until the name is removed from this set.
KNOWN_CRASHES = {"NGOpt"}


@pytest.mark.parametrize("opt_name", [
    pytest.param(name, marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=f"{name} trials are known to crash"))
    if name in KNOWN_CRASHES else name
    for name in base_optimizer_params
])
def test_optimizer_improves_on_sphere(opt_name):
    optimizer = SPHERE["optimizers"][opt_name]
    np.random.seed(0)
    start_value = SPHERE["func"](np.random.uniform(*SPHERE["start_range"], size=2))
    np.random.seed(0)  # run_single_trial now draws the same start position
    result = run_single_trial({
        "func_name_dim": "Sphere_2D",
        "dim": 2,
        "opt_name": opt_name,
        "trial_num": 1,
        "obj_func": optimizer["func"],
        "grad_func": SPHERE["grad"],
        "true_min_val": SPHERE["true_min_val"],
        "start_range": SPHERE["start_range"],
        "opt_class": optimizer["class"],
        "opt_params": optimizer["params"],
        "iterations": optimizer["iterations"],
    })
    assert result["status"] == "PASS", result["error"]
    assert result["final_val"] < start_value


def run_script(name, *args, cwd):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / name), *args],
        cwd=cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_command_line_saves_results_that_failcheck_reads(tmp_path):
    run_script("run_benchmark.py", "--optimizer", "GD", "Powell", "--num-starts", "2",
               "--num-workers", "1", "--output", "benchmark_results_test.csv", cwd=tmp_path)
    results = pd.read_csv(tmp_path / "benchmark_results" / "benchmark_results_test.csv")
    assert set(results["optimizer"]) == {"GD", "Powell"}
    assert set(results["trial"]) == {1, 2}

    output = run_script("Failcheck.py", cwd=tmp_path)
    assert f"Total failures: {(results['status'] == 'FAIL').sum()}" in output
