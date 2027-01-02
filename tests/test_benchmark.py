"""Run each optimizer, and the command line, on small problems."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from benchmark_config import base_optimizer_params, get_benchmark_configs
from conftest import REPO_ROOT
from optimizers import AdaptiveOptimizer
from run_benchmark import run_single_trial

SPHERE = get_benchmark_configs()["Sphere_2D"]


# Optimizers whose trials crash today. The marker is strict: once one works, its
# test fails until the name is removed from this set.
KNOWN_CRASHES = set()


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
        "budget": optimizer["budget"],
    })
    assert result["status"] == "PASS", result["error"]
    assert result["final_val"] < start_value


def run_trial(config, opt_name, **overrides):
    optimizer = config["optimizers"][opt_name]
    np.random.seed(0)
    return run_single_trial({
        "func_name_dim": "test",
        "dim": config["dim"],
        "opt_name": opt_name,
        "trial_num": 1,
        "obj_func": optimizer["func"],
        "grad_func": config["grad"],
        "true_min_val": config["true_min_val"],
        "start_range": config["start_range"],
        "opt_class": optimizer["class"],
        "opt_params": optimizer["params"],
        "budget": optimizer["budget"],
        **overrides,
    })


@pytest.mark.parametrize("opt_name", ["Powell", "Nelder-Mead", "COBYLA", "CMA-ES", "DE"])
def test_large_finite_values_do_not_fail_a_trial(opt_name):
    # Ellipsoid exceeds 1e6 inside its normal search range.
    result = run_trial(get_benchmark_configs()["Ellipsoid_5D"], opt_name)
    assert result["status"] == "PASS", result["error"]


@pytest.mark.parametrize("opt_name", ["Powell", "CMA-ES", "DE"])
@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_non_finite_objective_fails_the_trial(opt_name, value):
    result = run_trial(SPHERE, opt_name, obj_func=lambda x: value)
    assert result["status"] == "FAIL"


def test_adaptive_moves_to_the_best_probed_point():
    probes = []

    def steep(x):  # A large gradient, where only some of the probes used to count.
        value = 1000 * np.sum(x ** 2)
        probes.append((value, x.copy()))
        return value

    np.random.seed(0)
    opt = AdaptiveOptimizer(steep, lambda x: 2000 * x, step_size=0.05)
    history, _ = opt.optimize(np.array([3.0, 3.0]), 2)
    best_first_probe = min(probes[:20], key=lambda probe: probe[0])[1]
    np.testing.assert_allclose(history[1][0], best_first_probe)


def run_script(name, *args, cwd):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / name), *args],
        cwd=cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_command_line_saves_results_that_failcheck_reads(tmp_path):
    run_script("run_benchmark.py", "--optimizer", "GD", "Powell", "--num-starts", "2", "--dim", "2",
               "--num-workers", "1", "--output", "benchmark_results_test.csv", cwd=tmp_path)
    results = pd.read_csv(tmp_path / "benchmark_results" / "benchmark_results_test.csv")
    assert set(results["optimizer"]) == {"GD", "Powell"}
    assert set(results["trial"]) == {1, 2}

    # The newest file counts, whatever name --output gave it.
    (tmp_path / "benchmark_results" / "benchmark_results_test.csv").rename(tmp_path / "benchmark_results" / "mine.csv")
    output = run_script("Failcheck.py", cwd=tmp_path)
    assert "mine.csv" in output
    assert f"Total failures: {(results['status'] == 'FAIL').sum()}" in output


@pytest.mark.parametrize("command", [["run_benchmark.py"], ["Main.py", "benchmark"]])
def test_function_filter(command, tmp_path):
    run_script(*command, "--function", "Sphere", "Branin2D", "--optimizer", "GD", "--dim", "2", "5",
               "--num-workers", "1", "--output", "filtered.csv", cwd=tmp_path)
    results = pd.read_csv(tmp_path / "benchmark_results" / "filtered.csv")
    # ShiftedSphere and HybridSphereRastrigin must not match "Sphere".
    assert set(results["function_name"]) == {
        "Sphere_2D", "Sphere_5D", "Branin2D_2D"}


def test_unknown_function_is_rejected(tmp_path):
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run_benchmark.py"), "--function", "Spheer"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 2
    assert "Spheer" in result.stderr


@pytest.mark.parametrize("args", [["--optimizer", "Powel"], ["--dim", "3"]])
def test_unknown_choices_are_rejected(args, tmp_path):
    result = subprocess.run([sys.executable, str(REPO_ROOT / "run_benchmark.py"), *args],
                            cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 2
    assert args[1] in result.stderr
