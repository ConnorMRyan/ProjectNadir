"""Checks that the known minimums and dimensions used for scoring are correct."""
import numpy as np
import pytest
from scipy.optimize import minimize

from benchmark_config import function_properties, get_benchmark_configs

CONFIGS = get_benchmark_configs()
NOISY = {"QuarticNoise"}
NOISE_FREE = [k for k in CONFIGS if k.rsplit("_", 1)[0] not in NOISY]
TOL = 1e-6


def best_by_coordinate(func, x, lower, upper, sweeps=2):
    """Minimise one coordinate at a time on a fine grid; exact up to polishing for separable functions."""
    grid = np.linspace(lower, upper, 4001)
    x = x.copy()
    for _ in range(sweeps):
        for i in range(len(x)):
            trials = np.repeat(x[None, :], len(grid), axis=0)
            trials[:, i] = grid
            x = trials[np.argmin([func(t) for t in trials])].copy()
    result = minimize(func, x, method="Powell", options={"xtol": 1e-10, "ftol": 1e-14})
    return min(func(x), float(result.fun))


@pytest.mark.parametrize("key", NOISE_FREE)
def test_never_scores_below_stated_minimum(key):
    cfg = CONFIGS[key]
    lower, upper = cfg["start_range"]
    rng = np.random.default_rng(0)
    # Several optimizers are unbounded, so look well outside the start range too.
    width = upper - lower
    for scale in (0, 1, 10):
        points = rng.uniform(lower - scale * width, upper + scale * width, size=(2000, cfg["dim"]))
        assert min(cfg["func"](p) for p in points) >= cfg["true_min_val"] - TOL

    start = rng.uniform(lower, upper, size=cfg["dim"])
    assert best_by_coordinate(cfg["func"], start, lower - width, upper + width) >= cfg["true_min_val"] - TOL


@pytest.mark.parametrize("key", [k for k in NOISE_FREE if CONFIGS[k]["true_min_pos"] is not None])
def test_stated_minimum_is_reached_at_stated_position(key):
    cfg = CONFIGS[key]
    # Schwefel's usual constant 418.9829 leaves about 1.3e-5 per dimension.
    assert cfg["func"](cfg["true_min_pos"]) == pytest.approx(cfg["true_min_val"], abs=1e-3)


@pytest.mark.parametrize("key", [k for k in CONFIGS if k.startswith("Michalewicz")])
def test_michalewicz_minimum_is_reachable(key):
    cfg = CONFIGS[key]
    best = best_by_coordinate(cfg["func"], np.full(cfg["dim"], 1.5), *cfg["start_range"])
    assert best == pytest.approx(cfg["true_min_val"], abs=1e-6)


def test_branin_minimum_is_reached():
    cfg = CONFIGS["Branin2D_2D"]
    assert cfg["func"](np.array([np.pi, 2.275])) == pytest.approx(cfg["true_min_val"], abs=1e-6)


@pytest.mark.parametrize("key", NOISE_FREE)
def test_domain_edges_can_be_scored(key):
    # run_benchmark.py evaluates the final position with every floating point error raised.
    cfg = CONFIGS[key]
    with np.errstate(all="raise"):
        for edge in cfg["start_range"]:
            assert np.isfinite(cfg["func"](np.full(cfg["dim"], float(edge))))


def test_dimensions():
    dims = {name: [c["dim"] for k, c in CONFIGS.items() if k.rsplit("_", 1)[0] == name] for name in function_properties}
    assert dims.pop("Branin2D") == [2]
    assert all(d == [2, 5, 10, 20] for d in dims.values())
