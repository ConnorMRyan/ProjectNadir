"""Compare every hand-written gradient with a central finite difference."""
import numpy as np
import pytest

from benchmark_config import function_properties

DIMENSIONS = [2, 5, 10]
STEP = 1e-6
TOLERANCE = 1e-5


def numerical_gradient(func, x):
    grad = np.zeros_like(x)
    for i in range(len(x)):
        offset = np.zeros_like(x)
        offset[i] = STEP
        # Reseed so that QuarticNoise adds the same noise to both evaluations.
        np.random.seed(0)
        above = func(x + offset)
        np.random.seed(0)
        below = func(x - offset)
        grad[i] = (above - below) / (2 * STEP)
    return grad


def assert_gradient_matches(name, x):
    props = function_properties[name]
    expected = numerical_gradient(props["func"], x)
    actual = props["grad"](x.copy())
    error = np.linalg.norm(actual - expected) / max(1.0, np.linalg.norm(expected))
    assert error < TOLERANCE, f"{name} at {x}: gradient {actual}, numerical {expected}"


@pytest.mark.parametrize("name, dim", [
    (name, dim)
    for name, props in function_properties.items() if props["grad"] is not None
    for dim in props.get("dims", DIMENSIONS)
])
def test_gradient_matches_finite_difference(name, dim):
    rng = np.random.default_rng(0)
    low, high = function_properties[name]["start_range"]
    for _ in range(10):
        assert_gradient_matches(name, rng.uniform(low, high, size=dim))


def test_griewank_gradient_where_a_cosine_is_zero():
    # Random points never land here, where dividing by the cosine breaks down.
    assert_gradient_matches("Griewank", np.array([np.pi / 2, 0.5, 1.0]))
