import numpy as np
import pytest

from benchmark_functions import quartic_with_noise_nd
from safe_wrappers import safe_function_wrapper, safe_gradient_wrapper, safe_scalar_func


def test_quartic_noise_stays_between_zero_and_one():
    values = [quartic_with_noise_nd(np.zeros(3)) for _ in range(100)]
    assert 0 <= min(values) < max(values) < 1


@pytest.mark.parametrize("bad_result", [np.nan, np.inf])
def test_wrappers_replace_non_finite_results(bad_result):
    x = np.ones(2)
    assert safe_function_wrapper(lambda _: bad_result)(x) == np.inf
    assert safe_scalar_func(lambda _: bad_result)(x) == np.inf
    np.testing.assert_array_equal(
        safe_gradient_wrapper(lambda v: np.full_like(v, bad_result))(x), np.zeros(2))


def test_wrappers_survive_exceptions():
    def broken(_):
        raise ValueError("broken")

    x = np.ones(2)
    assert safe_function_wrapper(broken)(x) == np.inf
    assert safe_scalar_func(broken)(x) == np.inf
    np.testing.assert_array_equal(safe_gradient_wrapper(broken)(x), np.zeros(2))


def test_wrappers_pass_valid_results_through():
    x = np.array([1.0, 2.0])
    assert safe_function_wrapper(np.sum)(x) == 3.0
    assert safe_scalar_func(np.sum)(x) == 3.0
    np.testing.assert_array_equal(safe_gradient_wrapper(lambda v: 2 * v)(x), 2 * x)
