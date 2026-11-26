"""Tests for linreg.py. Run with: python -m pytest -v"""
import numpy as np
import pytest

from linreg import (
    fit_closed_form,
    fit_gradient_descent,
    predict,
    mae,
    mse,
    rmse,
    r2_score,
    split_train_test,
)


def test_closed_form_finds_a_perfect_line():
    # Points that sit exactly on y = 3x + 2, so the answer must be w=3, b=2.
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 3 * x + 2
    w, b = fit_closed_form(x, y)
    assert w == pytest.approx(3.0)
    assert b == pytest.approx(2.0)


def test_closed_form_matches_hand_example():
    # Small example we can solve by hand: x mean = 2, y mean = 4,
    # sum((x-2)(y-4)) = 4, sum((x-2)^2) = 2, so w = 2 and b = 4 - 2*2 = 0.
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])
    w, b = fit_closed_form(x, y)
    assert w == pytest.approx(2.0)
    assert b == pytest.approx(0.0)


def test_gradient_descent_reaches_the_same_line():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 20, size=200)
    y = -800 * x + 18000 + rng.normal(0, 500, size=200)
    w_cf, b_cf = fit_closed_form(x, y)
    w_gd, b_gd, history = fit_gradient_descent(x, y, learning_rate=0.1, steps=2000)
    assert w_gd == pytest.approx(w_cf, rel=1e-3)
    assert b_gd == pytest.approx(b_cf, rel=1e-3)
    # The loss must go down while learning.
    assert history[-1] < history[0]


def test_predict():
    x = np.array([1.0, 2.0])
    assert predict(x, w=10.0, b=5.0) == pytest.approx([15.0, 25.0])


def test_error_metrics_on_known_numbers():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 30.0])  # errors: -2, +2, 0
    assert mae(y_true, y_pred) == pytest.approx(4 / 3)
    assert mse(y_true, y_pred) == pytest.approx(8 / 3)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(8 / 3))


def test_r2_perfect_and_baseline():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_score(y, y) == pytest.approx(1.0)                      # perfect model
    assert r2_score(y, np.full(4, y.mean())) == pytest.approx(0.0)  # just the mean


def test_split_sizes_and_same_result_with_same_seed():
    x = np.arange(100.0)
    y = x * 2
    a = split_train_test(x, y, test_ratio=0.2, seed=42)
    b = split_train_test(x, y, test_ratio=0.2, seed=42)
    x_train, x_test, y_train, y_test = a
    assert len(x_train) == 80 and len(x_test) == 20
    assert np.array_equal(a[0], b[0])               # same seed -> same split
    assert set(x_train).isdisjoint(set(x_test))     # no row in both parts
    assert np.array_equal(y_train, x_train * 2)     # x and y stay paired
