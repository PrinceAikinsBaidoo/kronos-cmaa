import numpy as np
import pytest

from kronos_cmaa.evaluation import diebold_mariano, qlike


def test_qlike_zero_at_perfect_forecast_and_positive_otherwise():
    rv = np.array([1e-4, 4e-4])
    assert qlike(rv, rv) == pytest.approx([0, 0])
    assert (qlike(rv, rv * 2) > 0).all() and (qlike(rv, rv / 2) > 0).all()


def test_dm_detects_clearly_better_model():
    rng = np.random.default_rng(0)
    base = rng.exponential(1, 500)
    res = diebold_mariano(base, base + 0.5 + rng.normal(0, 0.1, 500))
    assert res["stat"] < -5 and res["p_value"] < 1e-6


def test_dm_no_difference_on_exchangeable_losses():
    rng = np.random.default_rng(1)
    a, b = rng.exponential(1, 2000), rng.exponential(1, 2000)
    assert diebold_mariano(a, b)["p_value"] > 0.01
