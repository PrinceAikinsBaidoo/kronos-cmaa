"""Model Confidence Set and Holm correction."""

import numpy as np

from kronos_cmaa.evaluation import holm, mcs


def test_mcs_drops_a_clearly_worse_model_and_keeps_equal_ones():
    rng = np.random.default_rng(1)
    n = 600
    common = rng.normal(1.0, 0.5, n)
    L = np.column_stack([common + rng.normal(0, 0.1, n) for _ in range(3)] + [common + 0.3 + rng.normal(0, 0.1, n)])
    r = mcs(L, ["a", "b", "c", "bad"], alpha=0.10, reps=2000)
    assert "bad" not in r["set"] and r["p_values"]["bad"] < 0.01
    assert {"a", "b", "c"} <= set(r["set"])
    assert max(r["p_values"].values()) == 1.0


def test_mcs_is_reproducible():
    L = np.random.default_rng(2).normal(size=(200, 3)) ** 2
    assert mcs(L, list("xyz"), reps=500) == mcs(L, list("xyz"), reps=500)


def test_holm():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out == {"a": 0.03, "c": 0.06, "b": 0.06}
