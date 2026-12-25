"""Evaluation periods. Validation runs never load anything after validation_end; test runs
load data up to test_end and forecast the test days with models fitted only on earlier days."""

from __future__ import annotations

import pandas as pd

PERIODS = ("validation", "test")


def period_bounds(sp: dict, period: str, tz) -> tuple[pd.Timestamp, pd.Timestamp]:
    if period == "validation":
        v0, v1 = pd.Timestamp(sp["validation_start"], tz=tz), pd.Timestamp(sp["validation_end"], tz=tz)
        assert v1 < pd.Timestamp(sp["test_start"], tz=tz)
        return v0, v1
    if period == "test":
        return pd.Timestamp(sp["test_start"], tz=tz), pd.Timestamp(sp["test_end"], tz=tz)
    raise ValueError(period)


def forecast_days(daily: pd.DataFrame, sp: dict, period: str):
    """(start, end, daily cut at end, scored days: not low quality and RV > 0)."""
    start, end = period_bounds(sp, period, daily.index.tz)
    daily = daily.loc[:end]                     # hard cut: nothing after the period
    window = daily.loc[start:end]
    dates = window.index[~window["low_quality"] & (window["rv"] > 0)]
    return start, end, daily, dates


def tag(period: str) -> str:
    return {"validation": "val", "test": "test"}[period]
