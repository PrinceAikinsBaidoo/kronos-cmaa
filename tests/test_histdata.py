"""Gold data: HistData clock conversion, 5-minute aggregation and the New York trading day."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.data.histdata import load_file, to_5min
from kronos_cmaa.targets import daily_realized_variance, trading_day


def _zip(tmp_path, rows):
    body = "\n".join(f"{ts};{p};{p};{p};{p};0" for ts, p in rows)
    path = tmp_path / "x.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("DAT_ASCII_XAUUSD_M1_X.csv", body)
    return path


@pytest.mark.parametrize("file_clock, utc", [
    # 08:30 New York releases, as they appear on the HistData clock (London time minus 5h).
    ("20240711 083000", "2024-07-11 12:30"),  # summer: both on daylight time
    ("20240111 083000", "2024-01-11 13:30"),  # winter: both on standard time
    ("20241101 073000", "2024-11-01 12:30"),  # Europe back on standard time, US not yet
    ("20240312 073000", "2024-03-12 12:30"),  # US on daylight time, Europe not yet
])
def test_histdata_clock_is_london_minus_5h(tmp_path, file_clock, utc):
    out = load_file(_zip(tmp_path, [(file_clock, 2000.0)]))
    assert out["open_time"].iloc[0] == pd.Timestamp(utc, tz="UTC")


def test_to_5min_aligns_and_keeps_gaps():
    t = pd.to_datetime(["2024-01-02 10:00", "2024-01-02 10:03", "2024-01-02 10:04",
                        "2024-01-02 10:15"], utc=True)
    m1 = pd.DataFrame({"open_time": t, "open": [1, 2, 3, 4.0], "high": [1, 5, 3, 4.0],
                       "low": [1, 2, 0.5, 4.0], "close": [1, 2, 3, 4.0]})
    b = to_5min(m1)
    assert list(b["open_time"]) == list(pd.to_datetime(["2024-01-02 10:00", "2024-01-02 10:15"], utc=True))
    first = b.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"], first["n_1m"]) == (1, 5, 0.5, 3, 3)


def test_ny1700_trading_day():
    ny = pd.DatetimeIndex(pd.to_datetime([
        "2024-07-07 18:00",  # Sunday open -> Monday
        "2024-07-08 16:55",  # Monday before the break -> Monday
        "2024-07-08 18:00",  # Monday evening -> Tuesday
        "2024-12-06 16:55",  # Friday in winter -> Friday
    ])).tz_localize("America/New_York").tz_convert("UTC")
    got = trading_day(ny, "ny1700")
    assert list(got) == list(pd.to_datetime(["2024-07-08", "2024-07-08", "2024-07-09", "2024-12-06"]))


def test_gap_return_kept_out_of_rv_but_in_daily_return():
    # Two sessions, each starting with a jump across the break.
    ny = pd.date_range("2024-07-08 18:00", periods=4, freq="5min").append(
        pd.date_range("2024-07-09 18:00", periods=4, freq="5min"))
    t = ny.tz_localize("America/New_York").tz_convert("UTC")
    close = np.array([100, 101, 100, 101, 110, 111, 110, 111.0])
    out = daily_realized_variance(pd.DataFrame({"open_time": t, "close": close}), 1, "ny1700")
    r = np.diff(np.log(close))
    day2 = out.loc["2024-07-10"]
    assert day2["ret_gap"] == pytest.approx(r[3])          # 101 -> 110 across the break
    assert day2["rv"] == pytest.approx(np.sum(r[4:] ** 2))  # in-session moves only
    assert day2["ret"] == pytest.approx(np.sum(r[3:]))      # close to close


def test_patch_fills_only_missing_minutes_inside_window():
    from kronos_cmaa.data.histdata import apply_patch
    t = lambda xs: pd.to_datetime(xs, utc=True)
    m1 = pd.DataFrame({"open_time": t(["2023-03-01 10:00", "2023-03-01 10:02"]),
                       "open": 1.0, "high": 1.0, "low": 1.0, "close": [1.0, 3.0]})
    patch = pd.DataFrame({"open_time": t(["2023-03-01 10:00", "2023-03-01 10:01", "2024-01-05 10:00"]),
                          "open": 9.0, "high": 9.0, "low": 9.0, "close": [9.0, 2.0, 9.0]})
    out = apply_patch(m1, patch, "2023-01-01", "2023-12-31")
    assert list(out["close"]) == [1.0, 2.0, 3.0]          # original kept, gap filled, outside window ignored
    assert list(out["patched"]) == [False, True, False]
    b = to_5min(out)
    assert (b["n_1m"].iloc[0], b["n_1m_patch"].iloc[0]) == (3, 1)
