"""News alignment (leakage) and cleaning tests."""

import numpy as np
import pandas as pd
import pytest

from kronos_cmaa.baselines.kronos_zs import Schedule
from kronos_cmaa.news.align import assign_windows
from kronos_cmaa.news.clean import canonical_url, clean, normalise_title

LAG = 15


def _origins(sched: Schedule, days) -> pd.Series:
    days = list(days)
    return pd.Series([sched.origin(d) for d in days], index=days)


def test_boundary_is_inclusive_after_the_lag():
    s = Schedule("utc", 288)
    o = _origins(s, pd.date_range("2024-03-01", periods=3, freq="D", tz="UTC"))
    d1 = o.index[1]
    seen = pd.Series(pd.to_datetime([
        o[d1] - pd.Timedelta("15min"),              # available exactly at the forecast time: usable
        o[d1] - pd.Timedelta("14min"),              # available 1 minute late: next day
        o[d1] - pd.Timedelta("24h") - pd.Timedelta("15min"),   # available exactly at the previous origin: previous day
    ], utc=True))
    got = assign_windows(seen, o, LAG, 24)
    assert list(got) == [d1, o.index[2], o.index[0]]


def test_no_headline_is_used_before_it_is_available():
    rng = np.random.default_rng(1)
    s = Schedule("ny1700", 276)
    days = pd.bdate_range("2024-01-02", "2024-06-28")
    o = _origins(s, days)
    seen = pd.Series(pd.Timestamp("2023-12-25", tz="UTC") + pd.to_timedelta(rng.integers(0, 190 * 24 * 60, 5000), unit="min"))
    seen = seen.dt.floor("15min")
    got = assign_windows(seen, o, LAG, 72)
    used = got.notna()
    avail = seen[used] + pd.Timedelta(minutes=LAG)
    origin_of_day = got[used].map(o)
    assert (avail <= origin_of_day).all()
    # ...and it is the earliest day it could be used for (windows do not skip headlines).
    prev = {d: o.iloc[i - 1] for i, d in enumerate(o.index) if i > 0}
    later = [d for d in got[used] if d in prev]
    mask = got[used].isin(later)
    assert (avail[mask] > got[used][mask].map(prev)).all()


def test_future_news_cannot_change_past_windows():
    s = Schedule("utc", 288)
    o = _origins(s, pd.date_range("2024-03-01", periods=10, freq="D", tz="UTC"))
    seen = pd.Series(pd.date_range("2024-02-28", "2024-03-12", freq="37min", tz="UTC"))
    cut = o.iloc[5]
    base = assign_windows(seen, o, LAG, 24)
    extra = pd.Series(pd.date_range(cut - pd.Timedelta("14min"), periods=3000, freq="3min"))
    both = pd.concat([seen, extra], ignore_index=True)
    got = assign_windows(both, o, LAG, 24)
    early = [d for d in o.index if o[d] <= cut]
    for d in early:
        assert (got == d).sum() == (base == d).sum()


def test_gold_weekend_news_goes_to_monday():
    s = Schedule("ny1700", 276)
    o = _origins(s, [pd.Timestamp("2024-07-11"), pd.Timestamp("2024-07-12"), pd.Timestamp("2024-07-15")])
    ny = lambda t: pd.Timestamp(t, tz="America/New_York").tz_convert("UTC")
    seen = pd.Series([ny("2024-07-12 09:00"), ny("2024-07-13 12:00"), ny("2024-07-14 16:40")])
    got = assign_windows(seen, o, LAG, 24)
    assert list(got) == [pd.Timestamp("2024-07-15")] * 3


def test_normalise_gdelt_title():
    assert normalise_title("Bitcoin Is Down 25 % From Its All - Time High . Here Why It Still a Buy . ") == \
        "Bitcoin Is Down 25% From Its All-Time High. Here Why It Still a Buy"
    assert normalise_title("Gold &amp; silver ( update )") == "Gold & silver (update)"


def test_canonical_url():
    a = canonical_url("https://www.Example.com/news/btc-rally/?utm=x#top")
    assert a == canonical_url("http://example.com/news/btc-rally") == canonical_url("https://m.example.com/news/btc-rally/amp")


def test_clean_dedup_keeps_first_sighting():
    t = pd.Timestamp("2024-03-01", tz="UTC")
    df = pd.DataFrame({
        "url": ["https://a.com/1", "https://www.a.com/1/", "https://b.com/x", "https://c.com/y", "https://d.com/z", "https://e.com/q"],
        "title": ["Bitcoin jumps after ETF news today", "Bitcoin jumps after ETF news today",
                  "Bitcoin Jumps After ETF News Today!", "Bitcoin jumps after ETF news today", "Short one", "Gold steadies as dollar slips back"],
        "seen_at": [t, t + pd.Timedelta("1h"), t + pd.Timedelta("2h"), t + pd.Timedelta("80h"), t, t],
    })
    out, rep = clean(df, ["bitcoin", "btc"], 4, 72)
    assert rep == {"raw": 6, "dropped_short_or_non_latin": 1, "dropped_same_url": 1, "dropped_syndicated": 1,
                   "kept": 3, "kept_title_match": 2}
    assert set(out["url"]) == {"https://a.com/1", "https://c.com/y", "https://e.com/q"}
