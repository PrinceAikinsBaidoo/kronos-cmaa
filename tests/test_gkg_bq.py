import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from kronos_cmaa.news.gkg_bq import query, title_pattern, to_asset_table, url_pattern

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "news.yaml").read_text())
BTC, XAU = CFG["title_keywords"]["BTCUSDT"], CFG["title_keywords"]["XAUUSD"]


@pytest.mark.parametrize("title,btc,xau", [
    ("Bitcoin bursts above $68,000, record high comes into view", True, False),
    ("BTC liquidation levels", True, False),
    ("Bitcoinist launches new app", False, False),          # whole words only
    ("Gold price forecast: XAU/USD flirts with record highs", False, True),
    ("Spot gold steadies as dollar slips", False, True),
    ("Subscribe to the Gold Coast Bulletin", False, False),  # bare "gold" is not enough
    ("Kempsey laneway project wins gold", False, False),
    ("Bullion banks brace for volatility", False, True),
    ("Bitcoin and gold prices both rally", True, True),
])
def test_title_filters(title, btc, xau):
    assert bool(re.search(title_pattern(BTC), title.lower())) is btc
    assert bool(re.search(title_pattern(XAU), title.lower())) is xau


def test_url_filter_uses_separators():
    assert re.search(url_pattern(XAU), "https://example.com/markets/gold-price-hits-record")
    assert re.search(url_pattern(BTC), "https://example.com/2024/03/bitcoin-hits-68000")
    assert not re.search(url_pattern(XAU), "https://goldcoastbulletin.com.au/news/gold-coast")


def test_query_is_bounded_english_and_capped():
    sql = query(CFG)
    assert "_PARTITIONTIME >= TIMESTAMP('2019-01-01')" in sql
    assert "_PARTITIONTIME < TIMESTAMP('2026-12-01')" in sql
    assert "TranslationInfo IS NULL OR TranslationInfo = ''" in sql
    assert int(CFG["bigquery"]["max_bytes_billed"]) <= 0.6 * 2 ** 40


def test_asset_table_layout_and_selection():
    raw = pd.DataFrame({
        "DATE": [20240304120000, 20240304114500, 20240304121500],
        "url": ["a.com/x", "b.com/bitcoin-up", "c.com/gold"],
        "domain": ["a.com", "b.com", None],
        "title": ["Spot gold rises", "Markets today", "Bitcoin falls"],
        "title_btcusdt": [False, False, True], "url_btcusdt": [False, True, False],
        "title_xauusd": [True, False, False], "url_xauusd": [False, False, False],
    })
    btc = to_asset_table(raw, "BTCUSDT")
    assert list(btc["url"]) == ["b.com/bitcoin-up", "c.com/gold"]  # sorted by time
    assert list(btc["selected_by_title"]) == [False, True]
    assert btc["seen_at"].iloc[0] == pd.Timestamp("2024-03-04 11:45", tz="UTC")
    xau = to_asset_table(raw, "XAUUSD")
    assert list(xau["title"]) == ["Spot gold rises"]
    assert {"url", "title", "seen_at", "domain", "language", "source_country", "window_capped"} <= set(btc.columns)
