"""The headline rules in configs/news.yaml, checked on real headlines from the snapshot."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from kronos_cmaa.news.clean import clean, strip_site_suffix

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "news.yaml").read_text())
C = CFG["clean"]


def _rules(asset):
    return {"strip_site_suffix": C["strip_site_suffix"], "require_title_match": C["require_title_match"],
            **C["rules"][asset]}


def _run(asset, titles):
    df = pd.DataFrame({
        "url": [f"https://site{i}.com/a{i}" for i in range(len(titles))],
        "title": titles,
        "seen_at": pd.date_range("2024-01-01", periods=len(titles), freq="5D", tz="UTC"),
        "domain": "x.com",
    })
    out, rep = clean(df, CFG["title_keywords"][asset], C["min_title_words"], C["dedup_hours"], _rules(asset))
    return out, rep


@pytest.mark.parametrize("title,kept", [
    ("Bitcoin trades above $110,000 as US ETF inflows surge 85%", True),
    ("Bitcoin price hits $100,000 for the first time", True),
    ("First Mover Americas: BTC Is Little Changed Following Muted Asia Trading", True),
    ("Bitcoin and Bitcoin Cash rally after the Fed decision", True),       # still about bitcoin
    ("Bitcoin (BTC) price falls as post-election rally loses steam", True),
    ("Why Bitcoin Cash Slumped 5% Over This Weekend", False),             # another coin
    ("Wrapped Bitcoin Market Capitalization Hits $6.82 Billion (WBTC)", False),
    ("Huobi BTC (HBTC) Trading 2.4% Lower This Week", False),
    ("Bitcoin Gold Price Tops $24.07 on Top Exchanges (BTG)", False),
    ("Bitcoin Trading 0.2% Higher Over Last Week (BTC)", False),          # machine-written notice
    ("RSK Smart Bitcoin Price Reaches $71,079.33 on Top Exchanges (RBTC)", False),
    ("High-profile Twitter accounts hacked by crypto scammers", False),   # URL-only match
    # Widened rules (2026-12-24): more minor coins and token wrappers
    ("Bitcoin Latinum Launches To be World's Largest Insured Cryptocurrency", False),
    ("Hidigital btc (HDBTC) Reaches 24-Hour Volume of $36,275.18", False),
    ("Coinbase Wrapped BTC (CBBTC) Price Up 2.9% Over Last Week", False),
    ("Bitcoin Hyper (HYPER) presale passes $10 million", False),
    ("Best Crypto Presale Right Now? Bitcoin Hyper Emerges as a New Layer-2", False),
    ("Bitcoin Price Nears ATH as Bitcoin Minetrix ICO Edges Towards $12M", True),   # also names bitcoin
    ("Bitcoin Red (BTCRED) lists on a new exchange", False),
    # ... while ordinary words after "Bitcoin" and bitcoin businesses stay
    ("Bitcoin red flags: analysts warn of a leverage build-up", True),
    ("Bitcoin plus Ethereum ETFs draw record inflows", True),
    ("Bitcoin interest rate sensitivity is rising, says analyst", True),
    ("BlackRock's iShares Bitcoin Trust (IBIT) tops $50 billion in assets", True),
    ("Bitcoin Depot (BTM) expands its ATM network", True),
    # Widened rules: machine-written notices, also about BTC itself
    ("Bitcoin (BTC) Hits 24 Hour Trading Volume of $14.51 Billion", False),
    ("Bitcoin (BTC) Trading Up 4.3% This Week", False),
    ("Bitcoin Trading Down 2.8% Over Last 7 Days (BTC)", False),
    ("Bitcoin (BTC) Achieves Market Cap of $1,338.79 Billion", False),
    ("Bitcoin Plus 24 Hour Trading Volume Tops $9,914.00 (XBC)", False),
    ("HarryPotterObamaSonic10Inu (ERC-20) (BITCOIN) Self Reported Market Capitalization Tops $115.72 Million", False),
    ("Bitcoin Hits Record $145 Billion in 24-Hour Trading Volume amid Surge in Interest", True),
    ("Bitcoin plus Tesla equals a $1.5trn market bubble shunned by my ISA!", True),
    ("Bitcoin market cap hits $2 trillion as rally extends", True),      # human-written news
    ("Bitcoin price down 10% after Fed minutes spook markets", True),
])
def test_btc_rules(title, kept):
    out, _ = _run("BTCUSDT", [title])
    assert (len(out) == 1) is kept


@pytest.mark.parametrize("title,kept,local", [
    ("Gold futures settle at a more than 3-week low", True, False),
    ("Gold Price Forecast: XAU/USD finds buyers near $2,020, awaits US ADP jobs data", True, False),
    ("Bullion & Crude: Strong Dollar Weighs On Bullion And Crude Oil", True, False),
    ("Gold price increases Rs 150 to Rs 107,150 per tola", True, True),
    ("Gold prices in Dubai Today Monday October 28, 2024", True, True),
    ("Gold Rate Today: Check 22K, 24K gold prices in Delhi, Mumbai & Chennai", True, True),
    ("Daylight Bullion Van Robbery: IGP Directs CID To Take Over Investigation", False, None),
    ("Bullion vans: APC reacts to petition against Tinubu", False, None),
    ("Subscribe to the Gold Coast Bulletin", False, None),
])
def test_gold_rules(title, kept, local):
    out, _ = _run("XAUUSD", [title])
    assert (len(out) == 1) is kept
    if kept:
        assert bool(out["local_price_listing"].iloc[0]) is local


def test_site_suffix():
    assert strip_site_suffix("Stock Market Today: Dow Jones, S&P 500 Fall; Bitcoin Soars | Investor's Business Daily") \
        == "Stock Market Today: Dow Jones, S&P 500 Fall; Bitcoin Soars"
    assert strip_site_suffix("Bitcoin rallies | Reuters") == "Bitcoin rallies | Reuters"  # too little would remain
    out, rep = _run("BTCUSDT", ["3 Reasons to Buy Bitcoin With $10,000 | The Motley Fool"])
    assert out["title"].iloc[0] == "3 Reasons to Buy Bitcoin With $10,000" and rep["site_suffix_stripped"] == 1


def test_rules_are_optional():
    """Without rules, clean() behaves as before (URL-only rows are kept, flagged False)."""
    df = pd.DataFrame({"url": ["a.com/1"], "title": ["Global stocks rise on rate hopes today"],
                       "seen_at": [pd.Timestamp("2024-01-01", tz="UTC")], "domain": ["a.com"]})
    out, _ = clean(df, ["bitcoin", "btc"], 4, 72)
    assert len(out) == 1 and not out["title_match"].iloc[0]
