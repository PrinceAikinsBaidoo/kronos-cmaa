"""FinBERT step: output order and label mapping (with a stand-in model), daily table and outage flag."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from kronos_cmaa.baselines.kronos_zs import Schedule
from kronos_cmaa.news.embed import LABELS, daily_table, encode


class _Tok:
    """Token ids = one id per word, plus [CLS] and [SEP]."""
    def __call__(self, batch, add_special_tokens=True, padding=False, truncation=False, max_length=None,
                 return_tensors=None):
        ids = [[101] + [len(w) for w in t.split()] + [102] for t in batch]
        if truncation:
            ids = [x[:max_length] for x in ids]
        if return_tensors != "pt":
            return {"input_ids": ids}
        n = max(map(len, ids))
        t = torch.tensor([x + [0] * (n - len(x)) for x in ids])
        return _Batch({"input_ids": t, "attention_mask": (t != 0).long()})


class _Batch(dict):
    def to(self, device):
        return self


class _Net:
    """Hidden state at [CLS] = (number of tokens, ...); logits order (neutral, positive, negative)."""
    config = SimpleNamespace(id2label={0: "neutral", 1: "positive", 2: "negative"}, hidden_size=4)

    def __call__(self, input_ids, attention_mask, output_hidden_states):
        n = attention_mask.sum(1).float()
        h = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
        h[:, 0, 0] = n
        logits = torch.stack([torch.zeros_like(n), n, -n], dim=1)  # more words -> more "positive"
        return SimpleNamespace(hidden_states=(h,), logits=logits)


def test_encode_keeps_input_order_and_maps_labels():
    titles = ["one two three four five six", "a b c d", "x y z w v u t s r q"]
    cls, probs, n_trunc = encode(titles, _Tok(), _Net(), max_tokens=8, batch_size=2, device="cpu", log_every=0)
    tokens = [min(len(t.split()) + 2, 8) for t in titles]
    assert cls[:, 0].tolist() == tokens                     # rows match the input order despite sorting
    assert n_trunc == 1                                     # only the 10-word title exceeds 8 tokens
    assert LABELS == ("positive", "negative", "neutral")
    assert np.allclose(probs.sum(1), 1)
    assert (probs[:, 0] > probs[:, 2]).all() and (probs[:, 1] < probs[:, 2]).all()


def test_daily_table_counts_and_outage_flag():
    days = pd.date_range("2025-06-12", "2025-07-04", freq="D", tz="UTC")
    sched = Schedule("utc", 288)
    origins = pd.Series([sched.origin(d) for d in days], index=days)
    df = pd.DataFrame({"day": [days[0], days[0], days[1], pd.NaT],
                       "p_positive": [0.6, 0.2, 0.5, 0.9], "p_negative": [0.2, 0.6, 0.1, 0.0],
                       "p_neutral": [0.2, 0.2, 0.4, 0.1]})
    out = daily_table(df, days, origins, ("2025-06-15", "2025-07-01"))
    assert out.loc[days[0], "n_headlines"] == 2 and out.loc[days[2], "n_headlines"] == 0
    assert out.loc[days[0], "net_sentiment"] == pytest.approx(0.0)
    assert out.loc[days[1], "net_sentiment"] == pytest.approx(0.4)
    # Window of day d is (d-1 00:00, d 00:00]. Outage covers June 15 00:00 to July 2 00:00.
    flagged = out.index[out["news_missing"]]
    assert flagged[0] == pd.Timestamp("2025-06-16", tz="UTC") and flagged[-1] == pd.Timestamp("2025-07-02", tz="UTC")


def test_gold_trading_days_use_ny_origin():
    days = pd.DatetimeIndex(["2025-06-13", "2025-06-16"])   # Friday, Monday (tz-naive trading days)
    sched = Schedule("ny1700", 276)
    origins = pd.Series([sched.origin(d) for d in days], index=days)
    df = pd.DataFrame({"day": [], "p_positive": [], "p_negative": [], "p_neutral": []})
    out = daily_table(df, days, origins, ("2025-06-15", "2025-07-01"))
    # Monday's window runs from Thursday 17:00 NY to Sunday 17:00 NY, which overlaps June 15.
    assert out["news_missing"].tolist() == [False, True]
