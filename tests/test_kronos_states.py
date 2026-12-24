"""Hidden-state extraction: same inputs as Kronos's own predictor, no look-ahead, and no
dependence on what else is in the batch. Uses a tiny randomly initialised Kronos."""

import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from kronos_cmaa.baselines.kronos_states import _prepare, encode_windows, extract_states  # noqa: E402
from kronos_cmaa.baselines.kronos_zs import KRONOS_DIR, Schedule  # noqa: E402

if not KRONOS_DIR.exists():
    pytest.skip("Kronos code not cloned", allow_module_level=True)
sys.path.insert(0, str(KRONOS_DIR))
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    tok = KronosTokenizer(d_in=6, d_model=16, n_heads=2, ff_dim=32, n_enc_layers=2, n_dec_layers=2,
                          ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0, s1_bits=4, s2_bits=4,
                          beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05, group_size=4).eval()
    model = Kronos(s1_bits=4, s2_bits=4, n_layers=2, d_model=16, n_heads=2, ff_dim=32, ffn_dropout_p=0.25,
                   attn_dropout_p=0.1, resid_dropout_p=0.25, token_dropout_p=0.1, learn_te=True).eval()
    return model, tok


def _bars(n_days=6, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-03-01", periods=288 * n_days, freq="5min", tz="UTC")
    c = 60000 * np.exp(np.cumsum(rng.normal(0, 1e-3, len(t))))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open_time": t, "open": o, "high": np.maximum(o, c) * 1.0005,
                         "low": np.minimum(o, c) * 0.9995, "close": c})


SCHED = Schedule("utc", 288)
DAYS = pd.date_range("2024-03-04", periods=3, freq="D", tz="UTC")


def test_prepare_matches_kronos_predictor(tiny):
    model, tok = tiny
    bars = _bars()
    ctx = bars.iloc[100:164]
    seen = {}
    pred = KronosPredictor(model, tok, device="cpu", max_context=512)

    def capture(x, x_stamp, y_stamp, pred_len, *a):
        seen["x"], seen["stamp"] = x, x_stamp
        return np.zeros((x.shape[0], pred_len, 6), dtype=np.float32)

    pred.generate = capture
    xt = ctx["open_time"].dt.tz_convert("UTC").dt.tz_localize(None).reset_index(drop=True)
    yt = pd.Series(pd.date_range(xt.iloc[-1] + pd.Timedelta("5min"), periods=3, freq="5min"))
    pred.predict_batch([ctx[["open", "high", "low", "close"]].reset_index(drop=True)], [xt], [yt], pred_len=3,
                       verbose=False)
    x, stamp = _prepare(ctx, 5.0)
    np.testing.assert_allclose(x, seen["x"][0], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(stamp, seen["stamp"][0])


def test_future_bars_do_not_change_states(tiny):
    model, tok = tiny
    bars = _bars()
    before = extract_states(bars, DAYS, SCHED, model, tok, context=128, batch=2, device="cpu", progress=False)
    t = SCHED.origin(DAYS[1])
    bad = bars.copy()
    m = bad["open_time"] >= t
    noise = np.random.default_rng(9).uniform(0.9, 1.1, (int(m.sum()), 1))
    bad.loc[m, ["open", "high", "low", "close"]] *= noise
    after = extract_states(bad, DAYS, SCHED, model, tok, context=128, batch=2, device="cpu", progress=False)
    pd.testing.assert_frame_equal(before.iloc[:2], after.iloc[:2])
    assert not np.allclose(before.iloc[2], after.iloc[2])  # day 3's context does include the change


def test_states_do_not_depend_on_batch(tiny):
    model, tok = tiny
    bars = _bars()
    a = extract_states(bars, DAYS, SCHED, model, tok, context=128, batch=1, device="cpu", progress=False)
    b = extract_states(bars, DAYS, SCHED, model, tok, context=128, batch=3, device="cpu", progress=False)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=0, atol=1e-5)


def test_deterministic_and_shaped(tiny):
    model, tok = tiny
    bars = _bars()
    w = [bars.iloc[:128], bars.iloc[50:178]]
    h1 = encode_windows(model, tok, w, "cpu")
    h2 = encode_windows(model, tok, w, "cpu")
    assert h1.shape == (2, 32)
    np.testing.assert_array_equal(h1, h2)
