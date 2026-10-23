"""WTTE-RNN input sequences: hand values, truncation, series cuts."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard.sequences import WINDOW, SequenceStore, bar_channels, build_sequences

ROOT = __import__("pathlib").Path(__file__).parents[1]
PANEL = ROOT / "data" / "processed" / "daily_panel.parquet"


def synthetic_panel(n_bars=120, series=("A", "B"), seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_bars)
    parts = []
    for s in series:
        close = 2 * np.exp(np.cumsum(rng.normal(0, 0.05, n_bars)))
        open_ = close * np.exp(rng.normal(0, 0.02, n_bars))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.03, n_bars)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.03, n_bars)))
        parts.append(
            pd.DataFrame(
                {
                    "series": s,
                    "date": dates,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "dollar_volume": rng.lognormal(12, 1, n_bars),
                }
            )
        )
    iwm_dates = pd.bdate_range("2019-09-01", periods=n_bars + 120)
    iwm = pd.DataFrame(
        {
            "date": iwm_dates,
            "close": 150 * np.exp(np.cumsum(rng.normal(0, 0.01, len(iwm_dates)))),
        }
    )
    return pd.concat(parts, ignore_index=True), iwm


def keys_at(panel, series, bar, sigma=0.05):
    rows = panel[panel["series"] == series].sort_values("date")
    return pd.DataFrame(
        {"series": [series], "date": [rows["date"].iloc[bar]], "sigma": [sigma]}
    )


def test_channels_match_hand_computation():
    panel, iwm = synthetic_panel()
    keys = keys_at(panel, "A", 80, sigma=0.04)
    x = build_sequences(bar_channels(panel), iwm, keys)[0]
    a = panel[panel["series"] == "A"].reset_index(drop=True)
    win = a.iloc[80 - WINDOW + 1 : 81]
    prev = a["close"].iloc[80 - WINDOW : 80].to_numpy()
    np.testing.assert_allclose(
        x[:, 0],
        np.clip(np.log(win["close"].to_numpy() / prev) / 0.04, -10, 10),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        x[:, 1],
        np.clip(np.log(win["high"] / win["low"]).to_numpy() / 0.04, 0, 10),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        x[:, 3],
        np.clip(np.log(win["open"].to_numpy() / prev) / 0.04, -10, 10),
        rtol=1e-5,
    )
    dv = win["dollar_volume"].to_numpy()
    np.testing.assert_allclose(
        x[:, 4], np.clip(np.log(dv / np.median(dv)), -5, 5), rtol=1e-5, atol=1e-6
    )
    i = iwm.assign(r=np.log(iwm["close"] / iwm["close"].shift()))
    sig = i.loc[i["date"] <= win["date"].iloc[-1], "r"].iloc[-WINDOW:].std()
    r = i.set_index("date")["r"].reindex(win["date"]).to_numpy()
    np.testing.assert_allclose(x[:, 5], np.clip(r / sig, -10, 10), rtol=1e-5)
    assert x.shape == (WINDOW, 6) and np.isfinite(x).all()


def test_truncation_after_t_leaves_sequence_unchanged():
    panel, iwm = synthetic_panel()
    for series, bar in [("A", 60), ("A", 95), ("B", 119)]:
        keys = keys_at(panel, series, bar)
        t = keys["date"].iloc[0]
        full = build_sequences(bar_channels(panel), iwm, keys)
        cut = build_sequences(
            bar_channels(panel[panel["date"] <= t]), iwm[iwm["date"] <= t], keys
        )
        np.testing.assert_array_equal(full, cut)


def test_window_never_crosses_a_series_start():
    panel, iwm = synthetic_panel()
    with pytest.raises(ValueError):
        build_sequences(bar_channels(panel), iwm, keys_at(panel, "B", WINDOW - 1))
    x = build_sequences(bar_channels(panel), iwm, keys_at(panel, "B", WINDOW, 0.05))[0]
    b = panel[panel["series"] == "B"].reset_index(drop=True)
    assert x[0, 0] == pytest.approx(
        np.log(b["close"][1] / b["close"][0]) / 0.05, rel=1e-5
    )


def test_store_lookup_follows_frame_order():
    panel, iwm = synthetic_panel()
    keys = pd.concat(
        [keys_at(panel, "A", 70), keys_at(panel, "B", 90)], ignore_index=True
    )
    store = SequenceStore.build(panel, iwm, keys)
    frame = keys.iloc[::-1].set_axis([7, 3])
    np.testing.assert_array_equal(store.rows(frame), [1, 0])
    with pytest.raises(KeyError):
        store.rows(keys.assign(series="Z"))


@pytest.mark.skipif(not PANEL.exists(), reason="copied data not present")
def test_truncation_on_real_series():
    from penny_hazard.features import load_iwm

    panel = pd.read_parquet(
        PANEL,
        columns=["series", "date", "open", "high", "low", "close", "dollar_volume"],
    )
    universe = pd.read_parquet(
        ROOT / "data" / "processed" / "universe.parquet",
        columns=["series", "date", "sigma"],
    )
    channels = bar_channels(panel)
    members = universe.merge(channels[["series", "date", "bar"]], on=["series", "date"])
    members = members[members["bar"] >= 80].dropna(subset=["sigma"])
    sample = members.sample(25, random_state=0)
    iwm = load_iwm()
    full = build_sequences(channels, iwm, sample)
    for i, row in enumerate(sample.itertuples()):
        cut_panel = panel[(panel["series"] == row.series) & (panel["date"] <= row.date)]
        cut = build_sequences(
            bar_channels(cut_panel), iwm[iwm["date"] <= row.date], sample.iloc[[i]]
        )
        np.testing.assert_array_equal(full[i], cut[0])
