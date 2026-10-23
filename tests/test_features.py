"""Ported from the sibling tests/test_triggers.py (feature part) and
tests/test_lr_features.py (truncation test), commit 1c7094c."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard.features import (
    FEATURES,
    PROCESSED,
    SIBLING_FEATURES,
    add_trigger_features,
    build_feature_table,
    compare_with_sibling,
    load_iwm,
    market_regime,
)


def series(rows, name="A"):
    """rows: (open, high, low, close, volume); one business day apart."""
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
    frame["series"] = name
    frame["symbol"] = name
    frame["date"] = pd.bdate_range("2020-01-01", periods=len(rows))
    frame["sigma"] = 0.05
    return frame


def quiet(n, price=1.0, volume=1000):
    return [(price, price * 1.01, price * 0.99, price, volume)] * n


def test_breakout_level_excludes_day_t_and_rvol_uses_previous_median():
    rows = quiet(25) + [(1.0, 1.30, 1.0, 1.25, 5000)]
    f = add_trigger_features(series(rows), lookbacks=[20])
    last = f.iloc[-1]
    assert last["prior_high_20"] == pytest.approx(1.01)  # not today's 1.30
    assert last["rvol"] == pytest.approx(5.0)
    assert last["clv"] == pytest.approx(0.25 / 0.30)


def test_clv_undefined_on_flat_bar():
    f = add_trigger_features(series(quiet(25) + [(1, 1, 1, 1, 1000)]), lookbacks=[20])
    assert np.isnan(f["clv"].iloc[-1])


def test_no_column_reads_the_next_bar():
    rows = quiet(25) + [(1.0, 1.30, 1.0, 1.25, 5000)]
    full = add_trigger_features(series(rows), lookbacks=[20])
    cut = add_trigger_features(series(rows[:-1]), lookbacks=[20])
    pd.testing.assert_frame_equal(full.iloc[:-1], cut)


def synthetic(n=260, seed=0):
    rng = np.random.default_rng(seed)
    close = 2 * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    open_ = close * np.exp(rng.normal(0, 0.02, n))
    high = np.maximum(open_, close) * 1.03
    low = np.minimum(open_, close) * 0.97
    dates = pd.bdate_range("2019-01-01", periods=n)
    panel = pd.DataFrame(
        {
            "series": "A",
            "symbol": "A",
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.integers(1_000, 50_000, n).astype(float),
        }
    )
    universe = pd.DataFrame(
        {
            "series": "A",
            "date": dates,
            "close_raw": close,
            "median_dollar_volume": 1e6,
            "sigma": 0.05,
            "vol_rank": 1,
        }
    )
    regime = pd.Series(1.0, index=dates)
    return panel, universe, regime


def test_features_at_t_ignore_bars_after_t():
    panel, universe, regime = synthetic()
    t = 230
    before = build_feature_table(panel, universe, regime)
    changed = panel.copy()
    later = changed.index > t
    changed.loc[later, ["open", "high", "low", "close"]] *= 3.0
    changed.loc[later, "volume"] *= 10
    after = build_feature_table(changed, universe, regime)
    row = before["date"] == panel["date"].iat[t]
    pd.testing.assert_frame_equal(
        before.loc[row, FEATURES].reset_index(drop=True),
        after.loc[row, FEATURES].reset_index(drop=True),
    )
    assert before.loc[row, "dist_ma200"].notna().all()  # 231 bars >= 200


def test_compare_with_sibling_flags_nan_pattern_and_value_differences():
    panel, universe, regime = synthetic()
    table = build_feature_table(panel, universe, regime)
    same = compare_with_sibling(table, table)
    assert (same["nan_mismatch"] == 0).all() and (same["max_abs_diff"] == 0).all()
    other = table.copy()
    other.loc[100, "gap"] += 0.5
    other.loc[101, "clv"] = np.nan
    out = compare_with_sibling(table, other)
    assert out.loc["gap", "max_abs_diff"] == pytest.approx(0.5)
    assert out.loc["clv", "nan_mismatch"] == 1


@pytest.mark.skipif(not SIBLING_FEATURES.exists(), reason="snapshot not copied")
def test_ported_features_equal_sibling_table():
    """The 15 ported features reproduce the copied sibling table exactly."""
    panel = pd.read_parquet(
        PROCESSED / "daily_panel.parquet",
        columns=["series", "symbol", "date", "open", "high", "low", "close", "volume"],
    )
    universe = pd.read_parquet(PROCESSED / "universe.parquet")
    table = build_feature_table(panel, universe, market_regime(load_iwm()))
    pd.testing.assert_frame_equal(table, pd.read_parquet(SIBLING_FEATURES))
