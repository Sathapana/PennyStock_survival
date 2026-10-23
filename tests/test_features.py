"""Ported from the sibling tests/test_triggers.py (feature part) and
tests/test_lr_features.py (truncation test), commit 1c7094c; Phase 3 tests for the
7 new features."""

import numpy as np
import pandas as pd
import pytest
import yaml

from penny_hazard.features import (
    FEATURES,
    PORTED_FEATURES,
    PROCESSED,
    ROOT,
    SIBLING_FEATURES,
    TALIB_FEATURES,
    VOLATILITY_FEATURES,
    add_talib_features,
    add_trigger_features,
    add_volatility_features,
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
    assert before.loc[row, FEATURES].notna().all(axis=None)  # all 22 warmed up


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
    """The 15 ported features reproduce the copied sibling table exactly (Phase 3 exit)."""
    panel = pd.read_parquet(
        PROCESSED / "daily_panel.parquet",
        columns=["series", "symbol", "date", "open", "high", "low", "close", "volume"],
    )
    universe = pd.read_parquet(PROCESSED / "universe.parquet")
    table = build_feature_table(panel, universe, market_regime(load_iwm()))
    columns = ["series", "symbol", "date", "bar", *PORTED_FEATURES]
    pd.testing.assert_frame_equal(table[columns], pd.read_parquet(SIBLING_FEATURES))


def test_feature_names_match_frozen_config():
    frozen = yaml.safe_load(
        (ROOT / "config" / "frozen.yaml").read_text(encoding="utf-8")
    )
    names = frozen["features"]
    assert names["ported"] == PORTED_FEATURES
    assert names["talib"] == TALIB_FEATURES
    assert names["volatility_dynamics"] == VOLATILITY_FEATURES
    assert len(FEATURES) == len(set(FEATURES)) == 22


def returns_panel(r):
    """One series whose log returns are r (the first bar has none)."""
    close = np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    return pd.DataFrame(
        {
            "series": "A",
            "date": pd.bdate_range("2019-01-01", periods=len(close)),
            "close": close,
        }
    )


def test_volatility_features_by_hand():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.05, 120)
    r[[70, 100, 110]] = [0.6, -0.5, 0.45]  # jumps inside the last 60 returns
    out = add_volatility_features(returns_panel(r))
    t = 115
    rets = r[:t]  # returns of bars 1..t (bar t has return r[t - 1])
    sigma = np.std(rets[-61:-1], ddof=1)  # the 60 returns before t
    assert out["sigma_60"].iat[t] == pytest.approx(sigma)
    assert out["sigma_10_over_60"].iat[t] == pytest.approx(
        np.std(rets[-11:-1], ddof=1) / sigma
    )
    assert out["jump_count_60"].iat[t] == np.sum(np.abs(rets[-60:]) > 3 * sigma)
    assert out["jump_count_60"].iat[t] >= 2
    assert out["max_abs_ret_z_20"].iat[t] == pytest.approx(
        np.max(np.abs(rets[-20:])) / sigma
    )
    assert np.isnan(out["jump_count_60"].iat[60])  # sigma needs 60 returns before t


def test_bollinger_width_by_hand_and_bounded_indicators():
    panel, _, _ = synthetic()
    out = add_talib_features(panel)
    window = panel["close"].to_numpy()[100:120]  # TA-Lib uses the population std
    expected = 4 * window.std(ddof=0) / window.mean()
    assert out["bb_width_20_2"].iat[119] == pytest.approx(expected, rel=1e-9)
    assert out[["adx_14", "mfi_14"]].stack().between(0, 100).all()


def test_new_features_are_scale_free():
    panel, _, _ = synthetic()
    scaled = panel.copy()
    scaled[["open", "high", "low", "close"]] *= 10.0
    scaled["volume"] /= 10.0
    a = add_volatility_features(add_talib_features(panel))
    b = add_volatility_features(add_talib_features(scaled))
    for name in TALIB_FEATURES + VOLATILITY_FEATURES:
        np.testing.assert_allclose(a[name], b[name], rtol=1e-7, atol=1e-10)


@pytest.mark.skipif(not SIBLING_FEATURES.exists(), reason="snapshot not copied")
def test_truncation_on_real_series():
    """Features at t are unchanged when every bar after t is deleted (Phase 3 exit)."""
    panel = pd.read_parquet(
        PROCESSED / "daily_panel.parquet",
        columns=["series", "symbol", "date", "open", "high", "low", "close", "volume"],
    )
    universe = pd.read_parquet(PROCESSED / "universe.parquet")
    regime = market_regime(load_iwm())
    rng = np.random.default_rng(7)
    chosen = rng.choice(universe["series"].unique(), size=25, replace=False)
    panel = panel[panel["series"].isin(chosen)]
    universe = universe[universe["series"].isin(chosen)]
    full = build_feature_table(panel, universe, regime)
    for name in chosen:
        days = universe.loc[universe["series"] == name, "date"]
        t = days.iloc[rng.integers(len(days))]
        cut_panel = panel[(panel["series"] != name) | (panel["date"] <= t)]
        cut_universe = universe[(universe["series"] != name) | (universe["date"] <= t)]
        short = build_feature_table(cut_panel, cut_universe, regime)
        a = full[(full["series"] == name) & (full["date"] == t)]
        b = short[(short["series"] == name) & (short["date"] == t)]
        pd.testing.assert_frame_equal(
            a[FEATURES].reset_index(drop=True), b[FEATURES].reset_index(drop=True)
        )


@pytest.mark.skipif(not SIBLING_FEATURES.exists(), reason="snapshot not copied")
def test_panel_sigma_equals_universe_sigma():
    panel = pd.read_parquet(
        PROCESSED / "daily_panel.parquet", columns=["series", "date", "close"]
    )
    universe = pd.read_parquet(
        PROCESSED / "universe.parquet", columns=["series", "date", "sigma"]
    )
    out = add_volatility_features(panel).merge(universe, on=["series", "date"])
    np.testing.assert_array_equal(out["sigma_60"].to_numpy(), out["sigma"].to_numpy())
