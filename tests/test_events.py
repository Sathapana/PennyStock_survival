"""Events and landmarks (PROJECT.md section 4), written before events.py."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard.events import (
    add_dead_series_events,
    assign_periods,
    build_landmarks,
    crash_threshold,
    first_passage,
    forward_paths,
    liquidity_death,
)

H = 20
LOG70 = np.log(0.70)


def one(c0, closes, lows=None, threshold=LOG70, horizon=H):
    """First passage for a single landmark; closes/lows are prices at t+1, t+2, ..."""
    pad = np.full(horizon, np.nan)
    fwd_close = pad.copy()
    fwd_close[: len(closes)] = np.log(closes)
    fwd_low = None
    if lows is not None:
        fwd_low = pad.copy()
        fwd_low[: len(lows)] = np.log(lows)
    t, event = first_passage(
        np.log([c0]), fwd_close[None, :], np.array([threshold]), fwd_low=fwd_low
    )
    return int(t[0]), bool(event[0])


def test_crash_on_first_bar():
    assert one(1.0, [0.6] + [0.6] * 19) == (1, True)


def test_crash_on_last_bar():
    assert one(1.0, [1.0] * 19 + [0.69]) == (20, True)


def test_threshold_is_inclusive():
    assert one(1.0, [0.7] + [1.0] * 19) == (1, True)


def test_no_crash_is_censored_at_horizon():
    assert one(1.0, [0.9, 1.1] * 10) == (20, False)


def test_series_ends_inside_window_is_censored_at_last_bar():
    assert one(1.0, [0.95] * 5) == (5, False)


def test_no_bar_after_t_is_censored_at_zero():
    assert one(1.0, []) == (0, False)


def test_peak_after_t_counts():
    # rises to 2.0 at k=3, then 1.3 at k=6: -35% from the running peak, above t's close
    closes = [1.2, 1.5, 2.0, 1.8, 1.6, 1.3] + [1.3] * 14
    assert one(1.0, closes) == (6, True)


def test_peak_never_before_t():
    # build a real series: high before t, landmark at a low price, flat afterwards
    closes = [3.0] * 90 + [1.0] * 30
    panel = _panel(closes)
    universe = _universe(panel, [95])
    lm = build_landmarks(panel, universe, horizon=H, min_prior_bars=80)
    paths = forward_paths(panel, lm, horizon=H)
    t, event = first_passage(paths["c0"], paths["close"], np.full(1, LOG70))
    assert (t[0], event[0]) == (20, False)


def test_low_based_detects_intraday_crash_close_does_not():
    closes = [1.0] * 20
    lows = [1.0, 1.0, 0.6] + [1.0] * 17
    assert one(1.0, closes) == (20, False)
    assert one(1.0, closes, lows=lows) == (3, True)


def test_low_is_compared_with_peak_of_earlier_closes():
    # bar 2 closes at a new peak 1.5 but its low 1.0 is above 0.7 x 1.2 (earlier peak)
    closes = [1.2, 1.5] + [1.5] * 18
    lows = [1.2, 1.0] + [1.5] * 18
    assert one(1.0, closes, lows=lows) == (20, False)


def test_shorter_horizon_truncates():
    closes = [1.0] * 12 + [0.5] + [0.5] * 7
    assert one(1.0, closes, horizon=H) == (13, True)
    assert one(1.0, closes[:10], horizon=10) == (10, False)


def test_crash_threshold_values():
    sigma = np.array([0.05, 0.10])
    e1 = crash_threshold("E1", sigma, horizon=20, kappa=2.0)
    np.testing.assert_allclose(e1, -2.0 * sigma * np.sqrt(20))
    np.testing.assert_allclose(crash_threshold("E2", sigma, horizon=20), LOG70)
    np.testing.assert_allclose(crash_threshold("E2b", sigma, horizon=20), np.log(0.5))
    with pytest.raises(ValueError):
        crash_threshold("E9", sigma, horizon=20)


def _panel(closes, series="A", symbol=None, start="2018-01-01", dollar_volume=1e6):
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {
            "series": series,
            "symbol": symbol or series,
            "date": pd.bdate_range(start, periods=n),
            "open": closes,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "vwap": closes,
            "close_raw": closes,
            "dollar_volume": dollar_volume,
        }
    )


def _universe(panel, positions, sigma=0.05):
    rows = panel.iloc[positions]
    return pd.DataFrame(
        {"series": rows["series"], "date": rows["date"], "sigma": sigma}
    ).reset_index(drop=True)


def test_landmarks_need_min_prior_bars_and_membership():
    panel = _panel([1.0] * 120)
    universe = _universe(panel, [10, 79, 80, 100])
    lm = build_landmarks(panel, universe, horizon=H, min_prior_bars=80)
    assert lm["bar"].tolist() == [80, 100]
    assert lm["n_follow"].tolist() == [20, 19]  # bar 100: bars 101..119
    assert lm["window_end"].iloc[1] == panel["date"].iloc[119]
    assert lm["window_end"].iloc[0] == panel["date"].iloc[100]


def test_forward_path_never_crosses_into_next_series():
    first = _panel([1.0] * 90, series="X~1", symbol="X")
    second = _panel([0.1] * 30, series="X~2", symbol="X", start="2019-01-01")
    panel = pd.concat([first, second], ignore_index=True)
    lm = build_landmarks(panel, _universe(panel, [85]), horizon=H, min_prior_bars=80)
    paths = forward_paths(panel, lm, horizon=H)
    assert lm["n_follow"].item() == 4
    assert np.isnan(paths["close"][0, 4:]).all()
    t, event = first_passage(paths["c0"], paths["close"], np.full(1, LOG70))
    assert (t[0], event[0]) == (4, False)


def test_forward_paths_shapes_and_values():
    closes = np.linspace(1, 2, 110)
    panel = _panel(closes)
    lm = build_landmarks(
        panel, _universe(panel, [80, 105]), horizon=H, min_prior_bars=80
    )
    paths = forward_paths(panel, lm, horizon=H)
    assert paths["close"].shape == (2, H)
    np.testing.assert_allclose(paths["c0"], np.log(closes[[80, 105]]))
    np.testing.assert_allclose(paths["close"][0], np.log(closes[81:101]))
    np.testing.assert_allclose(paths["close"][1, :4], np.log(closes[106:110]))
    np.testing.assert_allclose(paths["low"][0], np.log(closes[81:101] * 0.99))


def test_liquidity_death_uses_five_bar_mean_of_as_traded_dollar_volume():
    panel = _panel([1.0] * 120, dollar_volume=1e6)
    panel.loc[103:, "dollar_volume"] = 1_000.0
    lm = build_landmarks(panel, _universe(panel, [100]), horizon=H, min_prior_bars=80)
    paths = forward_paths(panel, lm, horizon=H, dv_window=5)
    t, event = liquidity_death(paths, threshold=50_000)
    # bar 106: mean(1e6, 4 x 1e3) = 200,800 > 50k; bar 107: all five are 1k -> k = 7
    assert (t[0], event[0]) == (7, True)


def test_dead_series_sensitivity_turns_end_censoring_into_event():
    lm = pd.DataFrame(
        {
            "n_follow": [5, 5, 20],
            "series_dead": [True, False, True],
        }
    )
    t = np.array([5, 5, 20])
    event = np.array([False, False, False])
    t2, e2 = add_dead_series_events(t, event, lm, horizon=H)
    assert t2.tolist() == [5, 5, 20]
    assert e2.tolist() == [True, False, False]


def test_series_dead_flag():
    alive = _panel([1.0] * 100, series="LIVE", start="2018-01-01")
    dead = _panel([1.0] * 100, series="DEAD", start="2018-01-01")
    cut = _panel([1.0] * 100, series="CUT~1", symbol="CUT", start="2018-01-01")
    cut2 = _panel([1.0] * 100, series="CUT~2", symbol="CUT", start="2019-01-01")
    panel = pd.concat([alive, dead, cut, cut2], ignore_index=True)
    universe = pd.concat(
        [_universe(p, [85]) for p in [alive, dead, cut, cut2]], ignore_index=True
    )
    inactive = {"DEAD", "CUT"}
    lm = build_landmarks(
        panel,
        universe,
        horizon=H,
        min_prior_bars=80,
        inactive_symbols=inactive,
        data_end=pd.Timestamp("2026-10-21"),
    )
    flags = dict(zip(lm["series"], lm["series_dead"], strict=True))
    # CUT~1 ends at a gap cut (another series follows), CUT~2 is the symbol's last
    assert flags == {"LIVE": False, "DEAD": True, "CUT~1": False, "CUT~2": True}


def test_series_alive_at_data_end_is_never_dead():
    panel = _panel([1.0] * 100, series="DEAD")
    lm = build_landmarks(
        panel,
        _universe(panel, [85]),
        horizon=H,
        min_prior_bars=80,
        inactive_symbols={"DEAD"},
        data_end=panel["date"].max(),
    )
    assert not lm["series_dead"].item()


def test_periods_and_purge():
    splits = {
        "development": ["2016-01-01", "2022-12-31"],
        "validation": ["2023-01-01", "2024-12-31"],
    }
    lm = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2022-11-01", "2022-12-20", "2023-02-01", "2025-03-01"]
            ),
            "window_end": pd.to_datetime(
                ["2022-11-29", "2023-01-19", "2023-03-01", "2025-03-29"]
            ),
        }
    )
    out = assign_periods(lm, splits)
    assert out["period"].tolist() == ["development", "development", "validation", None]
    assert out["purged"].tolist() == [False, True, False, False]
