"""Phase 8 overlay mechanics on synthetic data (no outcome)."""

import numpy as np
import pandas as pd
import pytest

from penny_hazard.overlay import (
    book_values,
    calendar_index,
    max_drawdown,
    maxdd_bootstrap,
    metrics,
    overlay_works,
    rule_weights,
    trade_paths,
    weighted_cvar,
)

H = 20


def toy_panel():
    dates = pd.bdate_range("2023-01-02", periods=30)
    a = pd.DataFrame(
        {
            "series": "A",
            "date": dates,
            "open": np.arange(30) + 10.5,
            "close": np.arange(30) + 11.0,
        }
    )
    b = pd.DataFrame(  # series B ends after 8 bars
        {"series": "B", "date": dates[:8], "open": 5.0, "close": np.linspace(5, 4, 8)}
    )
    return pd.concat([b, a], ignore_index=True), dates


def test_trade_paths_entry_exit_and_series_end():
    panel, dates = toy_panel()
    keys = pd.DataFrame({"series": ["A", "B"], "date": [dates[2], dates[3]]})
    p = trade_paths(panel, keys, H)
    assert p["entry"][0] == pytest.approx(13.5)  # open of bar t+1 (index 3)
    assert p["n_bars"].tolist() == [20, 4]  # B has bars 4..7 after t = 3
    assert p["gross"][0] == pytest.approx((11.0 + 22) / 13.5 - 1)  # close of bar t+20
    assert p["gross"][1] == pytest.approx(4.0 / 5.0 - 1)  # last close of B
    assert np.isnan(p["close"][1, 4:]).all() and pd.isna(p["dates"][1, 4:]).all()


def test_rule_weights_mean_one_and_top_decile_exclusion():
    day = np.repeat(["d1", "d2", "d3"], [20, 10, 9])
    score = np.r_[np.arange(20), np.arange(10)[::-1], np.arange(9)].astype(float)
    inv = np.r_[np.linspace(1, 2, 20), np.ones(10), np.ones(9)]
    r0 = rule_weights(day)
    assert np.allclose(r0, 1)
    r2 = rule_weights(day, score=score)
    assert (r2[:20] == 0).sum() == 2 and r2[18] == 0 and r2[19] == 0  # top 2 of 20
    assert r2[20] == 0 and (r2[20:30] == 0).sum() == 1  # top 1 of 10
    assert (r2[30:] > 0).all()  # fewer than 10: no exclusion
    r3 = rule_weights(day, inv, score)
    for d in ("d1", "d2", "d3"):
        kept = (day == d) & (r3 > 0)
        assert r3[kept].mean() == pytest.approx(1.0)
    assert r3[17] / r3[0] == pytest.approx(inv[17] / inv[0])


def test_weighted_cvar():
    v = np.arange(100.0)
    assert weighted_cvar(v, np.ones(100), 0.05) == pytest.approx(2.0)  # mean of 0..4
    assert weighted_cvar(v, np.full(100, 3.0), 0.05) == pytest.approx(2.0)
    w = np.ones(100)
    w[0] = 2.5  # 5% of 101.5 = 5.075: 2.5 * 0 + 1 + 2 + (5.075 - 4.5) * 3
    expected = (0 + 1 + 2 + (5.075 - 4.5) * 3) / 5.075
    assert weighted_cvar(v, w, 0.05) == pytest.approx(expected)
    m = metrics(np.array([-0.5, -0.3, 0.1, 0.2]), np.array([1.0, 1.0, 1.0, 1.0]))
    assert m["share_loss_30"] == pytest.approx(0.5) and m["mean"] == pytest.approx(
        -0.125
    )


def test_book_single_cohort_and_cost():
    n_days, i = 60, 5
    entry = np.array([10.0, 20.0])
    close = np.column_stack([np.full(H, 11.0), np.full(H, 20.0)]).T.reshape(2, H)
    close[0] = 11.0
    close[1] = 20.0
    bar_idx = np.vstack([i + 1 + np.arange(H), i + 1 + np.arange(H)])
    values, first, late = book_values(
        np.array([i, i]), entry, close, bar_idx, np.array([1.0, 1.0]), 0.03, H, n_days
    )
    assert first == i and late == 0
    sleeve_end = (0.5 * 1.1 + 0.5 * 1.0 - 0.03) / H
    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(19 / H + sleeve_end)
    assert values[1] == pytest.approx(19 / H + (0.5 * 1.1 + 0.5) / H)


def test_book_missing_bar_closes_trade_at_last_close():
    n_days, i = 60, 0
    entry = np.array([10.0])
    close = np.arange(1, H + 1, dtype=float)[None, :] + 10
    bar_idx = (i + 1 + np.arange(H))[None, :].copy()
    bar_idx[0, 5:] += 1  # one missing day: the 20th bar falls after day i + 20
    values, _, late = book_values(
        np.array([i]), entry, close, bar_idx, np.ones(1), 0.0, H, n_days
    )
    assert late == 1
    # on day i + 20 the trade has 19 bars: last close = 10 + 19
    assert values[-1] == pytest.approx(19 / H + (29 / 10) / H)


def test_max_drawdown_and_bootstrap():
    assert max_drawdown(np.array([1.0, 1.2, 0.9, 1.3, 1.0])) == pytest.approx(0.25)
    r = np.r_[np.full(21, 0.01), np.full(21, -0.01)]
    months = np.repeat(["2023-01", "2023-02"], 21)
    reps = maxdd_bootstrap({"a": r, "b": r}, months, n_boot=50)
    np.testing.assert_array_equal(reps["a"], reps["b"])
    assert (reps["a"] >= 0).all()


def test_calendar_index_handles_missing_bars():
    cal = pd.DatetimeIndex(pd.bdate_range("2023-01-02", periods=10))
    dates = np.array([[cal[1], np.datetime64("NaT", "ns")]], dtype="datetime64[ns]")
    out = calendar_index(cal, dates)
    assert out[0, 0] == 1 and out[0, 1] == np.iinfo(np.int64).max


def test_overlay_decision_rule():
    ok = {"cvar_diff_lo": 0.001, "mean_diff": 0.0}
    assert overlay_works(ok)
    assert not overlay_works({**ok, "cvar_diff_lo": 0.0})
    assert not overlay_works({**ok, "mean_diff": -1e-6})
