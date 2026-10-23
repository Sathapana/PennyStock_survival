import pandas as pd
import pytest

from penny_hazard.quality import (
    add_bar_flags,
    add_missing_days,
    add_series,
    combine_adjustments,
    drop_duplicate_listings,
    drop_filler_bars,
)


def panel(symbol, dates, closes, volumes=None):
    volumes = volumes or [1000] * len(dates)
    return pd.DataFrame(
        {
            "symbol": symbol,
            "date": pd.to_datetime(dates),
            "close": closes,
            "volume": volumes,
        }
    )


def test_long_gap_cuts_series_and_returns_do_not_span_it():
    p = panel(
        "KTWO",
        ["2018-01-02", "2018-01-03", "2021-06-01", "2021-06-02"],
        [10, 11, 2, 2.2],
    )
    p = add_bar_flags(add_series(p))
    assert p["series"].tolist() == ["KTWO~1", "KTWO~1", "KTWO~2", "KTWO~2"]
    assert p["ret"].isna().tolist() == [True, False, True, False]
    assert not p["outlier_return"].any()  # the 10 -> 2 jump is across the cut


def test_short_gap_keeps_one_series_named_after_symbol():
    p = add_series(panel("ABC", ["2020-01-02", "2020-01-20"], [1, 1]))
    assert set(p["series"]) == {"ABC"}


def test_split_artefact_is_outlier_without_volume_spike():
    dates = pd.bdate_range("2020-01-01", periods=8)
    closes = [1, 1, 1, 1, 1, 1, 0.1, 0.1]  # -90% on day 7
    flat = add_bar_flags(add_series(panel("A", dates, closes)))
    assert flat["split_artefact"].sum() == 1
    spiked = add_bar_flags(
        add_series(panel("A", dates, closes, [1000] * 6 + [50_000, 1000]))
    )
    assert spiked["outlier_return"].sum() == 1
    assert spiked["split_artefact"].sum() == 0  # real crash on huge volume


def test_missing_days_counted_against_calendar():
    calendar = pd.bdate_range("2020-01-06", periods=5)  # Mon..Fri
    p = add_series(panel("A", [calendar[0], calendar[3], calendar[4]], [1, 1, 1]))
    p = add_missing_days(p, calendar)
    assert p["missing_days_before"].tolist() == [0, 2, 0]


def test_combine_adjustments_uses_raw_for_filters_and_unrounds_volume():
    ts = pd.to_datetime(["2017-01-19", "2017-01-20"], utc=True)
    split = pd.DataFrame(  # CETX: later reverse splits inflate adjusted prices
        {"timestamp": ts, "close": [607_698_000.0, 581_238_000.0], "volume": [0, 0]}
    )
    raw = pd.DataFrame(
        {"timestamp": ts, "close": [6.89, 6.59], "volume": [442_338, 366_758]}
    )
    out = combine_adjustments(split, raw)
    assert out["close"].tolist() == [607_698_000.0, 581_238_000.0]  # returns
    assert out["close_raw"].tolist() == [6.89, 6.59]  # price band
    assert out["dollar_volume"].iloc[0] == pytest.approx(6.89 * 442_338)
    # split-consistent volume: dollar volume is preserved in adjusted units
    assert out["volume"].iloc[0] * out["close"].iloc[0] == pytest.approx(6.89 * 442_338)
    assert (out["volume"] > 0).all()


def test_drop_filler_bars():
    p = pd.DataFrame({"trade_count": [10, 0, 3]})
    assert drop_filler_bars(p)["trade_count"].tolist() == [10, 3]


def test_duplicate_listing_keeps_longest_series():
    old = panel("LIFE", ["2020-01-02", "2020-01-03"], [1.0, 1.1])
    new = panel("ATYR", ["2020-01-02", "2020-01-03", "2020-01-06"], [1.0, 1.1, 1.2])
    other = panel(
        "XYZ", ["2020-01-02"], [1.0], volumes=[999]
    )  # same price, other stock
    p = pd.concat([old, new, other]).assign(trade_count=5)
    p["close_raw"] = p["close"]
    out = drop_duplicate_listings(add_series(p))
    assert set(out["series"]) == {"ATYR", "XYZ"}
    assert len(out) == 4


def test_cut_before_discontinuity_starts_new_series():
    dates = pd.bdate_range("2019-07-15", periods=8)
    closes = [0.6] * 6 + [11.0, 11.2]  # unadjusted 1:18 reverse split on day 7
    p = add_bar_flags(add_series(panel("HIND", dates, closes)))
    assert p["split_artefact"].sum() == 1
    cut = add_bar_flags(add_series(p, cut_before=p["split_artefact"]))
    assert cut["series"].nunique() == 2
    assert not cut["outlier_return"].any()  # the jump no longer counts as a return
