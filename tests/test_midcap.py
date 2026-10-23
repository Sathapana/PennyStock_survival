import numpy as np
import pandas as pd

from penny_hazard.midcap import drop_panel_duplicates, select_midcap

RULES = {
    "volatility_window": 5,
    "dollar_volume_window": 3,
    "min_close": 10.0,
    "min_median_dollar_volume": 20_000_000,
}


def bars(series, close_raw, dollar_volume, start="2020-01-01"):
    n = len(close_raw)
    rng = np.random.default_rng(len(series))
    return pd.DataFrame(
        {
            "series": series,
            "symbol": series,
            "date": pd.bdate_range(start, periods=n),
            "close": np.exp(np.cumsum(rng.normal(0, 0.02, n))),
            "close_raw": close_raw,
            "dollar_volume": dollar_volume,
        }
    )


def test_select_midcap_rules_are_point_in_time():
    # a stock above $10 and liquid for 12 days, then collapses below $5
    fallen = bars("FALL", [30.0] * 12 + [4.0] * 8, [50e6] * 20)
    thin = bars("THIN", [30.0] * 20, [5e6] * 20)
    out = select_midcap(pd.concat([fallen, thin], ignore_index=True), RULES)
    assert set(out["series"]) == {"FALL"}  # kept on its mid-cap days
    # sigma needs 5 returns before t -> first member is bar 6; last is bar 11
    days = fallen["date"]
    assert out["date"].min() == days.iloc[6] and out["date"].max() == days.iloc[11]


def test_select_midcap_median_dollar_volume_includes_t():
    b = bars("A", [20.0] * 10, [30e6] * 9 + [1e6])
    out = select_midcap(b, RULES)
    assert b["date"].iloc[9] in set(out["date"])  # median of (30M, 30M, 1M) = 30M
    b2 = bars("A", [20.0] * 10, [30e6] * 8 + [1e6, 1e6])
    assert b2["date"].iloc[9] not in set(select_midcap(b2, RULES)["date"])


def test_drop_panel_duplicates():
    key = {
        "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
        "close_raw": [10.0, 11.0],
        "volume": [100.0, 200.0],
        "trade_count": [5, 6],
    }
    panel = pd.DataFrame(key)
    downloaded = pd.DataFrame(key | {"close_raw": [10.0, 11.5], "symbol": "NEW"})
    out = drop_panel_duplicates(downloaded, panel)
    assert out["close_raw"].tolist() == [11.5]
