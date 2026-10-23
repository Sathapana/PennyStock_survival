import numpy as np
import pandas as pd
import pytest
import yaml

from penny_hazard.universe import (
    PROCESSED,
    ROOT,
    add_universe_features,
    compare_universes,
    select_universe,
)

REFERENCE = PROCESSED / "universe.parquet"

RULES = {
    "min_close": 0.50,
    "max_close": 5.00,
    "min_median_dollar_volume": 500_000,
    "top_n_by_volatility": 2,
}


def series(name, closes, close_raw=None, dollar_volume=1e6):
    dates = pd.bdate_range("2020-01-01", periods=len(closes))
    return pd.DataFrame(
        {
            "series": name,
            "symbol": name,
            "date": dates,
            "close": closes,
            "close_raw": close_raw if close_raw is not None else closes,
            "dollar_volume": dollar_volume,
        }
    )


def test_sigma_excludes_day_t():
    closes = [1.0, 1.1, 1.0, 1.1, 1.0, 3.0]  # huge move on the last day
    p = add_universe_features(
        series("A", closes), sigma_window=4, dollar_volume_window=2
    )
    expected = np.log(pd.Series(closes)).diff().iloc[1:5].std()
    assert p["sigma"].iloc[-1] == pytest.approx(expected)
    assert p["sigma"].iloc[:5].isna().all()  # needs 4 returns before t


def test_price_band_uses_as_traded_close():
    closes = [1.0, 1.2] * 5
    adjusted_high = series("A", [c * 1e6 for c in closes], close_raw=closes)
    p = add_universe_features(adjusted_high, sigma_window=3, dollar_volume_window=2)
    assert not select_universe(p, RULES).empty


def test_top_n_by_sigma_and_liquidity_filter():
    rng = np.random.default_rng(0)
    frames = []
    for name, scale in [("CALM", 0.01), ("MID", 0.05), ("WILD", 0.2), ("WILDER", 0.3)]:
        closes = 2 * np.exp(np.cumsum(rng.normal(0, scale, 30)))
        closes = np.clip(closes, 0.6, 4.9)
        frames.append(series(name, closes, dollar_volume=1e6))
    illiquid = series(
        "THIN", 2 * np.exp(np.cumsum(rng.normal(0, 0.5, 30))), dollar_volume=1e4
    )
    p = add_universe_features(
        pd.concat(frames + [illiquid]), sigma_window=10, dollar_volume_window=5
    )
    u = select_universe(p, RULES)
    assert "THIN" not in set(u["series"])
    assert u.groupby("date").size().max() == 2
    last = u[u["date"] == u["date"].max()]
    assert set(last["series"]) <= {"MID", "WILD", "WILDER"}
    assert "CALM" not in set(u["series"])


def test_compare_universes_reports_membership_and_value_differences():
    a = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02"] * 2),
            "series": ["A", "B"],
            "sigma": [0.1, 0.2],
            "vol_rank": [1, 2],
        }
    )
    b = a.copy()
    assert compare_universes(a, b)["max_abs_diff_sigma"] == 0.0
    b.loc[1, ["series", "sigma"]] = ["C", 0.3]
    b.loc[0, "vol_rank"] = 2
    out = compare_universes(a, b)
    assert (out["only_rebuilt"], out["only_ref"], out["mismatch_vol_rank"]) == (1, 1, 1)


@pytest.mark.skipif(not REFERENCE.exists(), reason="snapshot not copied")
def test_universe_rebuilt_from_copied_panel_equals_copy():
    """Phase 1 exit criterion: same member-days, ranks and values as the sibling."""
    rules = yaml.safe_load(
        (ROOT / "config" / "pipeline.yaml").read_text(encoding="utf-8")
    )["universe"]
    panel = pd.read_parquet(
        PROCESSED / "daily_panel.parquet",
        columns=["series", "symbol", "date", "close", "close_raw", "dollar_volume"],
    )
    panel = add_universe_features(
        panel, rules["volatility_window"], rules["dollar_volume_window"]
    )
    rebuilt = select_universe(panel, rules)
    pd.testing.assert_frame_equal(rebuilt, pd.read_parquet(REFERENCE))
