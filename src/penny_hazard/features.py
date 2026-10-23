"""Point-in-time feature table for every universe member-day (PROJECT.md §5).

Ported from the sibling (commit 1c7094c): `penny_entry.triggers.add_trigger_features`
and `experiments/LogisticRegression/features.py`. Changes: the trigger columns that
read bar t+1 (`gap_up_next`, `confirmed_next`) are not ported (look-ahead, unused by
the 15 features); output goes to data/derived/; `main` compares the table with the
copied sibling table (cross-check only, never a model input).

Phase 3 extends this module with the TA-Lib and volatility-dynamics features.

Usage: uv run python -m penny_hazard.features
"""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from penny_hazard.download import (
    CALLS_PER_MINUTE,
    RateLimiter,
    fetch_bars,
    session_end,
)

ROOT = Path(__file__).parents[2]
PROCESSED = ROOT / "data" / "processed"
DERIVED = ROOT / "data" / "derived"
SIBLING_FEATURES = ROOT / "data" / "reference" / "sibling_features.parquet"
IWM_PATH = ROOT / "data" / "raw" / "day_ref" / "IWM.parquet"
RVOL_WINDOW = 20
REGIME_WINDOW = 50
MA_WINDOW = 200
DRAWDOWN_WINDOW = 20

FEATURES = [
    "sigma",
    "log_rvol",
    "clv",
    "gap",
    "ret_1_z",
    "ret_5_z",
    "ret_20_z",
    "drawdown_20",
    "breakout_20",
    "breakout_55",
    "dist_ma200",
    "log_price",
    "log_dollar_volume",
    "vol_rank_pct",
    "market_regime",
]
BINARY_FEATURES = ["market_regime"]


def add_trigger_features(panel: pd.DataFrame, lookbacks: list[int]) -> pd.DataFrame:
    """Prior highs, relative volume, close location value and log return, from bars <= t.

    - prior_high_N: max high over the previous N bars (excludes t);
    - rvol: volume_t / median volume of the previous 20 bars (split-consistent volume);
    - clv: (close - low) / (high - low), NaN when high == low;
    - log_ret: log close_t / close_{t-1}.
    """
    panel = panel.sort_values(["series", "date"]).copy()
    by_series = panel.groupby("series")
    for n in lookbacks:
        panel[f"prior_high_{n}"] = by_series["high"].transform(
            lambda h, n=n: h.shift(1).rolling(n, min_periods=n).max()
        )
    previous_median = by_series["volume"].transform(
        lambda v: v.shift(1).rolling(RVOL_WINDOW, min_periods=RVOL_WINDOW).median()
    )
    panel["rvol"] = panel["volume"] / previous_median
    bar_range = (panel["high"] - panel["low"]).where(lambda r: r > 0)
    panel["clv"] = (panel["close"] - panel["low"]) / bar_range
    panel["log_ret"] = np.log(panel["close"]).groupby(panel["series"]).diff()
    return panel


def add_price_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-series features from bars <= t (panel: all bars, not only member-days)."""
    panel = add_trigger_features(panel, lookbacks=[20, 55])
    by_series = panel.groupby("series")
    log_close = np.log(panel["close"])
    panel["bar"] = by_series.cumcount()
    panel["gap"] = panel["open"] / by_series["close"].shift(1) - 1
    panel["log_ret_5"] = log_close - log_close.groupby(panel["series"]).shift(5)
    panel["log_ret_20"] = log_close - log_close.groupby(panel["series"]).shift(20)
    rolling_max = by_series["close"].transform(
        lambda c: c.rolling(DRAWDOWN_WINDOW, min_periods=DRAWDOWN_WINDOW).max()
    )
    panel["drawdown_20"] = panel["close"] / rolling_max - 1
    moving_average = by_series["close"].transform(
        lambda c: c.rolling(MA_WINDOW, min_periods=MA_WINDOW).mean()
    )
    panel["dist_ma200"] = panel["close"] / moving_average - 1
    panel["breakout_20"] = panel["close"] / panel["prior_high_20"] - 1
    panel["breakout_55"] = panel["close"] / panel["prior_high_55"] - 1
    with np.errstate(divide="ignore"):
        panel["log_rvol"] = np.log(panel["rvol"])
    panel["log_rvol"] = panel["log_rvol"].replace([np.inf, -np.inf], np.nan)
    return panel


def market_regime(iwm: pd.DataFrame) -> pd.Series:
    """1.0 if IWM closes above its 50-day mean (incl. t), indexed by New York date."""
    iwm = iwm.sort_values("date")
    mean = iwm["close"].rolling(REGIME_WINDOW, min_periods=REGIME_WINDOW).mean()
    regime = (iwm["close"] > mean).astype(float).where(mean.notna())
    return pd.Series(regime.to_numpy(), index=iwm["date"], name="market_regime")


def build_feature_table(
    panel: pd.DataFrame, universe: pd.DataFrame, regime: pd.Series
) -> pd.DataFrame:
    features = add_price_features(panel)
    size = universe.groupby("date")["series"].transform("size")
    members = universe.assign(
        vol_rank_pct=universe["vol_rank"] / size,
        log_dollar_volume=np.log(universe["median_dollar_volume"]),
        log_price=np.log(universe["close_raw"]),
    )[
        [
            "series",
            "date",
            "sigma",
            "vol_rank_pct",
            "log_dollar_volume",
            "log_price",
        ]
    ]
    table = members.merge(
        features[
            [
                "series",
                "symbol",
                "date",
                "bar",
                "log_rvol",
                "clv",
                "gap",
                "log_ret",
                "log_ret_5",
                "log_ret_20",
                "drawdown_20",
                "breakout_20",
                "breakout_55",
                "dist_ma200",
            ]
        ],
        on=["series", "date"],
        how="left",
    )
    table["ret_1_z"] = table["log_ret"] / table["sigma"]
    table["ret_5_z"] = table["log_ret_5"] / (table["sigma"] * np.sqrt(5))
    table["ret_20_z"] = table["log_ret_20"] / (table["sigma"] * np.sqrt(20))
    table["market_regime"] = table["date"].map(regime)
    return table[["series", "symbol", "date", "bar", *FEATURES]].sort_values(
        ["date", "series"], ignore_index=True
    )


def load_iwm() -> pd.DataFrame:
    if not IWM_PATH.exists():
        load_dotenv(ROOT / ".env")
        end = session_end("day", datetime.now(UTC))
        bars = fetch_bars(
            ["IWM"], "day", "split", "2015-06-01", end, RateLimiter(CALLS_PER_MINUTE)
        )
        IWM_PATH.parent.mkdir(parents=True, exist_ok=True)
        bars["IWM"].to_parquet(IWM_PATH, index=False)
    iwm = pd.read_parquet(IWM_PATH)
    iwm["date"] = (
        iwm["timestamp"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    ).dt.normalize()
    return iwm


def compare_with_sibling(table: pd.DataFrame, sibling: pd.DataFrame) -> pd.DataFrame:
    """Per feature: rows compared, NaN-pattern mismatches, max absolute difference."""
    key = ["series", "date"]
    merged = table.merge(sibling, on=key, how="inner", suffixes=("", "_sib"))
    rows = []
    for name in ["bar", *FEATURES]:
        a, b = merged[name], merged[f"{name}_sib"]
        both = a.notna() & b.notna()
        rows.append(
            {
                "feature": name,
                "rows": len(merged),
                "nan_mismatch": int((a.isna() != b.isna()).sum()),
                "max_abs_diff": float((a[both] - b[both]).abs().max())
                if both.any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("feature")


def main() -> None:
    panel = pd.read_parquet(
        PROCESSED / "daily_panel.parquet",
        columns=["series", "symbol", "date", "open", "high", "low", "close", "volume"],
    )
    universe = pd.read_parquet(PROCESSED / "universe.parquet")
    table = build_feature_table(panel, universe, market_regime(load_iwm()))
    DERIVED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(DERIVED / "features_ported.parquet", index=False)
    missing = table[FEATURES].isna().mean().round(4)
    print(
        f"feature rows: {len(table)}  dates {table['date'].min():%Y-%m-%d}"
        f"..{table['date'].max():%Y-%m-%d}"
    )
    print("missing share per feature:")
    print(missing[missing > 0].to_string())
    if SIBLING_FEATURES.exists():
        sibling = pd.read_parquet(SIBLING_FEATURES)
        print(f"cross-check with {SIBLING_FEATURES.name} ({len(sibling)} rows):")
        print(compare_with_sibling(table, sibling).to_string())


if __name__ == "__main__":
    main()
