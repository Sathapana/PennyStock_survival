"""Point-in-time feature table for every universe member-day (PROJECT.md §5).

Ported from the sibling (commit 1c7094c): `penny_entry.triggers.add_trigger_features`
and `experiments/LogisticRegression/features.py`. Changes: the trigger columns that
read bar t+1 (`gap_up_next`, `confirmed_next`) are not ported (look-ahead, unused by
the 15 features); output goes to data/derived/; `main` compares the table with the
copied sibling table (cross-check only, never a model input).

Phase 3 adds 7 features (frozen names in config/frozen.yaml), all from bars <= t,
computed per series on the full series history (split-adjusted OHLC, split-consistent
volume; never close_raw):
- TA-Lib: adx_14, mfi_14 (bounded 0-100); bb_width_20_2 = (upper - lower) / middle of
  Bollinger (20, 2) on close; macd_hist_12_26_9_over_atr_14 = MACD histogram / ATR 14.
- Volatility dynamics, with r = daily log return and sigma = 60-bar std of r excluding t
  (identical to the universe's sigma):
  sigma_10_over_60 = std of the 10 returns before t (excludes t, like sigma) / sigma;
  jump_count_60 = number of bars t-59..t with |r| > 3 sigma_t;
  max_abs_ret_z_20 = max |r| over t-19..t / sigma_t.

Usage: uv run python -m penny_hazard.features   (-> data/derived/features.parquet)
"""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import talib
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

PORTED_FEATURES = [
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
TALIB_FEATURES = [
    "adx_14",
    "mfi_14",
    "bb_width_20_2",
    "macd_hist_12_26_9_over_atr_14",
]
VOLATILITY_FEATURES = ["sigma_10_over_60", "jump_count_60", "max_abs_ret_z_20"]
FEATURES = PORTED_FEATURES + TALIB_FEATURES + VOLATILITY_FEATURES
BINARY_FEATURES = ["market_regime"]
SIGMA_WINDOW = 60
JUMP_WINDOW = 60
JUMP_SIGMAS = 3.0
MAX_RET_WINDOW = 20
SHORT_SIGMA_WINDOW = 10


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


def _talib_one_series(frame: pd.DataFrame) -> pd.DataFrame:
    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    close = frame["close"].to_numpy(dtype=float)
    volume = frame["volume"].to_numpy(dtype=float)
    upper, middle, lower = talib.BBANDS(close, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
    _, _, histogram = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
    atr = talib.ATR(high, low, close, timeperiod=14)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "adx_14": talib.ADX(high, low, close, timeperiod=14),
            "mfi_14": talib.MFI(high, low, close, volume, timeperiod=14),
            "bb_width_20_2": (upper - lower) / middle,
            "macd_hist_12_26_9_over_atr_14": histogram / atr,
        }
    return pd.DataFrame(out, index=frame.index)


def add_talib_features(panel: pd.DataFrame) -> pd.DataFrame:
    """ADX, MFI, Bollinger width and MACD histogram / ATR per series (bars <= t)."""
    panel = panel.sort_values(["series", "date"]).copy()
    parts = [
        _talib_one_series(group)
        for _, group in panel.groupby("series", sort=False)[
            ["high", "low", "close", "volume"]
        ]
    ]
    new = pd.concat(parts).replace([np.inf, -np.inf], np.nan)
    return panel.join(new)


def add_volatility_features(panel: pd.DataFrame) -> pd.DataFrame:
    """sigma_10/sigma_60, jump count over 60 bars, max |r|/sigma over 20 bars."""
    panel = panel.sort_values(["series", "date"]).copy()
    log_ret = np.log(panel["close"]).groupby(panel["series"]).diff()
    by_series = log_ret.groupby(panel["series"])
    sigma = by_series.transform(
        lambda r: r.shift(1).rolling(SIGMA_WINDOW, min_periods=SIGMA_WINDOW).std()
    )
    sigma_short = by_series.transform(
        lambda r: (
            r.shift(1).rolling(SHORT_SIGMA_WINDOW, min_periods=SHORT_SIGMA_WINDOW).std()
        )
    )
    abs_ret = log_ret.abs()
    max_abs = abs_ret.groupby(panel["series"]).transform(
        lambda a: a.rolling(MAX_RET_WINDOW, min_periods=MAX_RET_WINDOW).max()
    )
    jumps = np.full(len(panel), np.nan)
    values, threshold = abs_ret.to_numpy(), JUMP_SIGMAS * sigma.to_numpy()
    for rows in panel.groupby("series", sort=False).indices.values():
        if len(rows) < JUMP_WINDOW:
            continue
        window = np.lib.stride_tricks.sliding_window_view(values[rows], JUMP_WINDOW)
        # window j covers bars j..j+59 and ends at bar j+59 = t
        ends = rows[JUMP_WINDOW - 1 :]
        counts = (window > threshold[ends][:, None]).sum(axis=1).astype(float)
        complete = ~np.isnan(window).any(axis=1) & ~np.isnan(threshold[ends])
        jumps[ends] = np.where(complete, counts, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        panel["sigma_60"] = sigma
        panel["sigma_10_over_60"] = sigma_short / sigma
        panel["jump_count_60"] = jumps
        panel["max_abs_ret_z_20"] = max_abs / sigma
    for column in VOLATILITY_FEATURES:
        panel[column] = panel[column].replace([np.inf, -np.inf], np.nan)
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
    features = add_volatility_features(add_talib_features(add_price_features(panel)))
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
                *TALIB_FEATURES,
                *VOLATILITY_FEATURES,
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
    for name in ["bar", *PORTED_FEATURES]:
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
    table.to_parquet(DERIVED / "features.parquet", index=False)
    missing = table[FEATURES].isna().mean().round(4)
    print(
        f"feature rows: {len(table)}  dates {table['date'].min():%Y-%m-%d}"
        f"..{table['date'].max():%Y-%m-%d}"
    )
    print("missing share per feature:")
    print(missing[missing > 0].to_string())
    print("new features (all member-days):")
    print(table[TALIB_FEATURES + VOLATILITY_FEATURES].describe().T.round(3).to_string())
    if SIBLING_FEATURES.exists():
        sibling = pd.read_parquet(SIBLING_FEATURES)
        print(f"cross-check with {SIBLING_FEATURES.name} ({len(sibling)} rows):")
        print(compare_with_sibling(table, sibling).to_string())


if __name__ == "__main__":
    main()
