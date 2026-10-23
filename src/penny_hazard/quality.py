"""Daily-bar quality checks → data/derived/.

Ported from the sibling `penny_entry.quality` (commit 1c7094c). Changes: outputs go to
data/derived/ (data/processed/ holds the copied, read-only snapshot).

- Two downloads per symbol are combined: split-adjusted OHLC (returns, labels) and raw
  as-traded bars (point-in-time filters). Split-adjusted history embeds *future* reverse
  splits (CETX 2017: $6.89 raw, $6e8 adjusted) and rounds its volume to 0, so:
  `close_raw` = as-traded close, `dollar_volume` = raw close × raw volume, and
  `volume` = raw volume × close_raw / close (split-consistent, unrounded).
- Filler bars (trade_count == 0: Alpaca's flat placeholder on no-trade days) are dropped,
  so a no-trade day is a missing day.
- Series: a symbol's bars are cut into segments at gaps > MAX_GAP_DAYS (calendar), since
  a long gap usually means the ticker was reused by another company. Each segment is a
  separate series (`SYM`, or `SYM~1`, `SYM~2`, … when cut); returns never span a cut.
- Per bar: zero volume, outlier return (|simple return| > 80%), split artefact (outlier
  return without a volume spike, RVOL < 2), missing trading days before the bar.
- Split artefacts are discontinuities (unadjusted reverse split, bankruptcy re-issue,
  bad print): the series is cut there too (`discontinuity_cut`); real crashes and
  squeezes come with a volume spike and stay in.
- Trading calendar: dates on which at least CALENDAR_MIN_SHARE × the busiest date's
  symbol count traded (relative, so it also works on a partial download).

Usage: uv run python -m penny_hazard.quality
"""

from pathlib import Path

import numpy as np
import pandas as pd

from penny_hazard.download import read_log

ROOT = Path(__file__).parents[2]
RAW = ROOT / "data" / "raw" / "day"
RAW_UNADJUSTED = ROOT / "data" / "raw" / "day_raw"
DERIVED = ROOT / "data" / "derived"
MAX_GAP_DAYS = 30
OUTLIER_RETURN = 0.80
ARTEFACT_MAX_RVOL = 2.0
RVOL_WINDOW = 20
CALENDAR_MIN_SHARE = 0.25  # of the busiest date's symbol count
PENNY_MAX_CLOSE = 5.0


def combine_adjustments(split: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Split-adjusted OHLC + as-traded close/dollar volume + split-consistent volume."""
    merged = split.drop(columns=["volume"]).merge(
        raw[["timestamp", "close", "volume"]].rename(
            columns={"close": "close_raw", "volume": "volume_raw"}
        ),
        on="timestamp",
        how="inner",
    )
    merged["volume"] = merged["volume_raw"] * merged["close_raw"] / merged["close"]
    merged["dollar_volume"] = merged["close_raw"] * merged["volume_raw"]
    return merged.drop(columns=["volume_raw"])


def drop_filler_bars(panel: pd.DataFrame) -> pd.DataFrame:
    return panel[panel["trade_count"] > 0]


def load_daily(
    symbols: list[str], raw_dir: Path = RAW, unadjusted_dir: Path = RAW_UNADJUSTED
) -> tuple[pd.DataFrame, dict[str, int]]:
    frames, counts = [], {"bars": 0, "unmatched": 0, "filler": 0}
    for symbol in symbols:
        name = f"{symbol.replace('/', '_')}.parquet"
        split = pd.read_parquet(raw_dir / name)
        raw = pd.read_parquet(unadjusted_dir / name)
        frame = combine_adjustments(split, raw)
        counts["unmatched"] += max(len(split), len(raw)) - len(frame)
        kept = drop_filler_bars(frame)
        counts["filler"] += len(frame) - len(kept)
        counts["bars"] += len(kept)
        frames.append(kept.assign(symbol=symbol))
    panel = pd.concat(frames, ignore_index=True)
    # Daily bars are stamped at midnight New York time.
    panel["date"] = (
        panel["timestamp"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    ).dt.normalize()
    return panel.drop(columns="timestamp").sort_values(["symbol", "date"]), counts


def add_series(
    panel: pd.DataFrame,
    max_gap_days: int = MAX_GAP_DAYS,
    cut_before: pd.Series | None = None,
) -> pd.DataFrame:
    """Assign a series id per symbol segment.

    Cuts at calendar gaps > max_gap_days and, if given, before every bar where
    `cut_before` is True (index-aligned with `panel`).
    """
    panel = panel.sort_values(["symbol", "date"]).copy()
    gap = panel.groupby("symbol")["date"].diff().dt.days
    cut = gap > max_gap_days
    if cut_before is not None:
        cut |= cut_before.reindex(panel.index, fill_value=False).astype(bool)
    segment = cut.astype(int).groupby(panel["symbol"]).cumsum()
    n_segments = segment.groupby(panel["symbol"]).transform("max") + 1
    panel["series"] = np.where(
        n_segments > 1,
        panel["symbol"] + "~" + (segment + 1).astype(str),
        panel["symbol"],
    )
    return panel


def drop_duplicate_listings(panel: pd.DataFrame) -> pd.DataFrame:
    """After a ticker change Alpaca serves the same history under old and new symbols.

    Bars identical in (date, close_raw, volume, trade_count) across series are one
    security; keep the series with the most bars (ties: alphabetical).
    """
    key = ["date", "close_raw", "volume", "trade_count"]
    size = panel.groupby("series")["date"].transform("size")
    ranked = panel.assign(_size=size).sort_values(
        key + ["_size", "series"], ascending=[True] * len(key) + [False, True]
    )
    return ranked.drop_duplicates(key).drop(columns="_size")


def add_bar_flags(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["series", "date"]).copy()
    by_series = panel.groupby("series")
    panel["ret"] = by_series["close"].pct_change()
    previous_median_volume = by_series["volume"].transform(
        lambda v: v.shift(1).rolling(RVOL_WINDOW, min_periods=5).median()
    )
    panel["rvol"] = panel["volume"] / previous_median_volume
    panel["zero_volume"] = panel["volume"] <= 0
    panel["outlier_return"] = panel["ret"].abs() > OUTLIER_RETURN
    panel["split_artefact"] = panel["outlier_return"] & (
        panel["rvol"] < ARTEFACT_MAX_RVOL
    )
    return panel


def trading_calendar(panel: pd.DataFrame) -> pd.DatetimeIndex:
    counts = panel.groupby("date")["symbol"].nunique()
    return pd.DatetimeIndex(counts[counts >= CALENDAR_MIN_SHARE * counts.max()].index)


def add_missing_days(panel: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Number of calendar trading days skipped between a bar and the previous bar."""
    panel = panel.sort_values(["series", "date"]).copy()
    position = pd.Series(calendar.searchsorted(panel["date"]), index=panel.index)
    panel["missing_days_before"] = (
        (position - position.groupby(panel["series"]).shift(1) - 1)
        .fillna(0)
        .clip(lower=0)
        .astype(int)
    )
    return panel


def series_report(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.groupby("series").agg(
        symbol=("symbol", "first"),
        first=("date", "min"),
        last=("date", "max"),
        n_bars=("date", "size"),
        missing_days=("missing_days_before", "sum"),
        zero_volume=("zero_volume", "sum"),
        outlier_returns=("outlier_return", "sum"),
        split_artefacts=("split_artefact", "sum"),
        discontinuity_cuts=("discontinuity_cut", "sum"),
        min_close_raw=("close_raw", "min"),
    )


def penny_symbols() -> list[str]:
    """Symbols whose as-traded close was below $5 at least once since 2016.

    Both downloads must have data (a few symbols return raw bars but no adjusted ones).
    """
    raw = read_log(RAW_UNADJUSTED / "_download_log.csv")
    adjusted_ok = set(
        read_log(RAW / "_download_log.csv").query("status == 'ok'").symbol
    )
    penny = raw[(raw["status"] == "ok") & (raw["min_close"] < PENNY_MAX_CLOSE)]
    return [s for s in penny["symbol"] if s in adjusted_ok]


def clean_panel(
    panel: pd.DataFrame, calendar: pd.DatetimeIndex | None = None
) -> tuple[pd.DataFrame, pd.DatetimeIndex, int]:
    """Series cuts, duplicate listings, bar flags, discontinuity cuts, missing days.

    Returns (panel, calendar, duplicate bars dropped); the calendar is derived from
    the panel unless given."""
    panel = add_series(panel)
    deduplicated = drop_duplicate_listings(panel)
    duplicates = len(panel) - len(deduplicated)
    panel = add_bar_flags(deduplicated)
    # Discontinuities (decided 2026-10-22, option A): a split artefact is a jump with no
    # volume spike — unadjusted reverse split, bankruptcy re-issue or bad print. Cut the
    # series there like a ticker-reuse gap, so no return or label spans it.
    discontinuity = panel["split_artefact"]
    panel = add_bar_flags(add_series(panel, cut_before=discontinuity))
    panel["discontinuity_cut"] = discontinuity.reindex(panel.index)
    calendar = trading_calendar(panel) if calendar is None else calendar
    panel = add_missing_days(panel, calendar)
    return panel, calendar, duplicates


def main() -> None:
    panel, counts = load_daily(penny_symbols())
    panel, calendar, counts["duplicate"] = clean_panel(panel)
    report = series_report(panel)

    DERIVED.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(DERIVED / "daily_panel.parquet", index=False)
    report.to_parquet(DERIVED / "quality_report.parquet")
    pd.Series(calendar, name="date").to_frame().to_parquet(
        DERIVED / "calendar.parquet", index=False
    )

    print(f"symbols: {panel['symbol'].nunique()}  series: {len(report)}")
    print(
        f"bars kept: {len(panel)}  filler dropped: {counts['filler']}"
        f"  duplicate-listing bars dropped: {counts['duplicate']}"
        f"  split/raw unmatched: {counts['unmatched']}"
    )
    print(
        f"calendar: {len(calendar)} days {calendar[0]:%Y-%m-%d}..{calendar[-1]:%Y-%m-%d}"
    )
    print(f"bars: {len(panel)}  zero-volume: {panel['zero_volume'].sum()}")
    print(
        f"outlier returns (|r|>{OUTLIER_RETURN:.0%}): {panel['outlier_return'].sum()}"
        f" in {(report['outlier_returns'] > 0).sum()} series"
    )
    print(
        f"split artefacts (outlier, RVOL<{ARTEFACT_MAX_RVOL}): "
        f"{panel['split_artefact'].sum()} in {(report['split_artefacts'] > 0).sum()} series"
    )
    print(
        f"series cut at discontinuities: {int(panel['discontinuity_cut'].sum())} cuts,"
        f" residual split artefacts: {int(panel['split_artefact'].sum())}"
    )
    print(
        "missing trading days: total",
        int(report["missing_days"].sum()),
        "| series with >5% missing:",
        int((report["missing_days"] / report["n_bars"] > 0.05).sum()),
    )


if __name__ == "__main__":
    main()
